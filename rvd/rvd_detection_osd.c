#include "rvd.h"
#include "rvd_detection_osd.h"

#include <cJSON.h>
#include <imp/imp_isp.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>

#define MAX_BOXES 3
/* The T41 SDK example and driver use opcode 0 for windows. Its enum labels
 * do not match the positions of the window and line operations. */
#define T41_DRAW_WINDOW ((IMPISPDrawType)0)
#define BOX_TTL_MS 500
#define LABEL_WIDTH 368
#define LABEL_HEIGHT 44
#define FONT_SCALE 4
#define BOX_LINE_WIDTH 8

struct detection_label {
	int handle;
	int x, y, left, top, scale;
	bool shown, update_failed;
	char text[24];
	uint32_t pixels[LABEL_WIDTH * LABEL_HEIGHT];
};

struct rvd_detection_osd {
	int fd;
	int sensor;
	int visible;
	int64_t expires_ms;
	bool trace;
	struct detection_label labels[MAX_BOXES];
};

static int64_t monotonic_ms(void)
{
	struct timespec now;
	clock_gettime(CLOCK_MONOTONIC, &now);
	return (int64_t)now.tv_sec * 1000 + now.tv_nsec / 1000000;
}

/* Each row is five pixels wide. The small bitmap alphabet keeps labels cheap
 * to update and independent of the camera's configured display font. */
static const uint8_t label_glyphs[][7] = {
	{14,17,17,31,17,17,17}, {30,17,17,30,17,17,30}, {14,17,16,16,16,17,14},
	{30,17,17,17,17,17,30}, {31,16,16,30,16,16,31}, {31,16,16,30,16,16,16},
	{14,17,16,23,17,17,14}, {17,17,17,31,17,17,17}, {14,4,4,4,4,4,14},
	{7,2,2,2,18,18,12}, {17,18,20,24,20,18,17}, {16,16,16,16,16,16,31},
	{17,27,21,21,17,17,17}, {17,25,21,19,17,17,17}, {14,17,17,17,17,17,14},
	{30,17,17,30,16,16,16}, {14,17,17,17,21,18,13}, {30,17,17,30,20,18,17},
	{15,16,16,14,1,1,30}, {31,4,4,4,4,4,4}, {17,17,17,17,17,17,14},
	{17,17,17,17,17,10,4}, {17,17,17,21,21,27,17}, {17,17,10,4,10,17,17},
	{17,17,10,4,4,4,4}, {31,1,2,4,8,16,31},
	{14,17,19,21,25,17,14}, {4,12,4,4,4,4,14}, {14,17,1,2,4,8,31},
	{30,1,1,14,1,1,30}, {2,6,10,18,31,2,2}, {31,16,16,30,1,1,30},
	{14,16,16,30,17,17,14}, {31,1,2,4,8,8,8}, {14,17,17,14,17,17,14},
	{14,17,17,15,1,1,14}, {25,26,2,4,8,11,19},
};

static void render_label(uint32_t *pixels, const char *text, int left, int top,
			 int width, int height, int scale)
{
	memset(pixels, 0, LABEL_WIDTH * LABEL_HEIGHT * sizeof(*pixels));
	for (int y = 0; y < height; y++)
		for (int x = 0; x < width; x++)
			pixels[(y + top) * LABEL_WIDTH + left + x] = 0xff202020;
	for (int x0 = left + 2 * scale; *text; text++, x0 += 6 * scale) {
		int ch = *text >= 'a' && *text <= 'z' ? *text - 'a' + 'A' : *text;
		int index = ch >= 'A' && ch <= 'Z' ? ch - 'A' :
			    ch >= '0' && ch <= '9' ? ch - '0' + 26 : ch == '%' ? 36 : -1;
		if (index < 0)
			continue;
		for (int y = 0; y < 7 * scale; y++)
			for (int x = 0; x < 5 * scale; x++)
				if (label_glyphs[index][y / scale] & (16 >> (x / scale)))
					pixels[(top + y + 2 * scale) * LABEL_WIDTH + x0 + x] = 0xffffffff;
	}
}

static void hide_label(struct rvd_detection_osd *overlay, rvd_state_t *st,
		       struct detection_label *label)
{
	if (label->shown) {
		RSS_HAL_CALL(st->ops, isp_osd_show_region, st->hal_ctx,
			     overlay->sensor, label->handle, 0);
		label->shown = false;
	}
}

static void hide_slots(struct rvd_detection_osd *overlay, rvd_state_t *st, int first)
{
	for (int i = first; i < overlay->visible; i++) {
		IMPISPDrawBlockAttr block = {.pinum = i, .type = T41_DRAW_WINDOW};
		IMP_ISP_Tuning_SetDrawBlock(overlay->sensor, &block);
		hide_label(overlay, st, &overlay->labels[i]);
	}
	overlay->visible = first;
}

static void draw_label(struct rvd_detection_osd *overlay, rvd_state_t *st, int index,
		       const char *name, double score, const int bounds[4])
{
	struct detection_label *label = &overlay->labels[index];
	char text[sizeof(label->text)];
	snprintf(text, sizeof(text), "%.16s %.0f%%", name, score * 100);
	const int characters = (int)strlen(text);
	const int frame_width = st->streams[0].enc_cfg.width;
	const int frame_height = st->streams[0].enc_cfg.height;
	const int label_x = bounds[0] + BOX_LINE_WIDTH, label_y = bounds[1] + BOX_LINE_WIDTH;
	const int last_x = (frame_width - LABEL_WIDTH) & ~1;
	const int last_y = (frame_height - LABEL_HEIGHT) & ~1;
	if (last_x < 0 || last_y < 0) {
		hide_label(overlay, st, label);
		return;
	}
	const int x = label_x < last_x ? label_x : last_x;
	const int y = label_y < last_y ? label_y : last_y;
	const int left = label_x - x, top = label_y - y;
	const int available_width = bounds[2] - label_x - BOX_LINE_WIDTH;
	const int available_height = bounds[3] - label_y - BOX_LINE_WIDTH;
	int width = 0, height = 0, scale;
	for (scale = FONT_SCALE; scale > 0; scale--) {
		width = (6 * characters + 3) * scale;
		height = 11 * scale;
		if (left + width <= LABEL_WIDTH && top + height <= LABEL_HEIGHT &&
		    width <= available_width && height <= available_height)
			break;
	}
	if (!scale) {
		hide_label(overlay, st, label);
		return;
	}
	if (label->handle < 0 &&
	    RSS_HAL_CALL(st->ops, isp_osd_create_region, st->hal_ctx, overlay->sensor,
			 &label->handle) != RSS_OK)
		return;

	const bool bitmap_changed = label->scale != scale || label->left != left ||
				    label->top != top || strcmp(label->text, text) != 0;
	if (!label->shown || label->x != x || label->y != y || bitmap_changed) {
		if (bitmap_changed)
			render_label(label->pixels, text, left, top, width, height, scale);
		/* The ISP region keeps its original dimensions. The unused pixels
		 * are transparent so only the portion inside the box is painted. */
		rss_osd_region_t attr = {
			.type = RSS_OSD_PIC, .bitmap_fmt = RSS_PIXFMT_BGRA,
			.x = x, .y = y, .width = LABEL_WIDTH, .height = LABEL_HEIGHT,
			.bitmap_data = (uint8_t *)label->pixels,
		};
		int ret = RSS_HAL_CALL(st->ops, isp_osd_set_region_attr, st->hal_ctx,
				       overlay->sensor, label->handle, 0, &attr);
		if (ret == RSS_OK)
			ret = RSS_HAL_CALL(st->ops, isp_osd_show_region, st->hal_ctx,
					   overlay->sensor, label->handle, 1);
		if (ret != RSS_OK) {
			if (!label->update_failed)
				RSS_WARN("detection OSD: could not update label %d (%d)", index, ret);
			label->update_failed = true;
			hide_label(overlay, st, label);
			label->scale = 0;
			return;
		}
		label->update_failed = false;
		rss_strlcpy(label->text, text, sizeof(label->text));
		label->x = x;
		label->y = y;
		label->left = left;
		label->top = top;
		label->scale = scale;
		label->shown = true;
	}
}

static bool draw_detection(struct rvd_detection_osd *overlay, rvd_state_t *st, int index,
			   const cJSON *entry)
{
	const cJSON *coordinates = cJSON_GetObjectItemCaseSensitive(entry, "xyxy");
	const cJSON *score = cJSON_GetObjectItemCaseSensitive(entry, "score");
	const char *label = cJSON_GetStringValue(cJSON_GetObjectItemCaseSensitive(entry, "label"));
	if (!label || !*label || !cJSON_IsNumber(score) || !isfinite(score->valuedouble) ||
	    score->valuedouble < 0.50 || score->valuedouble > 1 || cJSON_GetArraySize(coordinates) != 4)
		return false;

	int width = st->streams[0].enc_cfg.width, height = st->streams[0].enc_cfg.height;
	int bounds[4];
	for (int i = 0; i < 4; i++) {
		const cJSON *coordinate = cJSON_GetArrayItem(coordinates, i);
		if (!cJSON_IsNumber(coordinate) || !isfinite(coordinate->valuedouble))
			return false;
		double limit = (i % 2 ? height : width) - 2;
		bounds[i] = (int)fmin(limit, fmax(0, coordinate->valuedouble)) & ~1;
	}
	int w = bounds[2] - bounds[0], h = bounds[3] - bounds[1];
	if (w < 12 || h < 12)
		return false;
	IMPISPDrawBlockAttr block = {
		.pinum = index,
		.type = T41_DRAW_WINDOW,
		.color_type = IMPISP_MASK_TYPE_YUV,
		.cfg.wind = {
			.enable = 1, .left = bounds[0], .top = bounds[1], .width = w, .height = h,
			.color.ayuv = {.y_value = 144, .u_value = 52, .v_value = 52},
			.line_width = BOX_LINE_WIDTH, .alpha = 255,
		},
	};
	if (IMP_ISP_Tuning_SetDrawBlock(overlay->sensor, &block) != 0)
		RSS_WARN("detection OSD: could not draw box %d", index);

	draw_label(overlay, st, index, label, score->valuedouble, bounds);
	return true;
}

struct rvd_detection_osd *rvd_detection_osd_open(rvd_state_t *st)
{
	if (!rss_config_get_bool(st->cfg, "motion", "detection_osd", false) ||
	    !st->use_isp_osd || !st->osd_enabled ||
	    st->stream_count < 1 || st->streams[0].fs_chn % 3 != 0)
		return NULL;

	struct rvd_detection_osd *overlay = calloc(1, sizeof(*overlay));
	if (!overlay)
		return NULL;
	overlay->sensor = st->streams[0].sensor_idx;
	overlay->trace = rss_config_get_bool(st->cfg, "motion", "trace_detection_osd", false);
	for (int i = 0; i < MAX_BOXES; i++)
		overlay->labels[i].handle = -1;
	overlay->fd = socket(AF_UNIX, SOCK_DGRAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
	struct sockaddr_un addr = {.sun_family = AF_UNIX, .sun_path = RVD_DETECTION_OSD_SOCKET};
	if (overlay->fd >= 0) {
		unlink(addr.sun_path);
		if (bind(overlay->fd, (struct sockaddr *)&addr, sizeof(addr)) == 0) {
			RSS_INFO("detection OSD listening on the main stream");
			return overlay;
		}
	}
	if (overlay->fd >= 0)
		close(overlay->fd);
	free(overlay);
	RSS_WARN("detection OSD could not start");
	return NULL;
}

void rvd_detection_osd_poll(struct rvd_detection_osd *overlay, rvd_state_t *st)
{
	if (!overlay)
		return;
	cJSON *latest = NULL;
	for (int i = 0; i < 8; i++) {
		char packet[RVD_DETECTION_OSD_PACKET + 1];
		ssize_t size = recv(overlay->fd, packet, sizeof(packet) - 1, MSG_DONTWAIT);
		if (size <= 0)
			break;
		packet[size] = '\0';
		cJSON *received = cJSON_ParseWithOpts(packet, NULL, true);
		if (!cJSON_IsArray(cJSON_GetObjectItemCaseSensitive(received, "boxes"))) {
			cJSON_Delete(received);
			continue;
		}
		cJSON_Delete(latest);
		latest = received;
	}
	int64_t now = monotonic_ms();
	pthread_mutex_lock(&st->osd_lock);
	if (latest && !st->privacy[0]) {
		int visible = 0;
		const cJSON *boxes = cJSON_GetObjectItemCaseSensitive(latest, "boxes");
		bool trace = overlay->trace && (overlay->visible || cJSON_GetArraySize(boxes));
		if (trace)
			RSS_INFO("ISP trace: overlay begin detections=%d", cJSON_GetArraySize(boxes));
		const cJSON *box;
		cJSON_ArrayForEach(box, boxes) {
			if (draw_detection(overlay, st, visible, box) && ++visible == MAX_BOXES)
				break;
		}
		hide_slots(overlay, st, visible);
		if (trace)
			RSS_INFO("ISP trace: overlay end visible=%d", visible);
		overlay->expires_ms = now + BOX_TTL_MS;
	} else if (st->privacy[0] || now >= overlay->expires_ms) {
		hide_slots(overlay, st, 0);
	}
	pthread_mutex_unlock(&st->osd_lock);
	cJSON_Delete(latest);
}

void rvd_detection_osd_close(struct rvd_detection_osd *overlay, rvd_state_t *st)
{
	if (!overlay)
		return;
	hide_slots(overlay, st, 0);
	for (int i = 0; i < MAX_BOXES; i++) {
		if (overlay->labels[i].handle >= 0)
			RSS_HAL_CALL(st->ops, isp_osd_destroy_region, st->hal_ctx,
				     overlay->sensor, overlay->labels[i].handle);
	}
	close(overlay->fd);
	unlink(RVD_DETECTION_OSD_SOCKET);
	free(overlay);
}
