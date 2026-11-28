#include "rvd_crop.h"

#include <errno.h>
#include <string.h>

#define CROP_FRAC 256

struct sample_axis {
	unsigned low;
	unsigned high;
	unsigned fraction;
};

static struct sample_axis axis_sample(int position, unsigned extent)
{
	if (position < 0)
		position = 0;
	unsigned low = (unsigned)position / CROP_FRAC;
	if (low >= extent - 1)
		return (struct sample_axis){extent - 1, extent - 1, 0};
	return (struct sample_axis){low, low + 1, (unsigned)position % CROP_FRAC};
}

static unsigned bilinear(const uint8_t *data, unsigned stride, unsigned step,
			 struct sample_axis x, struct sample_axis y)
{
	const uint8_t *top = data + y.low * stride;
	const uint8_t *bottom = data + y.high * stride;
	unsigned a = top[x.low * step] * (CROP_FRAC - x.fraction)
		+ top[x.high * step] * x.fraction;
	unsigned b = bottom[x.low * step] * (CROP_FRAC - x.fraction)
		+ bottom[x.high * step] * x.fraction;
	return (a * (CROP_FRAC - y.fraction) + b * y.fraction
		+ CROP_FRAC * CROP_FRAC / 2) / (CROP_FRAC * CROP_FRAC);
}

static uint8_t color_channel(int scaled)
{
	int value = (scaled + 512) / 1024;
	if (value < 0)
		return 0;
	if (value > 255)
		return 255;
	return (uint8_t)value;
}

static size_t nv12_luma_bytes(size_t bytes, unsigned width, unsigned height,
			      unsigned x, unsigned y, unsigned edge)
{
	if (width > UINT16_MAX || height > UINT16_MAX ||
	    ((width | height | x | y | edge) & 1) ||
	    edge == 0 || edge > width || edge > height ||
	    x > width - edge || y > height - edge)
		return 0;

	size_t luma_bytes = (size_t)width * height;
	if (luma_bytes > SIZE_MAX - luma_bytes / 2 || bytes != luma_bytes + luma_bytes / 2)
		return 0;
	return luma_bytes;
}

int rvd_copy_nv12_crop(const uint8_t *data, size_t bytes, unsigned width, unsigned height,
		       unsigned x, unsigned y, unsigned edge, uint8_t *crop)
{
	size_t luma_bytes = nv12_luma_bytes(bytes, width, height, x, y, edge);
	if (!data || !crop || !luma_bytes)
		return -EINVAL;

	const uint8_t *luma = data + (size_t)y * width + x;
	const uint8_t *chroma = data + luma_bytes + (size_t)(y / 2) * width + x;
	uint8_t *crop_uv = crop + (size_t)edge * edge;
	for (unsigned i = 0; i < edge; i++)
		memcpy(crop + (size_t)i * edge, luma + (size_t)i * width, edge);
	for (unsigned i = 0; i < edge / 2; i++)
		memcpy(crop_uv + (size_t)i * edge, chroma + (size_t)i * width, edge);
	return 0;
}

int rvd_crop_nv12_to_bgr(const uint8_t *data, size_t bytes, unsigned width,
			unsigned height, unsigned x, unsigned y, unsigned edge,
			uint8_t *bgr)
{
	size_t luma_bytes = nv12_luma_bytes(bytes, width, height, x, y, edge);
	if (!data || !bgr || !luma_bytes)
		return -EINVAL;

	const unsigned content_edge = edge < RVD_CROP_INPUT_SIZE ? edge : RVD_CROP_INPUT_SIZE;
	const unsigned border = (RVD_CROP_INPUT_SIZE - content_edge) / 2;
	if (border)
		memset(bgr, 0, RVD_CROP_BGR_BYTES);

	struct sample_axis luma[RVD_CROP_INPUT_SIZE], chroma[RVD_CROP_INPUT_SIZE];
	for (unsigned i = 0; i < content_edge; i++) {
		int location = (int)(((2 * i + 1) * edge * (uint64_t)(CROP_FRAC / 2)) /
				     content_edge) - CROP_FRAC / 2;
		luma[i] = axis_sample(location, edge);
		chroma[i] = axis_sample(location / 2 - CROP_FRAC / 4, edge / 2);
	}

	const uint8_t *luma_start = data + y * width + x;
	const uint8_t *chroma_start = data + luma_bytes + (y / 2) * width + x;
	for (unsigned row = 0; row < content_edge; row++) {
		uint8_t *pixel = bgr + ((row + border) * RVD_CROP_INPUT_SIZE + border) * 3;
		for (unsigned col = 0; col < content_edge; col++) {
			int intensity = (int)bilinear(luma_start, width, 1, luma[col], luma[row]) * 1024;
			int u = (int)bilinear(chroma_start, width, 2, chroma[col], chroma[row]) - 128;
			int v = (int)bilinear(chroma_start + 1, width, 2, chroma[col], chroma[row]) - 128;
			*pixel++ = color_channel(intensity + 1815 * u);
			*pixel++ = color_channel(intensity - 352 * u - 731 * v);
			*pixel++ = color_channel(intensity + 1436 * v);
		}
	}

	return 0;
}
