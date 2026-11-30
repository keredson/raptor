#ifndef RVD_CROP_H
#define RVD_CROP_H

#include <stddef.h>
#include <stdint.h>

#define RVD_CROP_INPUT_SIZE 320
#define RVD_CROP_MAX_EDGE 1280
#define RVD_CROP_BGR_BYTES (RVD_CROP_INPUT_SIZE * RVD_CROP_INPUT_SIZE * 3)
#define RVD_DETECTION_FS_CHANNEL 2
#define RVD_DETECTION_FS_WIDTH 576
#define RVD_DETECTION_FS_HEIGHT RVD_CROP_INPUT_SIZE

/* Copy a packed NV12 square. The output holds edge * edge * 3 / 2 bytes. */
int rvd_copy_nv12_crop(const uint8_t *data, size_t bytes, unsigned width, unsigned height,
		       unsigned x, unsigned y, unsigned edge, uint8_t *crop);

/* Convert a packed, full-range BT.601 NV12 crop to 320×320 BGR.
 * Downscale larger crops and center smaller crops on a black border. */
int rvd_crop_nv12_to_bgr(const uint8_t *data, size_t bytes, unsigned width,
			unsigned height, unsigned x, unsigned y, unsigned edge,
			uint8_t *bgr);

#endif
