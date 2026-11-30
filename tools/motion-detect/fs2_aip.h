#ifndef RAPTOR_FS2_AIP_H
#define RAPTOR_FS2_AIP_H

#include <cstddef>
#include <cstdint>

#include "../../rvd/rvd_crop.h"

// libaip's T41 CSC ABI, also exercised by OpenIPC's ingenic-aip-test.c.
struct AipImage {
    uint32_t y, uv, format, reserved, width, height, stride, location;
};

struct DdrMapping {
    uint32_t virtual_base, size, used;
};

extern "C" {
DdrMapping* get_ddr_memory_info(DdrMapping*);
extern uint32_t __ddr_pbase;
extern uint32_t __ddr_vbase;
int __aie_flushcache_dir(void* pointer, unsigned bytes, int direction);
int bs_covert_cfg(AipImage*, AipImage*, uint32_t*, uint32_t*);
int bs_covert_step_start(AipImage*, uint32_t, int);
int bs_covert_step_wait();
int bs_covert_step_exit();
}

namespace fs2 {
constexpr int width = RVD_DETECTION_FS_WIDTH;
constexpr int height = RVD_DETECTION_FS_HEIGHT;
constexpr int edge = RVD_CROP_INPUT_SIZE;
constexpr size_t luma_bytes = width * height;
constexpr size_t input_bytes = luma_bytes * 3 / 2;
constexpr size_t output_bytes = edge * edge * 4;

constexpr int dma_bidirectional = 0;
constexpr int dma_to_device = 1;
constexpr int dma_from_device = 2;

inline uint32_t physical_address(const DdrMapping& mapping, const void* ptr, size_t bytes)
{
    const auto address = reinterpret_cast<uintptr_t>(ptr);
    if (address < mapping.virtual_base || !__ddr_pbase || mapping.virtual_base != __ddr_vbase ||
        bytes > mapping.size || address - mapping.virtual_base > mapping.size - bytes)
        return 0;
    const uint64_t physical = uint64_t{__ddr_pbase} + address - mapping.virtual_base;
    return physical + bytes <= UINT32_MAX ? static_cast<uint32_t>(physical) : 0;
}

inline int convert_tile(uint32_t source, uint32_t dest, int x, bool rgb)
{
    // Use Q20 versions of Raptor's full-range Q10 conversion coefficients.
    uint32_t coef[9] = {
        1048576, 0, 1436 * 1024, 1048576, 352 * 1024, 731 * 1024, 1048576, 1815 * 1024, 0,
    };
    uint32_t offsets[2] = {0, 128};
    AipImage src{source + static_cast<uint32_t>(x),
                 source + static_cast<uint32_t>(luma_bytes + x), 0, 0, edge, edge, width, 0};
    // Physical byte order measured on T41 with libaip H20230321.
    AipImage dst{dest, 0, rgb ? 1u : 11u, 0, edge, edge, edge * 4, 0};
    int rc = bs_covert_cfg(&src, &dst, coef, offsets);
    if (rc != 0)
        return rc;
    rc = bs_covert_step_start(&src, dst.y, edge);
    if (rc == 0)
        rc = bs_covert_step_wait();
    bs_covert_step_exit();
    return rc;
}
}
#endif
