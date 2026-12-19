/* Auto-generated GAP8 post-processing for head_mode=unorm */
#ifndef __GAP8_FRONTNET_POSTPROCESS_H__
#define __GAP8_FRONTNET_POSTPROCESS_H__

#include <math.h>

static inline void gap8_frontnet_postprocess_pose(
    const float *net_out,
    float *x,
    float *y,
    float *z,
    float *phi
) {
    *x = net_out[0];
    *y = -net_out[1] * net_out[0];
    *z = net_out[2];
    *phi = net_out[3];
}

#endif /* __GAP8_FRONTNET_POSTPROCESS_H__ */
