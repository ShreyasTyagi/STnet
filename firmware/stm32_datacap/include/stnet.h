/* STNet C99 deployment wrapper: decodes GAP8 Frontnet (x, y) and runs the RL offload head. */
#ifndef STNET_H
#define STNET_H

#include "rl_offload_policy.h"

/* Decode unorm GAP8 output and return (out_x, out_y, out_action).
 *   raw_x, raw_unorm_y: dequantized GAP8 Frontnet head outputs (head_mode='unorm')
 *   prev_x, prev_y:     previous frame's decoded (x, y)
 *   kf_x, kf_y:         current Kalman filter estimate
 *   age_s:              seconds since last server update (clamped to <= 2.0f)
 *   busy:               1.0f if an offload is already in flight, else 0.0f
 */
static inline void stnet_step(
    float raw_x,
    float raw_unorm_y,
    float prev_x,
    float prev_y,
    float kf_x,
    float kf_y,
    float age_s,
    float busy,
    float *out_x,
    float *out_y,
    int *out_action
) {
    const float x = raw_x;
    const float y = -raw_unorm_y * x;
    const float dx = x - prev_x;
    const float dy = y - prev_y;
    const float innov_x = kf_x - x;
    const float innov_y = kf_y - y;
    const float clamped_age = age_s > 2.0f ? 2.0f : (age_s < 0.0f ? 0.0f : age_s);

    *out_x = x;
    *out_y = y;
    *out_action = rl_should_offload(x, y, dx, dy, innov_x, innov_y, clamped_age, busy);
}

#endif /* STNET_H */
