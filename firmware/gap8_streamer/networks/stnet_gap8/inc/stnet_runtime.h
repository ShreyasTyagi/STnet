/* Unified STnet GAP8 runtime: vis_proj + policy_head + kalman 2 with rewind & replay. */
#ifndef __STNET_RUNTIME_H__
#define __STNET_RUNTIME_H__

#include "stnet_weights.h"
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#define STNET_KF_R_GAP8   (0.012f)
#define STNET_KF_R_SRV    (0.0025f)
#define STNET_KF_Q_VV     (16.0f)
#define STNET_KF_RING_LEN (16)

typedef struct {
    float x, v, p_xx, p_xv, p_vv;
} stnet_kf1d_t;

typedef struct {
    uint32_t frame_id;
    float dt;
    float gx, gy;
    stnet_kf1d_t x_pre, y_pre;
} stnet_kf_hist_t;

typedef struct {
    stnet_kf1d_t x, y;
    stnet_kf_hist_t ring[STNET_KF_RING_LEN];
    int ring_head;
    int ring_count;
    uint32_t frame_id;

    bool initialized;
    float prev_x, prev_y;
    bool busy;
    uint32_t pending_frame_id;
    float pending_start_s;
    float last_offload_s;
    float last_rtt_s;
} stnet_state_t;

static stnet_state_t g_stnet;
uint16_t stnet_l7_sum[128];
float stnet_vis_feat[STNET_VIS_DIM > 0 ? STNET_VIS_DIM : 1];

/* Runs on Cluster Core 0: integer-only, zero stack, zero float! */
void stnet_capture_layer7(const uint8_t *l2_hwc) {
#if defined(STNET_ARCH_GAP_FUSION)
    for (int c = 0; c < 128; ++c) {
        uint16_t s = 0;
        for (int p = 0; p < 15; ++p) {
            s += (uint16_t)l2_hwc[p * 128 + c];
        }
        stnet_l7_sum[c] = s;
    }
#else
    (void)l2_hwc;
#endif
}

/* Runs on FC inside stnet_step: computes vis_proj(AvgPool(layer7)) */
static inline void stnet_compute_vis_feat(void) {
#if defined(STNET_ARCH_GAP_FUSION)
    const float scale = STNET_ACT7_SCALE / 15.0f;
    for (int o = 0; o < 16; ++o) {
        float acc = stnet_vp_b[o];
        const float *w = &stnet_vp_w[o * 128];
        for (int c = 0; c < 128; ++c) {
            acc += w[c] * ((float)stnet_l7_sum[c] * scale);
        }
        stnet_vis_feat[o] = acc > 0.0f ? acc : 0.0f;
    }
#endif
}

static inline void stnet_kf1d_predict(stnet_kf1d_t *k, float dt) {
    float q_dt = STNET_KF_Q_VV * (dt * dt);
    k->x = k->x + k->v * dt;
    k->p_xx = k->p_xx + 2.0f * k->p_xv * dt + k->p_vv * (dt * dt);
    k->p_xv = k->p_xv + k->p_vv * dt;
    k->p_vv = k->p_vv + q_dt;
}

static inline void stnet_kf1d_update(stnet_kf1d_t *k, float meas, float r_xx) {
    float y = meas - k->x;
    float s = r_xx + k->p_xx;
    float kx = k->p_xx / s;
    float kv = k->p_xv / s;
    k->x += y * kx;
    k->v += y * kv;
    k->p_xx -= k->p_xx * kx;
    k->p_xv -= k->p_xx * kv;
    k->p_vv -= k->p_xv * kv;
}

static inline void stnet_init(void) {
    memset(&g_stnet, 0, sizeof(g_stnet));
    g_stnet.last_rtt_s = 0.030f;
}

static inline int stnet_eval_policy(const float *state9) {
    static float in_vec[STNET_POL_IN_DIM];
    static float h1[STNET_POL_H1_DIM];
    static float h2[STNET_POL_H2_DIM];
    static float q[STNET_POL_OUT_DIM];
    stnet_compute_vis_feat();

    for (int i = 0; i < STNET_STATE_DIM; ++i) in_vec[i] = state9[i];
    for (int i = 0; i < STNET_VIS_DIM; ++i) in_vec[STNET_STATE_DIM + i] = stnet_vis_feat[i];

    for (int o = 0; o < STNET_POL_H1_DIM; ++o) {
        float acc = stnet_pol_b0[o];
        const float *w = &stnet_pol_w0[o * STNET_POL_IN_DIM];
        for (int i = 0; i < STNET_POL_IN_DIM; ++i) acc += w[i] * in_vec[i];
        h1[o] = acc > 0.0f ? acc : 0.0f;
    }
    for (int o = 0; o < STNET_POL_H2_DIM; ++o) {
        float acc = stnet_pol_b1[o];
        const float *w = &stnet_pol_w1[o * STNET_POL_H1_DIM];
        for (int i = 0; i < STNET_POL_H1_DIM; ++i) acc += w[i] * h1[i];
        h2[o] = acc > 0.0f ? acc : 0.0f;
    }
    for (int o = 0; o < STNET_POL_OUT_DIM; ++o) {
        float acc = stnet_pol_b2[o];
        const float *w = &stnet_pol_w2[o * STNET_POL_H2_DIM];
        for (int i = 0; i < STNET_POL_H2_DIM; ++i) acc += w[i] * h2[i];
        q[o] = acc;
    }
    return (q[1] > q[0]) ? 1 : 0;
}

static inline void stnet_on_server_pose(uint32_t src_frame_id, float srv_x, float srv_y, float now_s) {
    if (!g_stnet.initialized) return;
    if (g_stnet.busy) {
        g_stnet.last_rtt_s = now_s - g_stnet.pending_start_s;
        if (g_stnet.last_rtt_s < 0.0f) g_stnet.last_rtt_s = 0.0f;
        if (g_stnet.last_rtt_s > 0.5f) g_stnet.last_rtt_s = 0.5f;
        g_stnet.busy = false;
    }
    g_stnet.last_offload_s = now_s;

    int found_offset = -1;
    for (int k = 0; k < g_stnet.ring_count; ++k) {
        int idx = (g_stnet.ring_head - 1 - k + STNET_KF_RING_LEN) % STNET_KF_RING_LEN;
        if (g_stnet.ring[idx].frame_id == src_frame_id) {
            found_offset = k;
            break;
        }
    }
    if (found_offset < 0) {
        stnet_kf1d_update(&g_stnet.x, srv_x, STNET_KF_R_SRV);
        stnet_kf1d_update(&g_stnet.y, srv_y, STNET_KF_R_SRV);
        return;
    }

    int start_idx = (g_stnet.ring_head - 1 - found_offset + STNET_KF_RING_LEN) % STNET_KF_RING_LEN;
    g_stnet.x = g_stnet.ring[start_idx].x_pre;
    g_stnet.y = g_stnet.ring[start_idx].y_pre;
    stnet_kf1d_update(&g_stnet.x, srv_x, STNET_KF_R_SRV);
    stnet_kf1d_update(&g_stnet.y, srv_y, STNET_KF_R_SRV);

    for (int k = found_offset - 1; k >= 0; --k) {
        int idx = (g_stnet.ring_head - 1 - k + STNET_KF_RING_LEN) % STNET_KF_RING_LEN;
        stnet_kf1d_predict(&g_stnet.x, g_stnet.ring[idx].dt);
        stnet_kf1d_predict(&g_stnet.y, g_stnet.ring[idx].dt);
        stnet_kf1d_update(&g_stnet.x, g_stnet.ring[idx].gx, STNET_KF_R_GAP8);
        stnet_kf1d_update(&g_stnet.y, g_stnet.ring[idx].gy, STNET_KF_R_GAP8);
    }
}

static inline void stnet_step(
    float raw_x,
    float raw_unorm_y,
    float dt_s,
    float now_s,
    float *out_x,
    float *out_y,
    int *out_action,
    uint32_t *out_frame_id
) {
    float x = raw_x;
    float y = -raw_unorm_y * x;

    if (!g_stnet.initialized) {
        g_stnet.initialized = true;
        g_stnet.x = (stnet_kf1d_t){.x = x, .v = 0.0f, .p_xx = 100.0f, .p_xv = 0.0f, .p_vv = 10.0f};
        g_stnet.y = (stnet_kf1d_t){.x = y, .v = 0.0f, .p_xx = 100.0f, .p_xv = 0.0f, .p_vv = 10.0f};
        g_stnet.prev_x = x;
        g_stnet.prev_y = y;
        g_stnet.last_offload_s = now_s;
        *out_x = x;
        *out_y = y;
        *out_action = 0;
        *out_frame_id = ++g_stnet.frame_id;
        return;
    }

    if (g_stnet.busy && (now_s - g_stnet.pending_start_s) > 0.50f) {
        g_stnet.busy = false;
        g_stnet.last_rtt_s = 0.50f;
    }

    float age_s = now_s - g_stnet.last_offload_s;
    if (age_s < 0.0f) age_s = 0.0f;
    if (age_s > 2.0f) age_s = 2.0f;

    float state9[9] = {
        x, y,
        x - g_stnet.prev_x, y - g_stnet.prev_y,
        g_stnet.x.x - x, g_stnet.y.x - y,
        age_s,
        g_stnet.busy ? 1.0f : 0.0f,
        g_stnet.last_rtt_s
    };

    int action = stnet_eval_policy(state9);
    float dt = dt_s > 1e-3f ? dt_s : 1e-3f;
    uint32_t fid = ++g_stnet.frame_id;

    stnet_kf1d_predict(&g_stnet.x, dt);
    stnet_kf1d_predict(&g_stnet.y, dt);

    stnet_kf_hist_t *slot = &g_stnet.ring[g_stnet.ring_head];
    slot->frame_id = fid;
    slot->dt = dt;
    slot->gx = x;
    slot->gy = y;
    slot->x_pre = g_stnet.x;
    slot->y_pre = g_stnet.y;
    g_stnet.ring_head = (g_stnet.ring_head + 1) % STNET_KF_RING_LEN;
    if (g_stnet.ring_count < STNET_KF_RING_LEN) g_stnet.ring_count++;

    stnet_kf1d_update(&g_stnet.x, x, STNET_KF_R_GAP8);
    stnet_kf1d_update(&g_stnet.y, y, STNET_KF_R_GAP8);

    if (action == 1 && !g_stnet.busy) {
        g_stnet.busy = true;
        g_stnet.pending_frame_id = fid;
        g_stnet.pending_start_s = now_s;
    }

    g_stnet.prev_x = x;
    g_stnet.prev_y = y;

    *out_x = g_stnet.x.x;
    *out_y = g_stnet.y.x;
    *out_action = action;
    *out_frame_id = fid;
}

#endif /* __STNET_RUNTIME_H__ */
