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
    uint32_t pending_start_us;
    uint32_t last_offload_us;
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
    /* Guard non-finite meas without <math.h> (pulp_nn_utils.h redefines log2). */
    if (!(meas == meas) || meas > 1e6f || meas < -1e6f) {
        return;
    }
    const float p_xx = k->p_xx;
    const float p_xv = k->p_xv;
    const float y = meas - k->x;
    float s = r_xx + p_xx;
    if (s < 1e-6f) {
        s = 1e-6f;
    }
    const float kx = p_xx / s;
    const float kv = p_xv / s;
    k->x += y * kx;
    k->v += y * kv;
    k->p_xx = p_xx - p_xx * kx;
    k->p_xv = p_xv - p_xx * kv;
    k->p_vv = k->p_vv - p_xv * kv;
    if (k->p_xx < 1e-6f) {
        k->p_xx = 1e-6f;
    }
    if (k->p_vv < 1e-6f) {
        k->p_vv = 1e-6f;
    }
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

static inline void stnet_on_server_miss(uint32_t src_frame_id, uint32_t now_us) {
    if (!g_stnet.initialized) return;
    if (g_stnet.busy && (src_frame_id & 0xFFU) == (g_stnet.pending_frame_id & 0xFFU)) {
        float rtt_s = (float)(uint32_t)(now_us - g_stnet.pending_start_us) * 1e-6f;
        if (rtt_s < 0.0f) rtt_s = 0.0f;
        if (rtt_s > 0.5f) rtt_s = 0.5f;
        g_stnet.last_rtt_s = rtt_s;
        g_stnet.busy = false;
    }
}

static inline void stnet_on_server_pose(uint32_t src_frame_id, float srv_x, float srv_y, uint32_t now_us) {
    if (!g_stnet.initialized) return;
    const uint32_t fid = src_frame_id & 0xFFU;
    if (g_stnet.busy && fid == (g_stnet.pending_frame_id & 0xFFU)) {
        float rtt_s = (float)(uint32_t)(now_us - g_stnet.pending_start_us) * 1e-6f;
        if (rtt_s < 0.0f) rtt_s = 0.0f;
        if (rtt_s > 0.5f) rtt_s = 0.5f;
        g_stnet.last_rtt_s = rtt_s;
        g_stnet.busy = false;
    }
    if (!(srv_x == srv_x) || !(srv_y == srv_y) ||
        srv_x > 1e4f || srv_x < -1e4f || srv_y > 1e4f || srv_y < -1e4f) {
        return;
    }

    int found_offset = -1;
    for (int k = 0; k < g_stnet.ring_count; ++k) {
        int idx = (g_stnet.ring_head - 1 - k + STNET_KF_RING_LEN) % STNET_KF_RING_LEN;
        if (g_stnet.ring[idx].frame_id == fid) {
            found_offset = k;
            break;
        }
    }
    /* Discard stale delayed replies (> 16 frames old) without corrupting KF state. */
    if (found_offset < 0) {
        return;
    }

    g_stnet.last_offload_us = now_us;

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
    float decoded_x,
    float decoded_y,
    float dt_s,
    uint32_t now_us,
    uint8_t cam_frame_id,
    bool offload_ready,
    float *out_x,
    float *out_y,
    int *out_action
) {
    /* network_dequantize_output() already decoded unorm y = -u_norm * x. */
    float x = decoded_x;
    float y = decoded_y;
    if (!(x == x) || x > 1e4f || x < -1e4f) {
        x = g_stnet.initialized ? g_stnet.x.x : 1.5f;
    }
    if (!(y == y) || y > 1e4f || y < -1e4f) {
        y = g_stnet.initialized ? g_stnet.y.x : 0.0f;
    }
    float dt = dt_s < 1e-3f ? 1e-3f : (dt_s > 0.50f ? 0.50f : dt_s);
    const uint32_t fid = (uint32_t)cam_frame_id;

    if (!g_stnet.initialized) {
        g_stnet.initialized = true;
        g_stnet.x = (stnet_kf1d_t){.x = x, .v = 0.0f, .p_xx = 100.0f, .p_xv = 0.0f, .p_vv = 10.0f};
        g_stnet.y = (stnet_kf1d_t){.x = y, .v = 0.0f, .p_xx = 100.0f, .p_xv = 0.0f, .p_vv = 10.0f};
        g_stnet.ring[0] = (stnet_kf_hist_t){
            .frame_id = fid,
            .dt = dt,
            .gx = x,
            .gy = y,
            .x_pre = g_stnet.x,
            .y_pre = g_stnet.y
        };
        g_stnet.ring_head = 1;
        g_stnet.ring_count = 1;
        g_stnet.prev_x = x;
        g_stnet.prev_y = y;
        g_stnet.last_offload_us = now_us;
        *out_x = x;
        *out_y = y;
        *out_action = 0;
        return;
    }

    if (g_stnet.busy && (uint32_t)(now_us - g_stnet.pending_start_us) > 500000U) {
        g_stnet.busy = false;
        g_stnet.last_rtt_s = 0.50f;
    }

    float age_s = (float)(uint32_t)(now_us - g_stnet.last_offload_us) * 1e-6f;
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

    int did_offload = (action == 1 && !g_stnet.busy && offload_ready) ? 1 : 0;
    if (did_offload) {
        g_stnet.busy = true;
        g_stnet.pending_frame_id = fid;
        g_stnet.pending_start_us = now_us;
    }

    g_stnet.prev_x = x;
    g_stnet.prev_y = y;

    *out_x = g_stnet.x.x;
    *out_y = g_stnet.y.x;
    *out_action = did_offload;
}

#endif /* __STNET_RUNTIME_H__ */
