/*
 * GAP8 STnet + kalman 2 (rewind & replay) unbreakable firmware entrypoint.
 *
 * Hard real-time 30 Hz camera -> STnet -> kalman 2 -> UART1 (!INF) loop NEVER
 * waits on Wi-Fi or CPX SPI. Offloads are fire-and-forget via a single 25.7 KB
 * L2 staging buffer; server pose replies return over Wi-Fi CPX (25 B
 * offboard_buffer_t, STREAMER_TYPE_INFERENCE) while keeping NINA and STM32
 * binaries unmodified (UART1 !SRV remains as a fallback).
 */

#include "config.h"
#include "coroutine.h"
#include "camera.h"
#include "cluster.h"
#include "cpx/cpx.h"
#include "debug.h"
#include "rng.h"
#include "soc.h"
#include "streamer.h"
#include "time.h"
#include "trace.h"
#include "queue.h"
#include "uart.h"
#include "uart_protocol.h"

#include "mem.h"
#include "network.h"
#include "pulp_nn_utils.h"
#if __has_include("stnet_runtime.h")
#define USE_STNET_RUNTIME 1
#include "stnet_runtime.h"
#endif

#include <pmsis.h>
#include <bsp/ram.h>

#include <math.h>
#include <stdbool.h>
#include <string.h>

static uart_t uart;
static uart_protocol_t uart_protocol;
static camera_t camera;
static cpx_t cpx;
static streamer_t streamer;
static pi_device_t cluster;

static PI_FC_L1 state_msg_t latest_state;
static PI_FC_L1 uint32_t state_timestamp;

static PI_FC_L1 tof_msg_t latest_tof;
static PI_FC_L1 uint32_t tof_timestamp;

static PI_L2 inference_stamped_msg_t latest_inference;

static streamer_frame_t offload_staging;
static PI_FC_L1 volatile bool offload_tx_busy = false;
static pi_task_t offload_done_task;

static PI_FC_L1 co_fn_ctx_t streamer_rx_ctx;
CO_FN_DECLARE(streamer_rx_task);

#ifdef NETWORK_ONBOARD_INFERENCE
static PI_FC_L1 volatile bool uart_tx_busy = false;
static pi_task_t uart_tx_done_task;

static PI_FC_L1 co_fn_ctx_t inference_ctx;
static PI_FC_L1 co_event_t inference_done;
static PI_FC_L1 bool inference_busy = false;
static PI_FC_L1 frame_t *inference_frame = NULL;
static PI_FC_L1 uint32_t inference_stm32_ts = 0;

CO_FN_DECLARE(inference_task);

static void uart_tx_done_cb(void *arg) {
    (void)arg;
    uart_tx_busy = false;
}
#endif

static void *l2_buffer;
static size_t l2_buffer_size;

static pi_device_t *ram;
static void *test_input_l3;

static void offload_tx_done_cb(void *arg) {
    (void)arg;
    offload_tx_busy = false;
}

#ifdef NETWORK_ONBOARD_INFERENCE
CO_FN_BEGIN(inference_task, void *, arg)
{
    (void)arg;
    static PI_FC_L1 co_event_t network_done;
    static PI_FC_L1 float network_output[NETWORK_OUTPUT_COUNT];
#ifdef USE_STNET_RUNTIME
    static PI_FC_L1 uint32_t last_us = 0;
#endif

    trace_set(TRACE_USER_0, true);
    network_run_async(inference_frame->buffer, l2_buffer, l2_buffer, l2_buffer_size, 0, &cluster, NULL, co_event_init(&network_done));
    CO_WAIT(&network_done);

    network_dequantize_output(l2_buffer, network_output);
    trace_set(TRACE_USER_0, false);

#ifdef USE_STNET_RUNTIME
    uint32_t now_us = time_get_us();
    float dt_s = (last_us == 0) ? (1.0f / HIMAX_FRAME_RATE) : ((float)(uint32_t)(now_us - last_us) * 1e-6f);
    last_us = now_us;

    float kf_x = network_output[0];
    float kf_y = network_output[1];
    int did_offload = 0;
    stnet_step(
        network_output[0],
        network_output[1],
        dt_s,
        now_us,
        inference_frame->frame_id,
        !offload_tx_busy,
        &kf_x,
        &kf_y,
        &did_offload
    );

    latest_inference = (inference_stamped_msg_t) {
        .stm32_timestamp = inference_stm32_ts,
        .x = kf_x,
        .y = kf_y,
        .z = 0.0f,
        .phi = (float)did_offload,
    };
#else
    int did_offload = 1;
    latest_inference = (inference_stamped_msg_t) {
        .stm32_timestamp = inference_stm32_ts,
        .x = network_output[0],
        .y = network_output[1],
        .z = network_output[2],
        .phi = network_output[3],
    };
#endif

    // Fire-and-forget async offload: NEVER CO_WAIT on SPI/Wi-Fi inside inference_task.
    if (did_offload && !offload_tx_busy) {
        offload_tx_busy = true;
        memcpy(
            offload_staging.payload->buffer,
            inference_frame->buffer,
            CAMERA_CROP_WIDTH * CAMERA_CROP_HEIGHT * CAMERA_CROP_BPP
        );
        streamer_send_staging_async(
            &streamer,
            &offload_staging,
            inference_frame->frame_id,
            inference_frame->frame_timestamp,
            &latest_state, state_timestamp,
            &latest_tof, tof_timestamp,
            &latest_inference,
            pi_task_callback(&offload_done_task, offload_tx_done_cb, NULL)
        );
    }

    // Fire-and-forget UART1 !INF TX: NEVER stall inference on UART TX completion.
    if (!uart_tx_busy) {
        uart_tx_busy = true;
        uart_protocol_send_inference_async(
            &uart_protocol,
            &latest_inference,
            pi_task_callback(&uart_tx_done_task, uart_tx_done_cb, NULL)
        );
    }

    inference_busy = false;
}
CO_FN_END()
#endif

CO_FN_BEGIN(camera_callback, frame_t *, camera_frame)
{
#ifdef NETWORK_ONBOARD_INFERENCE
    while (inference_busy) {
        CO_WAIT(&inference_done);
    }
    inference_busy = true;
    inference_frame = camera_frame;
    inference_stm32_ts = latest_state.timestamp;
    co_fn_push_start(
        &inference_ctx,
        inference_task,
        NULL,
        co_event_init(&inference_done)
    );
    CO_WAIT(&inference_done);
#else
    if (!offload_tx_busy) {
        offload_tx_busy = true;
        memcpy(
            offload_staging.payload->buffer,
            camera_frame->buffer,
            CAMERA_CROP_WIDTH * CAMERA_CROP_HEIGHT * CAMERA_CROP_BPP
        );
        streamer_send_staging_async(
            &streamer,
            &offload_staging,
            camera_frame->frame_id,
            camera_frame->frame_timestamp,
            &latest_state, state_timestamp,
            &latest_tof, tof_timestamp,
            &latest_inference,
            pi_task_callback(&offload_done_task, offload_tx_done_cb, NULL)
        );
    }
#endif
}
CO_FN_END()

CO_FN_BEGIN(streamer_rx_task, void *, arg)
{
    (void)arg;
    static PI_L2    offboard_buffer_t offboard_buffer;
    static PI_FC_L1 streamer_buffer_t offboard_buffer_rx;
    static PI_FC_L1 co_event_t done_task;

    while (true) {
        streamer_buffer_init(&offboard_buffer_rx, &offboard_buffer, sizeof(offboard_buffer));
        streamer_receive_buffer_async(&streamer, &offboard_buffer_rx, co_event_init(&done_task));
        CO_WAIT(&done_task);

        if (offboard_buffer_rx.type != STREAMER_TYPE_INFERENCE) {
            VERBOSE_PRINT("discarded streamer buffer type %d (expected %d)\n", offboard_buffer_rx.type, STREAMER_TYPE_INFERENCE);
            continue;
        }

#ifdef USE_STNET_RUNTIME
        uint32_t now_us = time_get_us();
        uint32_t fid = (uint32_t)offboard_buffer.stats.reply_frame_id;
        if (offboard_buffer.inference_stamped.stm32_timestamp != 0U) {
            stnet_on_server_pose(
                fid,
                offboard_buffer.inference_stamped.x,
                offboard_buffer.inference_stamped.y,
                now_us
            );
        } else {
            stnet_on_server_miss(fid, now_us);
        }
#endif

        streamer_stats_frame_completed(&streamer, &offboard_buffer.stats);
    }
}
CO_FN_END()

CO_FN_BEGIN(uart_callback, uart_msg_t *, message)
{
    if (memcmp(message->header, UART_STATE_MSG_HEADER, UART_HEADER_LENGTH) == 0) {
        latest_state = message->state;
        state_timestamp = message->recv_timestamp;
    } else if (memcmp(message->header, UART_SRV_MSG_HEADER, UART_HEADER_LENGTH) == 0) {
#ifdef USE_STNET_RUNTIME
        if (message->srv.detected != 0) {
            stnet_on_server_pose(
                (uint32_t)message->srv.frame_id,
                message->srv.x,
                message->srv.y,
                message->recv_timestamp
            );
        } else {
            stnet_on_server_miss((uint32_t)message->srv.frame_id, message->recv_timestamp);
        }
#endif
    } else if (memcmp(message->header, UART_RNG_MSG_HEADER, UART_HEADER_LENGTH) == 0) {
        rng_push_entropy(message->rng.entropy);
    } else if (memcmp(message->header, UART_TOF_MSG_HEADER, UART_HEADER_LENGTH) == 0) {
        latest_tof = message->tof;
        tof_timestamp = message->recv_timestamp;
    }
}
CO_FN_END()

static void main_task(void) {
    soc_init();

    uart_init(&uart);
    uart_protocol_init(&uart_protocol, &uart, uart_callback);

    camera_init(&camera, camera_callback);

    cpx_init(&cpx);

    streamer_init(&streamer, &camera, &cpx);
    camera_init_frames_alloc(&camera);
    streamer_alloc_staging(&streamer, &offload_staging);

    cluster_init(&cluster);

#ifdef USE_STNET_RUNTIME
    stnet_init();
#endif

#ifdef NETWORK_ONBOARD_INFERENCE
    mem_init();
    network_init();

    memory_dump(&cluster);

    ram = get_ram_ptr();
    test_input_l3 = ram_malloc(NETWORK_INPUT_SIZE);
    load_file_to_ram(test_input_l3, "inputs.hex");

    l2_buffer_size = NETWORK_L2_BUFFER_SIZE;
    l2_buffer = pi_l2_malloc(l2_buffer_size);
    VERBOSE_PRINT("Network:\t\t\t%s, %dB @ L2, 0x%08x\n", l2_buffer?"OK":"Failed", l2_buffer_size, l2_buffer);
    if (!l2_buffer) {
        pmsis_exit(-1);
    }
#endif

    memory_dump(&cluster);

    trace_init();

    VERBOSE_PRINT("\n\t *** Initialization done ***\n\n");

    uart_protocol_start(&uart_protocol);
    camera_start(&camera);
    cpx_start(&cpx);
    co_fn_push_start(&streamer_rx_ctx, streamer_rx_task, NULL, NULL);

    while (true) {
        pi_yield();
    }

    pmsis_exit(0);
}

int main(void) {
    VERBOSE_PRINT("\n\n\t *** PMSIS Kickoff ***\n\n");

    return pmsis_kickoff((void *)main_task);
}
