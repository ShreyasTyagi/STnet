/*
 * Data-collection-only STM32 configuration:
 * Keeps 1:1 NanoCockpit Frontnet KF defaults and 50 Hz !STA forwarding to GAP8,
 * with zero flight/motor control.
 */

#pragma once

#include "FreeRTOS.h"

#define FRONTNET_TASK_NAME "FRONTNET"
#define FRONTNET_STACKSIZE (2 * configMINIMAL_STACK_SIZE)
#define FRONTNET_PRIORITY  (1)

#define STATE_FWD_TASK_NAME "STATE-FWD"
#define STATE_FWD_STACKSIZE (2 * configMINIMAL_STACK_SIZE)
#define STATE_FWD_PRIORITY  (1)

#define FRONTNET_INFERENCE_RATE_PERIOD M2T(1000)
#define FRONTNET_COMMAND_TIMEOUT       M2T(500)

/* Exact NanoCockpit 4-axis Kalman filter defaults */
#define FRONTNET_KF_DEFAULT_CONFIG ((frontnet_kf_t){                                                             \
  .x   = {.angle = false, .r_xx = 0.012f, .q_vv = 16.0f /* (48/8)*2.7f */, .state = {.p_xx = 100.0f, .p_xv = 0.0f, .p_vv = 10.0f}}, \
  .y   = {.angle = false, .r_xx = 0.012f, .q_vv = 16.0f /* (48/8)*2.7f */, .state = {.p_xx = 100.0f, .p_xv = 0.0f, .p_vv = 10.0f}}, \
  .z   = {.angle = false, .r_xx = 0.024f, .q_vv = 6.0f  /* (48/8)*1.0f */, .state = {.p_xx = 100.0f, .p_xv = 0.0f, .p_vv = 10.0f}}, \
  .phi = {.angle =  true, .r_xx = 0.080f, .q_vv = 16.0f /* (48/8)*5.3f */, .state = {.p_xx =  10.0f, .p_xv = 0.0f, .p_vv = 10.0f}}, \
})

/* 50 Hz state forwarding to GAP8 (proven clean UART1 rate) */
#define STATE_FWD_RATE          (50)
#define STATE_FWD_HISTORY_COUNT (50)
