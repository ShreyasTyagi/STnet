/*
 * datacap_main.c — Data-collection-only STM32 app (no flight, onboard Frontnet KF).
 *
 * 1. Forwards 50 Hz !STA drone state over UART1 to GAP8 (via stateFwdInit()) so
 *    streamed AI-deck frames carry live STM32 timestamps & pose.
 * 2. Receives GAP8 Frontnet inferences via frontnet_aideck_protocol.c.
 * 3. Computes world-frame subject pose + 1:1 Frontnet Kalman filter update and
 *    exposes raw & filtered telemetry via Crazyradio LOG_GROUP(frontnet).
 * 4. Strictly zero flight / motor commands (never includes commander.h).
 */

#include "frontnet_config.h"
#include "frontnet_types.h"
#include "frontnet_inference.h"
#include "frontnet_kf.h"
#include "frontnet_state_fwd.h"

#define DEBUG_MODULE "DATACAP"

#include "FreeRTOS.h"
#include "task.h"
#include "queue.h"

#include "app.h"
#include "debug.h"
#include "log.h"
#include "param.h"
#include "stabilizer.h"
#include "static_mem.h"
#include "system.h"
#include "usec_time.h"

#include <math.h>
#include <stdbool.h>
#include <stdint.h>

static bool isInit = false;

static QueueHandle_t commandQueue;
STATIC_MEM_QUEUE_ALLOC(commandQueue, 1, sizeof(inference_stamped_t));

STATIC_MEM_TASK_ALLOC(datacapTask, FRONTNET_STACKSIZE);

static bool useInferenceTimeState = true;
static frontnet_kf_t kf = FRONTNET_KF_DEFAULT_CONFIG;

static uint32_t lastInference = 0;
static uint32_t lastRateUpdate = 0;
static uint32_t inferencesSinceRateUpdate = 0;
static uint8_t averageInferenceRate = 0;
static uint32_t inferenceLatency = 0;
static uint32_t kfLatencyUs = 0;

static state_t state;
static inference_stamped_t inference;
static odometry_t subjectOdom;

static void computeSubjectPoseInOdomFrame(
    const inference_stamped_t *inf,
    const state_t *st,
    pose_t *subjectPose)
{
  float statePhi = radians(st->attitude.yaw);
  float sn = sinf(statePhi);
  float cs = cosf(statePhi);

  *subjectPose = (pose_t){
    .position = {
      .timestamp = inf->stm32_timestamp,
      .x = st->position.x + cs * inf->x - sn * inf->y,
      .y = st->position.y + sn * inf->x + cs * inf->y,
      .z = st->position.z + inf->z,
    },
    .attitude = {
      .timestamp = inf->stm32_timestamp,
      .roll  = 0.0f,
      .pitch = 0.0f,
      .yaw   = statePhi + inf->phi + M_PI_F,
    }
  };
}

void frontnetEnqueueInference(const inference_stamped_t *inf)
{
  xQueueOverwrite(commandQueue, inf);
}

static void datacapTask(void *_param)
{
  systemWaitStart();

  while (true) {
    inference_stamped_t rxInf;
    bool gotInf = xQueueReceive(commandQueue, &rxInf, FRONTNET_COMMAND_TIMEOUT);

    stateCompressed_t latestCompressed;
    stabilizerGetLatestState(&latestCompressed);
    stabilizerDecompressState(&latestCompressed, &state);

    uint32_t nowTicks = xTaskGetTickCount();
    if (gotInf) {
      inference = rxInf;
      lastInference = nowTicks;
      inferencesSinceRateUpdate += 1;

      inferenceLatency = (inference.stm32_timestamp != 0)
                           ? T2M(nowTicks - inference.stm32_timestamp)
                           : 0;

      state_t inferenceState = state;
      if (useInferenceTimeState && inference.stm32_timestamp != 0) {
        stateCompressed_t histCompressed;
        if (stateFwdDequeueAtTimestamp(inference.stm32_timestamp, &histCompressed)) {
          stabilizerDecompressState(&histCompressed, &inferenceState);
        }
      }

      pose_t subjectPose;
      computeSubjectPoseInOdomFrame(&inference, &inferenceState, &subjectPose);
      if (subjectPose.position.timestamp == 0) {
        subjectPose.position.timestamp = nowTicks;
        subjectPose.attitude.timestamp = nowTicks;
      }

      uint64_t t0 = usecTimestamp();
      frontnetKfUpdate(&kf, &subjectPose, &subjectOdom);
      kfLatencyUs = (uint32_t)(usecTimestamp() - t0);
    }

    uint32_t rateDt = nowTicks - lastRateUpdate;
    if (rateDt > FRONTNET_INFERENCE_RATE_PERIOD) {
      float hz = inferencesSinceRateUpdate / T2S(rateDt);
      averageInferenceRate = (uint8_t)roundf(hz);
      lastRateUpdate = nowTicks;
      inferencesSinceRateUpdate = 0;
    }
  }
}

void appInit()
{
  if (isInit) {
    return;
  }

  commandQueue = STATIC_MEM_QUEUE_CREATE(commandQueue);
  ASSERT(commandQueue);

  stateFwdInit();

  STATIC_MEM_TASK_CREATE(datacapTask, datacapTask, FRONTNET_TASK_NAME, NULL, FRONTNET_PRIORITY);
  isInit = true;

  DEBUG_PRINT("Data-collection-only Frontnet KF started (no flight)\n");
}

PARAM_GROUP_START(frontnet)
PARAM_ADD(PARAM_UINT8, infer_t_state, &useInferenceTimeState)
PARAM_ADD(PARAM_UINT8, bypass_kf, &kf.bypassFilter)
PARAM_ADD(PARAM_FLOAT, kalman_x_r, &kf.x.r_xx)
PARAM_ADD(PARAM_FLOAT, kalman_x_q, &kf.x.q_vv)
PARAM_ADD(PARAM_FLOAT, kalman_y_r, &kf.y.r_xx)
PARAM_ADD(PARAM_FLOAT, kalman_y_q, &kf.y.q_vv)
PARAM_ADD(PARAM_FLOAT, kalman_z_r, &kf.z.r_xx)
PARAM_ADD(PARAM_FLOAT, kalman_z_q, &kf.z.q_vv)
PARAM_ADD(PARAM_FLOAT, kalman_phi_r, &kf.phi.r_xx)
PARAM_ADD(PARAM_FLOAT, kalman_phi_q, &kf.phi.q_vv)
PARAM_GROUP_STOP(frontnet)

LOG_GROUP_START(frontnet)
LOG_ADD(LOG_UINT32, lastUpdate, &lastInference)
LOG_ADD(LOG_UINT8, update_frequency, &averageInferenceRate)
LOG_ADD(LOG_UINT32, inf_latency, &inferenceLatency)
LOG_ADD(LOG_UINT32, kf_us, &kfLatencyUs)

LOG_ADD(LOG_FLOAT, x, &inference.x)
LOG_ADD(LOG_FLOAT, y, &inference.y)
LOG_ADD(LOG_FLOAT, z, &inference.z)
LOG_ADD(LOG_FLOAT, phi, &inference.phi)

LOG_ADD(LOG_FLOAT, f_x, &subjectOdom.pose.position.x)
LOG_ADD(LOG_FLOAT, f_y, &subjectOdom.pose.position.y)
LOG_ADD(LOG_FLOAT, f_z, &subjectOdom.pose.position.z)
LOG_ADD(LOG_FLOAT, f_phi, &subjectOdom.pose.attitude.yaw)
LOG_ADD(LOG_FLOAT, f_vx, &subjectOdom.twist.linear.x)
LOG_ADD(LOG_FLOAT, f_vy, &subjectOdom.twist.linear.y)
LOG_ADD(LOG_FLOAT, f_vz, &subjectOdom.twist.linear.z)
LOG_ADD(LOG_FLOAT, f_vphi, &subjectOdom.twist.angular.yaw)
LOG_GROUP_STOP(frontnet)
