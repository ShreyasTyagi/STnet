/*
 * tracking_min3d.c — Bare-minimum, zero-bloat STM32 tracker & GAP8 UART bridge.
 *
 * Stripped down to prevent STM32 CPU/CCM/IRQ saturation:
 *   - ZERO extra FreeRTOS tasks (removed 100 Hz fwdTask).
 *   - ZERO stateQueue (saves 1,976 B CCM + 1,200 B SRAM stack).
 *   - ZERO TRNG polling / frontnet_rng / frontnet_aideck_protocol indirection.
 *   - Single 50 Hz loop with at most 1 UART1 DMA TX per 20 ms tick (~25/s vs 200/s):
 *       * Priority: forward latest 12 B Crazyradio AppChannel pose as 20 B !SRV + CRC32.
 *       * Otherwise every 2nd tick (25 Hz): send latest 40 B !STA state + CRC32.
 *   - Minimal telemetry logs read by run_offload_dashboard.py.
 */

#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#include "FreeRTOS.h"
#include "task.h"

#include "aideck_protocol.h"
#include "app.h"
#include "app_channel.h"
#include "commander.h"
#include "crc32.h"
#include "log.h"
#include "param.h"
#include "stabilizer.h"
#include "uart1.h"

#define LOOP_MS      20U
#define DT           (0.02f)
#define LOOP_TICKS   M2T(LOOP_MS)
#define STALE_TICKS  M2T(250U)
#define TAKEOFF_DZ   (0.40f * DT)
#define LAND_DZ      (0.40f * DT)
#define LAND_CUT_Z   (0.12f)
#define STOP_CYCLES  25

#define TRACK_PRIORITY COMMANDER_PRIORITY_EXTRX

/* ================================================================== */
/* Wire Structs (Crazyradio AppChannel -> GAP8 UART1 "!SRV")          */
/* ================================================================== */

typedef struct {
  uint16_t frame_id;
  uint8_t  detected;
  uint8_t  reserved;
  float    srv_x;
  float    srv_y;
} __attribute__((packed)) srv_app_pkt_t;

typedef struct {
  uint8_t  header[4];
  uint16_t frame_id;
  uint8_t  detected;
  uint8_t  reserved;
  float    srv_x;
  float    srv_y;
  uint32_t checksum;
} __attribute__((packed)) srv_uart_msg_t;

_Static_assert(sizeof(srv_app_pkt_t) == 12, "srv_app_pkt_t must be 12 bytes");
_Static_assert(sizeof(srv_uart_msg_t) == 20, "srv_uart_msg_t must be 20 bytes");

/* ================================================================== */
/* Lock-free Seqlock Inference Shared State (x, y, tick only)         */
/* ================================================================== */

typedef struct {
  volatile uint32_t seq;
  volatile float    x, y;
  volatile uint32_t tick;
} trk_shared_t;

static trk_shared_t g_inf = {0};

void inference_stamped_callback(inference_stamped_t *inf)
{
  const uint32_t s = g_inf.seq + 1U;
  g_inf.seq = s;
  __asm volatile("dmb" ::: "memory");
  g_inf.x    = inf->x;
  g_inf.y    = inf->y;
  g_inf.tick = xTaskGetTickCount();
  __asm volatile("dmb" ::: "memory");
  g_inf.seq = s + 1U;
}

static inline void read_inf_lockfree(float *x, float *y, uint32_t *tick)
{
  for (;;) {
    const uint32_t s1 = g_inf.seq;
    if (s1 & 1U) {
      continue;
    }
    __asm volatile("dmb" ::: "memory");
    const float lx    = g_inf.x;
    const float ly    = g_inf.y;
    const uint32_t lt = g_inf.tick;
    __asm volatile("dmb" ::: "memory");
    if (s1 == g_inf.seq) {
      *x    = lx;
      *y    = ly;
      *tick = lt;
      return;
    }
  }
}

/* ================================================================== */
/* Params                                                             */
/* ================================================================== */

static uint8_t enable      = 0;

static float   hoverZ      = 0.80f;
static float   alpha       = 0.30f;

static float   desiredDist = 1.50f;
static float   distKp      = 0.60f;
static float   latKp       = 0.80f;

static float   velMax      = 0.25f;
static float   yawMax      = 25.0f;
static float   accelMax    = 0.80f;

static float   yawKp       = 30.0f;
static float   bearFloor   = 0.80f;

/* ================================================================== */
/* Logs (bare minimum required by dashboard)                          */
/* ================================================================== */

static uint8_t  lState    = 0;
static uint8_t  lFresh    = 0;
static uint8_t  lSatXY    = 0;
static uint8_t  lSatYaw   = 0;
static uint16_t lSrvRxCnt = 0;

static float    lX        = 0.0f;
static float    lY        = 0.0f;
static float    lVx       = 0.0f;
static float    lVy       = 0.0f;
static float    lYawCmd   = 0.0f;
static float    lZTgt     = 0.0f;

/* ================================================================== */
/* Fast Math, Pre-allocated Setpoint & UART1 Bridge Buffers           */
/* ================================================================== */

static inline float clampSat(float v, float lim, uint8_t *sat)
{
  if (v >  lim) { *sat = 1U; return  lim; }
  if (v < -lim) { *sat = 1U; return -lim; }
  return v;
}

static inline float slewLimit(float prev, float target, float maxStep)
{
  const float d = target - prev;
  if (d >  maxStep) return prev + maxStep;
  if (d < -maxStep) return prev - maxStep;
  return target;
}

static inline float fast_atan2_pos_x(float y, float x)
{
  const float ay = (y >= 0.0f) ? y : -y;
  float r, ang;
  if (ay <= x) {
    r = y / x;
    ang = r / (1.0f + 0.28125f * r * r);
  } else {
    r = x / ay;
    const float base = 1.5707963f - r / (1.0f + 0.28125f * r * r);
    ang = (y >= 0.0f) ? base : -base;
  }
  return ang;
}

static setpoint_t g_sp;
static srv_uart_msg_t g_srv_msg;
static state_msg_t g_sta_msg;

static inline void initSetpointTemplate(void)
{
  memset(&g_sp, 0, sizeof(g_sp));
  g_sp.velocity_body = true;
  g_sp.mode.x   = modeVelocity;
  g_sp.mode.y   = modeVelocity;
  g_sp.mode.z   = modeAbs;
  g_sp.mode.yaw = modeVelocity;

  g_srv_msg.header[0] = '!';
  g_srv_msg.header[1] = 'S';
  g_srv_msg.header[2] = 'R';
  g_srv_msg.header[3] = 'V';
}

static inline void sendSetpoint(float vx, float vy, float yawRateDps, float zAbs)
{
  g_sp.velocity.x       = vx;
  g_sp.velocity.y       = vy;
  g_sp.position.z       = zAbs;
  g_sp.attitudeRate.yaw = yawRateDps;
  commanderSetSetpoint(&g_sp, TRACK_PRIORITY);
}

static inline void sendStop(void)
{
  setpoint_t sp;
  memset(&sp, 0, sizeof(sp));
  commanderSetSetpoint(&sp, TRACK_PRIORITY);
}

static inline bool forwardPendingServerPose(void)
{
  srv_app_pkt_t rx;
  srv_app_pkt_t latest;
  bool got = false;
  while (appchannelReceivePacket(&rx, sizeof(rx), 0) == sizeof(rx)) {
    latest = rx;
    got = true;
  }
  if (!got) {
    return false;
  }
  g_srv_msg.frame_id = latest.frame_id;
  g_srv_msg.detected = latest.detected;
  g_srv_msg.reserved = latest.reserved;
  g_srv_msg.srv_x    = latest.srv_x;
  g_srv_msg.srv_y    = latest.srv_y;
  g_srv_msg.checksum = crc32CalculateBuffer(&g_srv_msg, sizeof(g_srv_msg) - sizeof(g_srv_msg.checksum));
  uart1SendDataDmaBlocking(sizeof(g_srv_msg), (uint8_t *)&g_srv_msg);
  lSrvRxCnt++;
  return true;
}

static inline void forwardStateToGap8(void)
{
  stateCompressed_t st;
  stabilizerGetLatestState(&st);
  g_sta_msg.timestamp = st.timestamp;
  g_sta_msg.x         = st.x;
  g_sta_msg.y         = st.y;
  g_sta_msg.z         = st.z;
  g_sta_msg.vx        = st.vx;
  g_sta_msg.vy        = st.vy;
  g_sta_msg.vz        = st.vz;
  g_sta_msg.ax        = st.ax;
  g_sta_msg.ay        = st.ay;
  g_sta_msg.az        = st.az;
  g_sta_msg.quat      = st.quat;
  g_sta_msg.rateRoll  = st.rateRoll;
  g_sta_msg.ratePitch = st.ratePitch;
  g_sta_msg.rateYaw   = st.rateYaw;
  send_state_msg(&g_sta_msg);
}

/* ================================================================== */

enum { ST_IDLE = 0, ST_TAKEOFF, ST_TRACK, ST_LAND, ST_STOP };

void appMain(void)
{
  initSetpointTemplate();

  const logVarId_t idZ = logGetVarId("stateEstimate", "z");

  float xF = 0.0f, yF = 0.0f;
  float prevVx = 0.0f, prevVy = 0.0f;
  bool  filtInit = false;
  float zTgt = 0.0f;
  int   state = ST_IDLE;
  int   stopCount = 0;
  uint8_t staDiv = 0U;

  TickType_t wake = xTaskGetTickCount();

  while (1) {
    vTaskDelayUntil(&wake, LOOP_TICKS);
    const uint32_t now = xTaskGetTickCount();

    float sx, sy;
    uint32_t stick;
    read_inf_lockfree(&sx, &sy, &stick);

    const bool fresh = (uint32_t)(now - stick) < STALE_TICKS;
    lFresh = fresh ? 1U : 0U;

    if (fresh) {
      if (!filtInit) {
        xF = sx; yF = sy;
        filtInit = true;
      } else {
        xF += alpha * (sx - xF);
        yF += alpha * (sy - yF);
      }
    } else {
      filtInit = false;
    }
    lX = xF; lY = yF;

    float vx = 0.0f, vy = 0.0f, yawCmd = 0.0f;
    uint8_t satXY = 0U, satYaw = 0U;
    const float dvMax = accelMax * DT;

    if (fresh && filtInit) {
      const float rawVx = clampSat(distKp * (xF - desiredDist), velMax, &satXY);
      const float rawVy = clampSat(latKp  * yF,                 velMax, &satXY);
      vx = slewLimit(prevVx, rawVx, dvMax);
      vy = slewLimit(prevVy, rawVy, dvMax);

      const float xClamped = (xF > bearFloor) ? xF : bearFloor;
      yawCmd = clampSat(yawKp * fast_atan2_pos_x(yF, xClamped), yawMax, &satYaw);
    } else {
      vx = slewLimit(prevVx, 0.0f, dvMax);
      vy = slewLimit(prevVy, 0.0f, dvMax);
    }
    prevVx = vx;
    prevVy = vy;

    lVx = vx; lVy = vy; lYawCmd = yawCmd;
    lSatXY = satXY; lSatYaw = satYaw;

    switch (state) {
      case ST_IDLE:
        if (enable) { zTgt = logGetFloat(idZ); state = ST_TAKEOFF; }
        break;

      case ST_TAKEOFF:
        zTgt += TAKEOFF_DZ;
        if (zTgt >= hoverZ) { zTgt = hoverZ; state = ST_TRACK; }
        sendSetpoint(0.0f, 0.0f, 0.0f, zTgt);
        if (!enable) state = ST_LAND;
        break;

      case ST_TRACK:
        zTgt = hoverZ;
        sendSetpoint(vx, vy, yawCmd, zTgt);
        if (!enable) state = ST_LAND;
        break;

      case ST_LAND:
        zTgt -= LAND_DZ;
        sendSetpoint(0.0f, 0.0f, 0.0f, zTgt > 0.0f ? zTgt : 0.0f);
        if (zTgt <= LAND_CUT_Z) { stopCount = STOP_CYCLES; state = ST_STOP; }
        break;

      case ST_STOP:
        sendStop();
        if (--stopCount <= 0) state = ST_IDLE;
        break;
    }

    lState = (uint8_t)state;
    lZTgt  = zTgt;

    // Single serialized UART1 DMA TX slot per 20 ms tick (!SRV prioritized, else 25 Hz !STA).
    if (!forwardPendingServerPose() && ((++staDiv & 1U) == 0U)) {
      forwardStateToGap8();
    }
  }
}

/* ================================================================== */

PARAM_GROUP_START(track)
PARAM_ADD(PARAM_UINT8, enable,      &enable)
PARAM_ADD(PARAM_FLOAT, hoverZ,      &hoverZ)
PARAM_ADD(PARAM_FLOAT, alpha,       &alpha)
PARAM_ADD(PARAM_FLOAT, desiredDist, &desiredDist)
PARAM_ADD(PARAM_FLOAT, distKp,      &distKp)
PARAM_ADD(PARAM_FLOAT, latKp,       &latKp)
PARAM_ADD(PARAM_FLOAT, velMax,      &velMax)
PARAM_ADD(PARAM_FLOAT, yawMax,      &yawMax)
PARAM_ADD(PARAM_FLOAT, accelMax,    &accelMax)
PARAM_ADD(PARAM_FLOAT, yawKp,       &yawKp)
PARAM_ADD(PARAM_FLOAT, bearFloor,   &bearFloor)
PARAM_GROUP_STOP(track)

LOG_GROUP_START(track)
LOG_ADD(LOG_UINT8,  state,   &lState)
LOG_ADD(LOG_UINT8,  fresh,   &lFresh)
LOG_ADD(LOG_UINT8,  satXY,   &lSatXY)
LOG_ADD(LOG_UINT8,  satYaw,  &lSatYaw)
LOG_ADD(LOG_UINT16, srvRx,   &lSrvRxCnt)
LOG_ADD(LOG_FLOAT,  x,       &lX)
LOG_ADD(LOG_FLOAT,  y,       &lY)
LOG_ADD(LOG_FLOAT,  vx,      &lVx)
LOG_ADD(LOG_FLOAT,  vy,      &lVy)
LOG_ADD(LOG_FLOAT,  yawCmd,  &lYawCmd)
LOG_ADD(LOG_FLOAT,  zTgt,    &lZTgt)
LOG_GROUP_STOP(track)
