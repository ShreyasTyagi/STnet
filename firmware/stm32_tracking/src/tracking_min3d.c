/*
 * tracking_min3d.c — Modern crazyflie-firmware (9ea01cd) single-task tracker
 * and GAP8 UART1 / Crazyradio AppChannel bridge.
 *
 * Built directly on ShreyasTyagi/Person-Tracking-On-Crazyflie's verified
 * app_trackmin controller (50 Hz loop, EMA alpha, hard velocity/yaw clamps,
 * fixed hoverZ; inf_z logged only), plus:
 *   - Non-blocking sliding-window UART1 RX parser for GAP8 24 B !INF packets
 *     ("\x90\x19\x08\x32" + stm32_timestamp, x, y, z, phi).
 *   - Single serialized UART1 DMA TX slot per 20 ms tick from DMA-safe SRAM:
 *       * Priority: forward latest 12 B Crazyradio AppChannel pose as 20 B !SRV + CRC32.
 *       * Otherwise every 2nd tick (25 Hz): send 40 B !STA from stateEstimateZ.* + CRC32.
 *
 * Zero extra FreeRTOS tasks, zero consolePutchar flood, zero NINA config changes.
 */

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#include "FreeRTOS.h"
#include "task.h"

#include "app.h"
#include "app_channel.h"
#include "commander.h"
#include "crc32.h"
#include "debug.h"
#include "log.h"
#include "param.h"
#include "uart1.h"

#define DEBUG_MODULE       "TRK"

#define LOOP_MS            20U
#define DT                 (0.02f)
#define LOOP_TICKS         M2T(LOOP_MS)
#define STALE_TICKS        M2T(250U)
#define TAKEOFF_DZ         (0.40f * DT)
#define LAND_DZ            (0.40f * DT)
#define LAND_CUT_Z         (0.12f)
#define STOP_CYCLES        25

#define TRACK_PRIORITY     COMMANDER_PRIORITY_EXTRX
#define UART_GAP8_BAUDRATE 115200U
#define INF_MAGIC_HEADER   "\x90\x19\x08\x32"

/* ================================================================== */
/* Wire Structs (matching GAP8 uart_protocol.h byte-for-byte)         */
/* ================================================================== */

typedef struct {
  uint8_t  header[4];
  uint32_t stm32_timestamp;
  float    x;
  float    y;
  float    z;
  float    phi;
} __attribute__((packed)) inf_uart_pkt_t;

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

typedef struct {
  uint8_t  header[4];
  uint32_t timestamp;
  int16_t  x;
  int16_t  y;
  int16_t  z;
  int16_t  vx;
  int16_t  vy;
  int16_t  vz;
  int16_t  ax;
  int16_t  ay;
  int16_t  az;
  int32_t  quat;
  int16_t  rateRoll;
  int16_t  ratePitch;
  int16_t  rateYaw;
  uint32_t checksum;
} __attribute__((packed)) sta_uart_msg_t;

_Static_assert(sizeof(inf_uart_pkt_t) == 24, "inf_uart_pkt_t must be 24 bytes");
_Static_assert(sizeof(srv_app_pkt_t) == 12, "srv_app_pkt_t must be 12 bytes");
_Static_assert(sizeof(srv_uart_msg_t) == 20, "srv_uart_msg_t must be 20 bytes");
_Static_assert(sizeof(sta_uart_msg_t) == 40, "sta_uart_msg_t must be 40 bytes");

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
static float   accelMax    = 0.80f; /* m/s^2; set 0 to disable slew limiting */

static float   yawKp       = 30.0f;
static float   bearFloor   = 0.80f;

/* ================================================================== */
/* Logs (compatible with run_offload_dashboard.py & app_trackmin)     */
/* ================================================================== */

static uint8_t  lState    = 0;
static uint8_t  lFresh    = 0;
static uint8_t  lSatXY    = 0;
static uint8_t  lSatYaw   = 0;
static uint16_t lSrvRxCnt = 0;
static uint16_t lInfRxCnt = 0;

static float    lInfX     = 0.0f;
static float    lInfY     = 0.0f;
static float    lInfZ     = 0.0f;
static float    lInfPhi   = 0.0f;

static float    lX        = 0.0f;
static float    lY        = 0.0f;
static float    lBear     = 0.0f;
static float    lVx       = 0.0f;
static float    lVy       = 0.0f;
static float    lYawCmd   = 0.0f;
static float    lZTgt     = 0.0f;

/* ================================================================== */
/* DMA-safe Static Buffers (regular SRAM, never CCM stack)            */
/* ================================================================== */

static setpoint_t g_sp;
static srv_uart_msg_t g_srv_msg __attribute__((aligned(4)));
static sta_uart_msg_t g_sta_msg __attribute__((aligned(4)));

typedef struct {
  logVarId_t x, y, z;
  logVarId_t vx, vy, vz;
  logVarId_t ax, ay, az;
  logVarId_t quat;
  logVarId_t rateRoll, ratePitch, rateYaw;
} sta_log_ids_t;

static inline bool isValidCoord(float v)
{
  return (v == v) && (v < 1e4f) && (v > -1e4f);
}

static inline float clampSat(float v, float lim, uint8_t *sat)
{
  if (v >  lim) { *sat = 1U; return  lim; }
  if (v < -lim) { *sat = 1U; return -lim; }
  return v;
}

static inline float slewLimit(float prev, float target, float maxStep)
{
  if (maxStep <= 0.0f) {
    return target;
  }
  const float d = target - prev;
  if (d >  maxStep) return prev + maxStep;
  if (d < -maxStep) return prev - maxStep;
  return target;
}

static inline void initTemplates(void)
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

  g_sta_msg.header[0] = '!';
  g_sta_msg.header[1] = 'S';
  g_sta_msg.header[2] = 'T';
  g_sta_msg.header[3] = 'A';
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
  while (appchannelReceiveDataPacket(&rx, sizeof(rx), 0) == sizeof(rx)) {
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
  uart1SendDmaIfAvailable(sizeof(g_srv_msg), (uint8_t *)&g_srv_msg);
  lSrvRxCnt++;
  return true;
}

static inline int16_t readLogInt16(logVarId_t id)
{
  return logVarIdIsValid(id) ? (int16_t)logGetInt(id) : 0;
}

static inline void forwardStateToGap8(const sta_log_ids_t *ids, uint32_t now)
{
  g_sta_msg.timestamp = now;
  g_sta_msg.x         = readLogInt16(ids->x);
  g_sta_msg.y         = readLogInt16(ids->y);
  g_sta_msg.z         = readLogInt16(ids->z);
  g_sta_msg.vx        = readLogInt16(ids->vx);
  g_sta_msg.vy        = readLogInt16(ids->vy);
  g_sta_msg.vz        = readLogInt16(ids->vz);
  g_sta_msg.ax        = readLogInt16(ids->ax);
  g_sta_msg.ay        = readLogInt16(ids->ay);
  g_sta_msg.az        = readLogInt16(ids->az);
  g_sta_msg.quat      = logVarIdIsValid(ids->quat) ? (int32_t)logGetUint(ids->quat) : 0;
  g_sta_msg.rateRoll  = readLogInt16(ids->rateRoll);
  g_sta_msg.ratePitch = readLogInt16(ids->ratePitch);
  g_sta_msg.rateYaw   = readLogInt16(ids->rateYaw);
  g_sta_msg.checksum  = crc32CalculateBuffer(&g_sta_msg, sizeof(g_sta_msg) - sizeof(g_sta_msg.checksum));
  uart1SendDmaIfAvailable(sizeof(g_sta_msg), (uint8_t *)&g_sta_msg);
}

/* ================================================================== */

enum { ST_IDLE = 0, ST_TAKEOFF, ST_TRACK, ST_LAND, ST_STOP };

void appMain(void)
{
  DEBUG_PRINT("tracking: 9ea01cd single-task GAP8 UART1 + AppChannel bridge\n");

  initTemplates();

  if (!uart1Test()) {
    uart1Init(UART_GAP8_BAUDRATE);
  }

  /* Drain any boot noise from UART1 RX queue */
  uint8_t dummy;
  while (uart1GetDataWithTimeout(&dummy, 0)) {}

  const logVarId_t idZ = logGetVarId("stateEstimate", "z");
  const sta_log_ids_t staIds = {
    .x         = logGetVarId("stateEstimateZ", "x"),
    .y         = logGetVarId("stateEstimateZ", "y"),
    .z         = logGetVarId("stateEstimateZ", "z"),
    .vx        = logGetVarId("stateEstimateZ", "vx"),
    .vy        = logGetVarId("stateEstimateZ", "vy"),
    .vz        = logGetVarId("stateEstimateZ", "vz"),
    .ax        = logGetVarId("stateEstimateZ", "ax"),
    .ay        = logGetVarId("stateEstimateZ", "ay"),
    .az        = logGetVarId("stateEstimateZ", "az"),
    .quat      = logGetVarId("stateEstimateZ", "quat"),
    .rateRoll  = logGetVarId("stateEstimateZ", "rateRoll"),
    .ratePitch = logGetVarId("stateEstimateZ", "ratePitch"),
    .rateYaw   = logGetVarId("stateEstimateZ", "rateYaw"),
  };

  uint8_t  rxBuf[sizeof(inf_uart_pkt_t)];
  uint8_t  rxIdx   = 0U;
  float    sx      = 0.0f, sy = 0.0f, sz = 0.0f, sphi = 0.0f;
  bool     hasInf  = false;
  uint32_t infTick = 0U;

  float    xF = 0.0f, yF = 0.0f;
  float    prevVx = 0.0f, prevVy = 0.0f;
  bool     filtInit = false;
  float    zTgt = 0.0f;
  int      state = ST_IDLE;
  int      stopCount = 0;
  uint8_t  staDiv = 0U;

  TickType_t wake = xTaskGetTickCount();

  while (1) {
    vTaskDelayUntil(&wake, LOOP_TICKS);
    const uint32_t now = (uint32_t)xTaskGetTickCount();

    /* 1. Non-blocking sliding-window UART1 RX for GAP8 24 B !INF packets */
    uint8_t byte;
    while (uart1GetDataWithTimeout(&byte, 0)) {
      if (rxIdx < 4U) {
        if (byte == (uint8_t)INF_MAGIC_HEADER[rxIdx]) {
          rxBuf[rxIdx++] = byte;
        } else {
          rxIdx = (byte == (uint8_t)INF_MAGIC_HEADER[0]) ? 1U : 0U;
          if (rxIdx == 1U) {
            rxBuf[0] = byte;
          }
        }
      } else {
        rxBuf[rxIdx++] = byte;
        if (rxIdx == sizeof(inf_uart_pkt_t)) {
          inf_uart_pkt_t pkt;
          memcpy(&pkt, rxBuf, sizeof(pkt));
          rxIdx = 0U;
          if (isValidCoord(pkt.x) && isValidCoord(pkt.y)) {
            sx      = pkt.x;
            sy      = pkt.y;
            sz      = pkt.z;
            sphi    = pkt.phi;
            infTick = now;
            hasInf  = true;
            lInfRxCnt++;
          }
        }
      }
    }

    lInfX = sx; lInfY = sy; lInfZ = sz; lInfPhi = sphi;

    const bool fresh = hasInf && ((uint32_t)(now - infTick) < STALE_TICKS);
    lFresh = fresh ? 1U : 0U;

    /* 2. Single EMA */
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

    /* 3. Control: P + hard clamp (+ optional accelMax slew limit) */
    float vx = 0.0f, vy = 0.0f, yawCmd = 0.0f;
    uint8_t satXY = 0U, satYaw = 0U;
    const float dvMax = (accelMax > 0.0f) ? (accelMax * DT) : 0.0f;

    if (fresh && filtInit) {
      const float rawVx = clampSat(distKp * (xF - desiredDist), velMax, &satXY);
      const float rawVy = clampSat(latKp  * yF,                 velMax, &satXY);
      vx = slewLimit(prevVx, rawVx, dvMax);
      vy = slewLimit(prevVy, rawVy, dvMax);

      const float bear = atan2f(yF, fmaxf(xF, bearFloor));
      lBear  = bear;
      yawCmd = clampSat(yawKp * bear, yawMax, &satYaw);
    } else {
      vx = slewLimit(prevVx, 0.0f, dvMax);
      vy = slewLimit(prevVy, 0.0f, dvMax);
    }
    prevVx = vx;
    prevVy = vy;

    lVx = vx; lVy = vy; lYawCmd = yawCmd;
    lSatXY = satXY; lSatYaw = satYaw;

    /* 4. 5-state flight FSM (z pinned to hoverZ; inf_z ignored) */
    switch (state) {
      case ST_IDLE:
        if (enable) {
          zTgt = logVarIdIsValid(idZ) ? logGetFloat(idZ) : 0.0f;
          state = ST_TAKEOFF;
        }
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

    /* 5. Single serialized UART1 DMA TX slot per 20 ms tick (!SRV prioritized, else 25 Hz !STA) */
    if (!forwardPendingServerPose() && ((++staDiv & 1U) == 0U)) {
      forwardStateToGap8(&staIds, now);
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
LOG_ADD(LOG_UINT16, infRx,   &lInfRxCnt)
LOG_ADD(LOG_FLOAT,  inf_x,   &lInfX)
LOG_ADD(LOG_FLOAT,  inf_y,   &lInfY)
LOG_ADD(LOG_FLOAT,  inf_z,   &lInfZ)
LOG_ADD(LOG_FLOAT,  phi,     &lInfPhi)
LOG_ADD(LOG_FLOAT,  x,       &lX)
LOG_ADD(LOG_FLOAT,  y,       &lY)
LOG_ADD(LOG_FLOAT,  bear,    &lBear)
LOG_ADD(LOG_FLOAT,  vx,      &lVx)
LOG_ADD(LOG_FLOAT,  vy,      &lVy)
LOG_ADD(LOG_FLOAT,  yawCmd,  &lYawCmd)
LOG_ADD(LOG_FLOAT,  zTgt,    &lZTgt)
LOG_GROUP_STOP(track)
