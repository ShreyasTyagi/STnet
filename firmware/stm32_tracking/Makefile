# Bare-minimum STM32 tracking app (tracking_min3d + inline AppChannel !SRV / 25 Hz !STA bridge).
# Zero extra FreeRTOS tasks, zero stateQueue, zero TRNG polling.

APP = 1

CFLAGS += -DDECK_FORCE=bcAI -Werror=maybe-uninitialized -Wno-error=unused-variable

VPATH += src/
PROJ_OBJ += tracking_min3d.o

CRAZYFLIE_BASE = ../../vendor/nanocockpit/src/stm32/crazyflie-firmware
include $(CRAZYFLIE_BASE)/Makefile
