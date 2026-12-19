# Data-collection-only (no-flight + 1:1 Frontnet KF) STM32 companion firmware.

APP = 1

CFLAGS += -DDECK_FORCE=bcAI -Werror=maybe-uninitialized -Wno-error=unused-variable

VPATH += src/ ../../vendor/nanocockpit/src/stm32/app/src/
INCLUDES += -Iinclude/ -I../../vendor/nanocockpit/src/stm32/app/include/

PROJ_OBJ += datacap_main.o frontnet_kf.o frontnet_aideck_protocol.o frontnet_state_fwd.o frontnet_rng.o

CRAZYFLIE_BASE = ../../vendor/nanocockpit/src/stm32/crazyflie-firmware
include $(CRAZYFLIE_BASE)/Makefile
