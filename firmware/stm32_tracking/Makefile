# Optimized STM32 tracking app (tracking_min3d + 50 Hz stateFwdInit).

APP = 1

CFLAGS += -DDECK_FORCE=bcAI -Werror=maybe-uninitialized -Wno-error=unused-variable

VPATH += src/ ../../vendor/nanocockpit/src/stm32/app/src/
INCLUDES += -I../stm32_datacap/include/ -I../../vendor/nanocockpit/src/stm32/app/include/

PROJ_OBJ += tracking_min3d.o frontnet_aideck_protocol.o frontnet_state_fwd.o frontnet_rng.o

CRAZYFLIE_BASE = ../../vendor/nanocockpit/src/stm32/crazyflie-firmware
include $(CRAZYFLIE_BASE)/Makefile
