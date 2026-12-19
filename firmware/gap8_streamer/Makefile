APP = pulp_frontnet

GAP_ROOT = $(CURDIR)/../../vendor/nanocockpit/src/gap
APP_DIR = $(GAP_ROOT)/examples/pulp-frontnet/app
NETWORK_NAME ?= frontnet-160x32-bgaug
CUSTOM_NETWORK_DIR := $(CURDIR)/networks/$(NETWORK_NAME)
NETWORK_DIR ?= $(if $(wildcard $(CUSTOM_NETWORK_DIR)/network.mk),$(CUSTOM_NETWORK_DIR),$(APP_DIR)/networks/$(NETWORK_NAME))

APP_CFLAGS  += -I$(CURDIR) -I$(GAP_ROOT)/lib -I$(APP_DIR)
ifdef HIMAX_AE
APP_CFLAGS  += -DHIMAX_AE=$(HIMAX_AE)
endif
APP_CFLAGS  += -Werror
APP_CFLAGS  += -Wno-error=multichar -Wno-error=int-conversion -Wno-error=implicit-function-declaration
APP_CFLAGS  += -Wno-error=incompatible-pointer-types -Wno-error=discarded-qualifiers -Wno-error=attributes
APP_CFLAGS  += -g -O2 -fno-indirect-inlining -flto
APP_LDFLAGS += -g -Wl,--print-memory-usage -flto

APP_SRCS += main.c
APP_SRCS += $(GAP_ROOT)/lib/camera.c $(GAP_ROOT)/lib/camera/himax.c $(GAP_ROOT)/lib/cluster.c $(GAP_ROOT)/lib/crc32.c $(GAP_ROOT)/lib/debug.c $(GAP_ROOT)/lib/rng.c $(GAP_ROOT)/lib/soc.c $(GAP_ROOT)/lib/streamer.c $(GAP_ROOT)/lib/time.c $(GAP_ROOT)/lib/trace.c $(GAP_ROOT)/lib/queue.c
APP_SRCS += $(GAP_ROOT)/lib/cpx/cpx.c $(GAP_ROOT)/lib/cpx/cpx_spi.c
APP_SRCS += $(GAP_ROOT)/lib/uart.c $(GAP_ROOT)/lib/uart_protocol.c

include $(NETWORK_DIR)/network.mk
include $(RULES_DIR)/pmsis_rules.mk
