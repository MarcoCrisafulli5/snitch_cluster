APP              := csrmv
$(APP)_BUILD_DIR := $(SN_ROOT)/sw/kernels/sla/$(APP)/build
SRC_DIR          := $(SN_ROOT)/sw/kernels/sla/$(APP)/src
SRCS             := $(SN_ROOT)/sw/kernels/sla/$(APP)/src/main.c
$(APP)_INCDIRS   := $(SN_ROOT)/sw/kernels/sla/$(APP)/data

# Data generation BEFORE compilation setup
include $(SN_ROOT)/sw/kernels/datagen.mk
include $(SN_ROOT)/sw/kernels/common.mk
