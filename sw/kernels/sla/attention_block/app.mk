APP              := attention_block
$(APP)_BUILD_DIR := $(SN_ROOT)/sw/kernels/sla/$(APP)/build
SRC_DIR          := $(SN_ROOT)/sw/kernels/sla/$(APP)/src
SRCS             := $(SN_ROOT)/sw/kernels/sla/$(APP)/src/main.c
$(APP)_INCDIRS   := $(SN_ROOT)/sw/kernels/sla/$(APP)/data
# lif.h and bn.h from their own apps, with this app's data.h geometry.
$(APP)_INCDIRS   += $(SN_ROOT)/sw/kernels/sla/lif/src
$(APP)_INCDIRS   += $(SN_ROOT)/sw/kernels/sla/bn/src

# Data generation BEFORE compilation setup
include $(SN_ROOT)/sw/kernels/datagen.mk
include $(SN_ROOT)/sw/kernels/common.mk
