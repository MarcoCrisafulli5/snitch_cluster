APP              := csrmv
$(APP)_BUILD_DIR := $(SN_ROOT)/sw/kernels/sla/$(APP)/build
SRCS             := $(SN_ROOT)/sw/kernels/sla/$(APP)/src/cluster_csrmv.c
$(APP)_INCDIRS   := $(SN_ROOT)/sw/kernels/sla/$(APP)/data

include $(SN_ROOT)/sw/kernels/common.mk
include $(SN_ROOT)/sw/kernels/datagen.mk
