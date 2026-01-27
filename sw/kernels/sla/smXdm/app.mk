APP              := smXdm
$(APP)_BUILD_DIR := $(SN_ROOT)/sw/kernels/sla/$(APP)/build
SRCS             := $(SN_ROOT)/sw/kernels/sla/$(APP)/src/main.c
$(APP)_INCDIRS   := $(SN_ROOT)/sw/kernels/sla/$(APP)/data

include $(SN_ROOT)/sw/kernels/common.mk
include $(SN_ROOT)/sw/kernels/datagen.mk
