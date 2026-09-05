APP              := conv1x1
$(APP)_BUILD_DIR := $(SN_ROOT)/sw/kernels/sla/$(APP)/build
SRC_DIR          := $(SN_ROOT)/sw/kernels/sla/$(APP)/src
SRCS             := $(SN_ROOT)/sw/kernels/sla/$(APP)/src/main.c
$(APP)_INCDIRS   := $(SN_ROOT)/sw/kernels/sla/$(APP)/data
# snn.h is reused, unmodified, for the `innerp` engine: its fadd_simd
# inner-product kernel swept over every column word of W (conv1x1.h). bn.h
# likewise for the fused-BN path. Both take their shape macros from this app's
# data.h -- the same INCDIRS reuse sla/snn_merge does.
$(APP)_INCDIRS   += $(SN_ROOT)/sw/kernels/sla/snn/src
$(APP)_INCDIRS   += $(SN_ROOT)/sw/kernels/sla/bn/src

# No variant knob here: `kernel` and `mode` in data/params.json select the
# kernel and datagen.py emits CONV_KERNEL for main.c to bind KTYPE from
# (CLAUDE.md). data.h depends on params.json, so a variant change always
# rebuilds -- unlike a *_DEFS flag, which make does not track.

# Data generation BEFORE compilation setup
include $(SN_ROOT)/sw/kernels/datagen.mk
include $(SN_ROOT)/sw/kernels/common.mk
