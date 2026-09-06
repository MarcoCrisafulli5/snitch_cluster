APP              := snn_merge
$(APP)_BUILD_DIR := $(SN_ROOT)/sw/kernels/sla/$(APP)/build
SRC_DIR          := $(SN_ROOT)/sw/kernels/sla/$(APP)/src
SRCS             := $(SN_ROOT)/sw/kernels/sla/$(APP)/src/main.c
$(APP)_INCDIRS   := $(SN_ROOT)/sw/kernels/sla/$(APP)/data
# lif.h, snn.h and bn.h are included from their own apps rather than copied: a
# copy would drift. Each takes its geometry (TIMESTEPS, WORDS, UNROLL,
# LIF_K1/K2/VTH, SITES, CWORDS*, SIMD_COLS, LANE_T) from *this* app's data.h.
$(APP)_INCDIRS   += $(SN_ROOT)/sw/kernels/sla/lif/src
# snn.h: the inner-product form sweeps sla/snn's kernels over every column word
# of V, unmodified (snn_merge.h).
$(APP)_INCDIRS   += $(SN_ROOT)/sw/kernels/sla/snn/src
# bn.h: the BatchNorm stage is sla/bn's kernel, unmodified. The conv is the one
# kernel not shared -- conv1x1.h needs a power-of-two W row and cout = 96 gives
# 768 B, so snn_merge.h carries a byte-offset-index variant.
$(APP)_INCDIRS   += $(SN_ROOT)/sw/kernels/sla/bn/src

# No variant knob here: `plain_c` in data/params.json picks the streamed
# kernels or their plain-C references, datagen.py emits SM_KERNEL, and main.c
# binds KTYPE_* from it (CLAUDE.md). data.h depends on params.json, so a variant
# change always rebuilds -- unlike a *_DEFS flag, which make ignores.

# Data generation BEFORE compilation setup
include $(SN_ROOT)/sw/kernels/datagen.mk
include $(SN_ROOT)/sw/kernels/common.mk
