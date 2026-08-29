APP              := snn_merge
$(APP)_BUILD_DIR := $(SN_ROOT)/sw/kernels/sla/$(APP)/build
SRC_DIR          := $(SN_ROOT)/sw/kernels/sla/$(APP)/src
SRCS             := $(SN_ROOT)/sw/kernels/sla/$(APP)/src/main.c
$(APP)_INCDIRS   := $(SN_ROOT)/sw/kernels/sla/$(APP)/data
# lif.h is reused from sla/lif rather than copied: it is the same kernel, and a
# copy would drift. It takes everything it needs (TIMESTEPS, WORDS, UNROLL,
# LIF_K1/K2/VTH, NEURONS, SIMD_COLS, LANE_T) from *this* app's data.h.
$(APP)_INCDIRS   += $(SN_ROOT)/sw/kernels/sla/lif/src
# snn.h likewise: the inner-product product form is sla/snn's own kernels swept
# over every column word of V, not a copy of them (snn_merge.h).
$(APP)_INCDIRS   += $(SN_ROOT)/sw/kernels/sla/snn/src
# bn.h likewise, and unmodified: the BatchNorm stage is sla/bn's kernel, and it
# reads SITES / CWORDS / CWORDS_PER_CORE / UNROLL / SIMD_COLS / LANE_T from
# *this* app's data.h. The conv is the one kernel not shared -- cout = 96 makes
# a W row 768 B, and conv1x1.h turns an index into a row address with a single
# slli, which needs a power-of-two row. snn_merge.h carries a byte-offset-index
# variant instead; snn_merge.h says why.
$(APP)_INCDIRS   += $(SN_ROOT)/sw/kernels/sla/bn/src

# No variant knob here: `plain_c` in data/params.json picks the streamed
# kernels or their plain-C references, and datagen.py emits SM_KERNEL for
# main.c to bind KTYPE_* from (CLAUDE.md). data.h depends on params.json, so a
# variant change always rebuilds -- unlike a *_DEFS flag, which make ignores.

# Data generation BEFORE compilation setup
include $(SN_ROOT)/sw/kernels/datagen.mk
include $(SN_ROOT)/sw/kernels/common.mk
