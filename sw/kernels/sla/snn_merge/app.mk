APP              := snn_merge
$(APP)_BUILD_DIR := $(SN_ROOT)/sw/kernels/sla/$(APP)/build
SRC_DIR          := $(SN_ROOT)/sw/kernels/sla/$(APP)/src
SRCS             := $(SN_ROOT)/sw/kernels/sla/$(APP)/src/main.c
$(APP)_INCDIRS   := $(SN_ROOT)/sw/kernels/sla/$(APP)/data

# The streamed kernels and their plain-C references run in the same binary, into
# separate buffers, so one run measures both and no reference can become the
# answer key (notes/build-run-measure.md). At the real head_dim = 96 the second
# copy of the [hd, hd] result does not fit in TCDM, so:
#
#   make snn_merge SNN_MERGE_DEFS=-DSM_PLAIN_C=0
#
# drops the references and their buffers. Verification still runs off data.h's
# goldens; what is lost is the plain-C cycle baseline. Remember
# `rm build/snn_merge.elf build/snn_merge.d` when switching -- make does not
# track the *_DEFS variables.
SNN_MERGE_DEFS   ?=
$(APP)_RISCV_CFLAGS += $(SNN_MERGE_DEFS)

# Data generation BEFORE compilation setup
include $(SN_ROOT)/sw/kernels/datagen.mk
include $(SN_ROOT)/sw/kernels/common.mk
