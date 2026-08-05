APP              := lif
$(APP)_BUILD_DIR := $(SN_ROOT)/sw/kernels/sla/$(APP)/build
SRC_DIR          := $(SN_ROOT)/sw/kernels/sla/$(APP)/src
SRCS             := $(SN_ROOT)/sw/kernels/sla/$(APP)/src/main.c
$(APP)_INCDIRS   := $(SN_ROOT)/sw/kernels/sla/$(APP)/data

# Kernel variant selection, e.g. `make lif LIF_DEFS=-DLIF_PLAIN_C=1` to build
# the plain-C reference in main.c instead of the assembly kernel. Mirrors the
# hook in lif_csr/app.mk.
LIF_DEFS         ?=
$(APP)_RISCV_CFLAGS += $(LIF_DEFS)

# Data generation BEFORE compilation setup
include $(SN_ROOT)/sw/kernels/datagen.mk
include $(SN_ROOT)/sw/kernels/common.mk
