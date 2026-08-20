APP              := reshape
$(APP)_BUILD_DIR := $(SN_ROOT)/sw/kernels/sla/$(APP)/build
SRC_DIR          := $(SN_ROOT)/sw/kernels/sla/$(APP)/src
SRCS             := $(SN_ROOT)/sw/kernels/sla/$(APP)/src/main.c
$(APP)_INCDIRS   := $(SN_ROOT)/sw/kernels/sla/$(APP)/data

# Kernel variant selection, e.g. `make reshape RESHAPE_DEFS=-DRESHAPE_PLAIN_C=1`.
# Remember `rm build/reshape.elf build/reshape.d` when switching: make does not
# track the *_DEFS variables (notes/build-run-measure.md).
RESHAPE_DEFS     ?=
$(APP)_RISCV_CFLAGS += $(RESHAPE_DEFS)

# Data generation BEFORE compilation setup
include $(SN_ROOT)/sw/kernels/datagen.mk
include $(SN_ROOT)/sw/kernels/common.mk
