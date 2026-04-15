# Copyright 2023 ETH Zurich and University of Bologna.
# Licensed under the Apache License, Version 2.0, see LICENSE for details.
# SPDX-License-Identifier: Apache-2.0
#
# Author: Luca Colagrande <colluca@iis.ee.ethz.ch>
"""Convenience functions and classes for data generation scripts."""


import argparse
import json5
import pathlib
import struct
from datetime import datetime
import torch
import numpy as np
import pyflexfloat as ff
import humanize

# Maximum available size in TCDM (in bytes)
TCDM_HEAP_SIZE = 112 * 1024


def emit_license():
    """Emit license header.

    Returns:
        A header string.
    """

    s = (f"// Copyright {datetime.now().year} ETH Zurich and University of Bologna.\n"
         f"// Licensed under the Apache License, Version 2.0, see LICENSE for details.\n"
         f"// SPDX-License-Identifier: Apache-2.0\n")
    return s


# Enum value can be a string or an integer, this function uniformizes the result to integers only
def _integer_precision_t(prec):
    if isinstance(prec, str):
        return {'FP64': 8, 'FP32': 4, 'FP16': 2, 'FP8': 1}[prec]
    else:
        return prec


def size_from_precision_t(prec):
    """Return the size in bytes of a `precision_t` type.

    Args:
        prec: A value of type `precision_t`. Accepts both enum strings
            (e.g. "FP64") and integer enumeration values (e.g. 8).
    """
    return _integer_precision_t(prec)


def ff_desc_from_precision_t(prec):
    """Convert `precision_t` type to a FlexFloat descriptor.

    Args:
        prec: A value of type `precision_t`. Accepts both enum strings
            (e.g. "FP64") and integer enumeration values (e.g. 8).
    """
    precision_t_to_ff_desc_map = {
        8: 'fp64',
        4: 'fp32',
        2: 'fp16',
        1: 'e5m2'
    }
    return precision_t_to_ff_desc_map[_integer_precision_t(prec)]


def torch_type_from_precision_t(prec):
    """Convert `precision_t` type to PyTorch type.

    Args:
        prec: A value of type `precision_t`. Accepts both enum strings
            (e.g. "FP64") and integer enumeration values (e.g. 8).
    """
    precision_t_to_torch_type_map = {
        8: torch.float64,
        4: torch.float32,
        2: torch.float16,
        1: torch.float8_e4m3fn
    }
    return precision_t_to_torch_type_map[_integer_precision_t(prec)]


def numpy_type_from_precision_t(prec):
    """Convert `precision_t` type to PyTorch type.

    Args:
        prec: A value of type `precision_t`. Accepts both enum strings
            (e.g. "FP64") and integer enumeration values (e.g. 8).
    """
    # Types which have a direct correspondence in Numpy
    precision_t_to_numpy_type_map = {
        8: np.float64,
        4: np.float32,
        2: np.float16
    }
    prec = _integer_precision_t(prec)
    assert prec != 1, "No direct correspondence between FP8 and Numpy"
    return precision_t_to_numpy_type_map[prec]


# Returns the C type representing a floating-point value of the specified precision
def ctype_from_precision_t(prec):
    """Convert `precision_t` type to a C type string.

    Args:
        prec: A value of type `precision_t`. Accepts both enum strings
            (e.g. "FP64") and integer enumeration values (e.g. 8).
    """
    precision_t_to_ctype_map = {
        8: 'double',
        4: 'float',
        2: '__fp16',
        1: '__fp8'
    }
    return precision_t_to_ctype_map[_integer_precision_t(prec)]


def generate_random_array(size, prec='FP64', seed=None):
    """Consistent random array generation for Snitch experiments.

    Samples values between -1 and 1 from a uniform distribution and
    of the exact specified type, e.g. actual 64-bit doubles.

    This function ensures that e.g. power measurements are not skewed
    by using integer values in the FPU.

    Args:
        size: Tuple of array dimensions.
        prec: A value of type `precision_t`. Accepts both enum strings
            (e.g. "FP64") and integer enumeration values (e.g. 8).
    """
    # Generate in 64b precision and then cast down
    rand = np.random.default_rng(seed=seed).random(size=size, dtype=np.float64) * 2 - 1
    # Generate FlexFloat array for 8b floats, casted from 16b Numpy array
    if _integer_precision_t(prec) == 1:
        return ff.array(rand.astype(np.float16), ff_desc_from_precision_t(prec))
    else:
        return rand.astype(numpy_type_from_precision_t(prec))


def flatten(array):
    """Flatten various array types with a homogeneous API.

    Args:
        array: Can be a Numpy array, a PyTorch tensor or a nested list.
    """
    if isinstance(array, np.ndarray):
        return array.flatten()
    elif isinstance(array, torch.Tensor):
        return array.numpy().flatten()
    elif isinstance(array, list):
        return np.array(array).flatten()
    # if scalar return it as a list
    elif isinstance(array, np.generic):
        return np.array([array]).flatten()
    else:
        raise TypeError(f"Unsupported type: {type(array)}")


def _variable_attributes(alignment=None, section=None):
    attributes = ''
    if alignment:
        attributes = f'__attribute__ ((aligned ({alignment})))'
    if section:
        attributes += f' __attribute__ ((section ("{section}")))'
    return attributes


def _alias_dtype(dtype):
    # Split declaration specifier into individual tokens
    tokens = dtype.strip().split()

    # Alias only the type specifier, ignoring any storage specifiers like `extern`
    if tokens[-1] == '__fp8':
        tokens[-1] = 'char'

    return ' '.join(tokens)


def format_array_declaration(dtype, uid, shape, alignment=None, section=None):
    attributes = _variable_attributes(alignment, section)
    s = f'{_alias_dtype(dtype)} {uid}'
    for dim in shape:
        s += f'[{dim}]'
    if attributes:
        s += f' {attributes};'
    else:
        s += ';'
    return s


# In the case of dtype __fp8, array field expects a dictionary of
# sign, exponent and mantissa arrays
def format_array_definition(dtype, uid, array, alignment=None, section=None):
    # Definition starts with the declaration stripped off of the terminating semicolon
    s = format_array_declaration(dtype, uid, array.shape, alignment, section)[:-1]
    s += ' = '
    s += format_array_initializer(dtype, array)
    s += ';'
    return s


def format_scalar_initializer(scalar):
    if isinstance(scalar, bool):
        return str(int(scalar))
    else:
        return str(scalar)


def format_scalar_definition(dtype, uid, scalar):
    s = format_scalar_declaration(dtype, uid)[:-1]
    s += f' = {format_scalar_initializer(scalar)};'
    return s


def format_scalar_declaration(dtype, uid, alignment=None, section=None):
    attributes = _variable_attributes(alignment, section)
    s = f'{_alias_dtype(dtype)} {uid}'
    if attributes:
        s += f' {attributes};'
    else:
        s += ';'
    return s


def format_array_initializer(dtype, array):
    s = '{\n'
    array = flatten(array)
    for el in array:
        if dtype == '__fp8':
            el_str = f'{hex(el.bits())}'
        else:
            el_str = f'{el}'
        s += f'\t{el_str},\n'
    s += '}'
    return s


def format_struct_definition(dtype, uid, map):
    def format_value(value):
        if isinstance(value, list):
            return format_array_initializer('str', value)
        else:
            return format_scalar_initializer(value)

    filtered_map = {key: value for key, value in map.items() if value is not None and value != ''}

    formatted_items = [
        f'\t.{key} = {format_value(value)}'
        for key, value in filtered_map.items()
    ]
    s = f'{_alias_dtype(dtype)} {uid} = {{\n'
    s += ',\n'.join(formatted_items)
    s += '\n};'
    return s


def format_ifdef_wrapper(macro, body):
    s = f'#ifdef {macro}\n'
    s += f'{body}\n'
    s += f'#endif // {macro}\n'
    return s


def from_buffer(byte_array, ctype='uint32_t'):
    """Get structured data from raw bytes.

    If `ctype` is a C type string, it returns a homogeneous list of the
    specified type from the raw data, using numpy's `from_buffer` method.
    Note that if `ctype` is equal to `__fp8`, given that there is no
    native fp8 format in Numpy, an array of FlexFloat objects is returned.

    Alternatively, a dictionary can be passed to `ctype` to extract a
    struct from the raw data. In this case, it returns a dictionary with
    the same keys as in `ctype`. The values in the `ctype` dictionary
    should be format strings compatible with Python's `struct` library.
    The order of the keys in the `ctype` dictionary should reflect the
    order in which the variables appear in the raw data.
    """
    # Types which have a direct correspondence in Numpy
    NP_DTYPE_FROM_CTYPE = {
        'uint32_t': np.uint32,
        'double': np.float64,
        'float': np.float32,
        '__fp16': np.float16
    }

    if isinstance(ctype, dict):
        # byte_array assumed little-endian
        struct_fields = ctype.keys()
        fmt_specifiers = ctype.values()
        fmt_string = ''.join(fmt_specifiers)
        field_values = struct.unpack(f'<{fmt_string}', byte_array)
        return dict(zip(struct_fields, field_values))
    elif ctype in NP_DTYPE_FROM_CTYPE.keys():
        dtype = NP_DTYPE_FROM_CTYPE[ctype]
        return np.frombuffer(byte_array, dtype=dtype)
    elif ctype == '__fp8':
        return ff.frombuffer(byte_array, 'e5m2')


class DataGen:
    """Base data generator class.

    Base data generator class which can be inherited to easily develop a
    custom data generator script for any kernel.
    """

    def parser(self):
        """Default argument parser for data generation scripts.

        It is an instance of the `ArgumentParser` class from the `argparse`
        module. Subclasses can extend this and add custom arguments via
        the parser's `add_argument()` method.
        """
        parser = argparse.ArgumentParser(description='Generate data for kernels')
        parser.add_argument(
            "-c", "--cfg",
            type=pathlib.Path,
            required=True,
            help='Select param config file kernel'
        )
        parser.add_argument(
            '--section',
            type=str,
            help='Section to store matrices in')
        parser.add_argument(
            'output',
            type=pathlib.Path,
            help='Path of the output header file')
        return parser

    def parser(self):
        parser = argparse.ArgumentParser(description='Generate data for SNN kernels on Snitch')
        # Existing arguments (--cfg, --section, output)
        parser.add_argument(
            "-c", "--cfg",
            type=pathlib.Path,
            required=True,
            help='Select param config file kernel'
        )
        parser.add_argument(
            '--section',
            type=str,
            help='Section to store matrices in')
        parser.add_argument(
            'output',
            type=pathlib.Path,
            help='Path of the output header file')
        
        # Optional CLI overrides (read from config if not provided)
        parser.add_argument('--rows', type=int, default=None, help='Number of rows for sparse activations (SNN input spikes)')
        parser.add_argument('--cols', type=int, default=None, help='Number of columns for sparse (shared with dense rows)')
        parser.add_argument('--out_cols', type=int, default=None, help='Number of output columns for dense weights QKV (e.g., head dimension)')
        parser.add_argument('--density', type=float, default=0.02, help='Density of spikes (1 - sparsity)')
        parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducibility')
        parser.add_argument('--precision_dense', type=str, default='FP64', choices=['FP64', 'FP32', 'FP16'], help='Precision for dense weights')
        parser.add_argument('--debug', action='store_true', help='Enable debug mode with 16x16 matrices and incremental values')
        return parser

    def parse_args(self):
        """Parse default data generation script arguments.

        Returns the arguments passed to the data generation script, parsed
        using the `parser()` method.
        """
        return self.parser().parse_args()

    def emit_header(self, **param):
        header = emit_license() + "\n\n"

        # Use debug generators if debug mode is enabled
        if param.get('debug', False):
            # 1. Generate debug sparse binary CSR matrix (SNN activations) with a predictable pattern
            a_vals, a_idcs, a_ptrs = self.generate_sparse_binary_csr_debug(
                rows=param['rows'],
                cols=param['cols']
            )
            
            # 2. Generate debug dense weight matrix (QKV weights) - DEBUG MODE (incremental values)
            b_vals_flat, b_dense_shaped = self.generate_dense_weights_debug(
                in_cols=param['cols'],
                out_cols=param['out_cols']
            )
        else:
            # 1. Generate sparse binary CSR matrix (SNN activations)
            a_vals, a_idcs, a_ptrs = self.generate_sparse_binary_csr(
                rows=param['rows'],
                cols=param['cols'],
                density=param['density'],
                seed=param['seed']
            )

            # 2. Generate dense weight matrix (QKV weights)
            b_vals_flat, b_dense_shaped = self.generate_dense_weights(
                in_cols=param['cols'],           # colonne pesi = colonne sparse
                out_cols=param['out_cols'],      # dimensione head o neuroni output
                precision=param['precision_dense'],
                seed=param['seed']
            )

        # 3. Calculate the golden model (expected result: activations @ weights)
        golden_flat = self.compute_golden_model(a_vals, a_idcs, a_ptrs, b_dense_shaped)

        # 4. Prepare empty result array (to be filled by the kernel)
        res_elements = param['rows'] * param['out_cols']
        res_empty = np.zeros(res_elements, dtype=np.float64)

        # 5. get section for TCDM (es. ".l1" o None)
        section = param.get('section')

        header += f"#define A_ROWS {param['rows']}\n"
        header += f"#define B_LEN {res_elements}\n" 
        header += f"#define GOLD_LEN {res_elements}\n\n"

        # 6. Emit array definitions for sparse matrix (a_vals, a_idcs, a_ptrs), dense weights (b_vals) and golden model (golden_res), res array (res)
        header += format_array_definition('double', 'a_vals', a_vals, section=section) + "\n\n"
        header += format_array_definition('uint16_t', 'a_idcs', a_idcs, section=section) + "\n\n"
        header += format_array_definition('uint32_t', 'a_ptrs', a_ptrs, section=section) + "\n\n"
        header += format_array_definition('double', 'b_vals', b_vals_flat, section=section) + "\n\n"
        header += format_array_definition('double', 'golden_res', golden_flat, section=section) + "\n\n"
        header += format_array_definition('double', 'res', res_empty, section=section) + "\n\n"

        # 7. (Opzionale) Emit macros for dimension used in kernel (es. ROWS, COLS, OUT_COLS)
        header += f"#define ROWS {param['rows']}\n"
        header += f"#define COLS {param['cols']}\n"
        header += f"#define OUT_COLS {param['out_cols']}\n\n"

        return header

    def generate_sparse_binary_csr(self, rows, cols, density, seed):
        import numpy as np  
        from datetime import datetime 

        rng = np.random.default_rng(seed)
        nnz_total = int(rows * cols * density + 0.5)

        if nnz_total == 0:
            # Edge case: no non-zero elements, return empty arrays with correct types and indptr of size rows+1
            return np.array([], dtype=np.float64), np.array([], dtype=np.uint16), np.zeros(rows + 1, dtype=np.uint32)

        # Sample unique flat indices for non-zero elements
        flat_positions = rng.choice(rows * cols, size=nnz_total, replace=False)

        # Convert in row/col indices
        row_indices = flat_positions // cols
        col_indices = flat_positions % cols

        # Sort by row and then by column
        sort_order = np.lexsort((col_indices, row_indices))
        row_indices = row_indices[sort_order]
        col_indices = col_indices[sort_order]

        # Build a_ptrs (indptr): cumulative count per row, handling empty rows
        indptr = np.zeros(rows + 1, dtype=np.uint32)
        unique_rows, row_counts = np.unique(row_indices, return_counts=True)
        indptr[unique_rows + 1] = np.cumsum(row_counts)
        # Forward-fill to handle empty rows: indptr must be monotonically non-decreasing
        indptr = np.maximum.accumulate(indptr)

        # a_vals set to 1.0 for binary matrix, as we only care about the presence of spikes, not their magnitude
        a_vals = np.ones(nnz_total, dtype=np.float64)

        # a_idcs: columns indices as uint16 (assumes cols < 2^16)
        a_idcs = col_indices.astype(np.uint16)

        # a_ptrs: indptr
        a_ptrs = indptr

        # Validate total size against TCDM heap size and print it in human-readable format
        total_size = a_vals.nbytes + a_idcs.nbytes + a_ptrs.nbytes
        validate_tcdm_footprint(total_size, silent=False)

        return a_vals, a_idcs, a_ptrs

    def generate_dense_weights(self, in_cols, out_cols, precision, seed):
        # Generate FP32 (o altra) precision random weights and then cast to the exact specified precision (e.g. FP16 o FP8) to ensure correct bit representation
        dense = generate_random_array((in_cols, out_cols), prec=precision, seed=seed + 1) 
        b_vals = dense.astype(np.float64).flatten(order='C')  # Row-major flatten per b_vals
        
        size = b_vals.nbytes
        validate_tcdm_footprint(size)
        print(f"Dense weights footprint: {humanize.naturalsize(size, binary=True)}")
        
        # flattena and dense needed to compute golden model
        return b_vals, dense
    
    def generate_sparse_binary_csr_debug(self, rows, cols):
        """Generate simple debug sparse matrix with predictable pattern.
        
        Creates a sparse matrix where each row has exactly 2 non-zero elements
        in alternating columns, making golden results easy to verify.
        """
        nnz_per_row = 2
        nnz_total = rows * nnz_per_row
        
        # Create indices and values arrays
        a_vals = np.ones(nnz_total, dtype=np.float64)
        a_idcs = np.zeros(nnz_total, dtype=np.uint16)
        a_ptrs = np.zeros(rows + 1, dtype=np.uint32)
        
        # Fill with predictable pattern: row i has non-zeros at columns (i, i+1) % cols
        idx = 0
        for r in range(rows):
            a_ptrs[r] = idx
            col1 = r % cols
            col2 = (r + 1) % cols
            a_idcs[idx] = col1
            a_idcs[idx + 1] = col2
            idx += 2
        a_ptrs[rows] = nnz_total
        
        print(f'Debug sparse matrix: {rows}x{cols}, density={100*nnz_total/(rows*cols):.1f}%')
        total_size = a_vals.nbytes + a_idcs.nbytes + a_ptrs.nbytes
        validate_tcdm_footprint(total_size, silent=False)
        
        return a_vals, a_idcs, a_ptrs
    
    def generate_dense_weights_debug(self, in_cols, out_cols):
        """Generate simple debug dense matrix with incremental values.
        
        Creates a matrix with incremental values (0.0, 1.0, 2.0, ...) for easy
        manual verification of computation results.
        """
        # Create incremental values from 0 to (in_cols * out_cols - 1)
        dense = np.arange(in_cols * out_cols, dtype=np.float64).reshape(in_cols, out_cols)
        b_vals = dense.flatten(order='C')
        
        size = b_vals.nbytes
        validate_tcdm_footprint(size)
        print(f'Debug dense weights: {in_cols}x{out_cols} with incremental values [0..{in_cols*out_cols-1}]')
        
        return b_vals, dense
    
    def compute_golden_model(self, a_vals, a_idcs, a_ptrs, dense_weights_shaped):
        rows = a_ptrs.shape[0] - 1
        out_cols = dense_weights_shaped.shape[1]
        golden = np.zeros((rows, out_cols), dtype=np.float64)
        
        for r in range(rows):
            start = a_ptrs[r]
            end = a_ptrs[r+1]
            selected_cols = a_idcs[start:end]
            golden[r] = np.sum(dense_weights_shaped[selected_cols], axis=0)
        
        return golden.flatten()

    def main(self):
        """Default main function for data generation scripts."""
        args = self.parse_args()

        # Load param config file
        with args.cfg.open() as f:
            param = json5.loads(f.read())
    
        # Override with CLI arguments only if provided (not debug mode)
        if args.debug:
            param['rows'] = 16
            param['cols'] = 16
            param['out_cols'] = 16
        else:
            # Override config values with CLI args ONLY if they were explicitly provided
            if hasattr(args, 'rows') and args.rows is not None:
                param['rows'] = args.rows
            if hasattr(args, 'cols') and args.cols is not None:
                param['cols'] = args.cols
            if hasattr(args, 'out_cols') and args.out_cols is not None:
                param['out_cols'] = args.out_cols
    
        param['density'] = args.density
        param['seed'] = args.seed
        param['precision_dense'] = args.precision_dense
        param['section'] = args.section
        param['debug'] = args.debug

        # Emit header file
        with open(args.output, 'w') as f:
            f.write(self.emit_header(**param))


def validate_tcdm_footprint(size, silent=False):
    """Check whether data of specified size fits in TCDM.

    Throws an assertion error if the specified size exceeds the space
    available for the heap in TCDM.

    Args:
        size: The size of the data in bytes.
        silent: If True, will not print the size to stdout.
    """
    assert size < TCDM_HEAP_SIZE, \
        f'Total heap space required {humanize.naturalsize(size, binary=True)} exceeds ' \
        f'limit of {humanize.naturalsize(TCDM_HEAP_SIZE, binary=True)}'
    if not silent:
        print(f'Total heap space required {humanize.naturalsize(size, binary=True)}')
