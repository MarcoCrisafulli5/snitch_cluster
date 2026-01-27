// LibSLA: The Snitch Linear Algebra library, powered by sparse SSRs
// Copyright 2021 ETH Zurich and University of Bologna.

// Author: Paul Scheffler <paulsc@iis.ee.ethz.ch>

#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include "runtime.h"

// ============
//    Macros
// ============

#define SLA_INDIR_FMA(raccum, raoffs, raidx, raflt, rbval, rbflt)     "slli    "#raidx", "#raidx", 3          \n     add     "#raidx", "#rbval", "#raidx"   \n     fld     "#rbflt", "#raoffs"("#raidx")  \n     fmadd.d "#raccum", "#raflt", "#rbflt", "#raccum" \n"

#define SLA_INDIR_FADD(rtgt, raoffs, raidx, raflt, rbval, rbflt)     "slli    "#raidx", "#raidx", 3          \n     add     "#raidx", "#rbval", "#raidx"   \n     fld     "#rbflt", "#raoffs"("#raidx")  \n     fadd.d  "#rtgt", "#raflt", "#rbflt"    \n"

#define SLA_INDIR_REG_FMA(raccum, raoffs, raidx, raflt, rbval, rbflt, rbshf)     "sll     "#raidx", "#raidx", "#rbshf"   \n     add     "#raidx", "#rbval", "#raidx"   \n     fld     "#rbflt", "#raoffs"("#raidx")  \n     fmadd.d "#raccum", "#raflt", "#rbflt", "#raccum" \n"

#define SLA_REDUCE_FT3_6(raccum)     "fadd.d  ft4, ft4, ft5  \n     fadd.d  ft6, ft6, ft7  \n     fadd.d  fs0, fs0, ft3  \n     fadd.d  ft4, ft4, ft6  \n     fadd.d  "#raccum", fs0, ft4 \n"

#define SLA_REDUCE_FT3_5(raccum)     "fadd.d  ft3, ft3, ft4  \n     fadd.d  ft5, ft5, ft6  \n     fadd.d  ft7, ft7, ft3  \n     fadd.d  "#raccum", ft5, ft7 \n"

#define SLA_REDUCE_FT3_4(raccum)     "fadd.d  ft3, ft3, ft4  \n     fadd.d  ft5, ft5, ft6  \n     fadd.d  "#raccum", ft3, ft5 \n"

#define SLA_REDUCE_FT4_5(raccum)     "fadd.d  ft4, ft4, ft5  \n     fadd.d  ft6, ft6, ft7  \n     fadd.d  fs0, fs0, ft4  \n     fadd.d  "#raccum", ft6, fs0 \n"

#define SLA_REDUCE_FT4_4(raccum)     "fadd.d  ft4, ft4, ft5  \n     fadd.d  ft6, ft6, ft7  \n     fadd.d  "#raccum", ft4, ft6 \n"

typedef float v2f32 __attribute__((vector_size(8)));
typedef __fp16 v4f16 __attribute__((vector_size(8)));
typedef char v8f8 __attribute__((vector_size(8)));

// =================================================================================
// struct
// =================================================================================
typedef struct {
    uint32_t   num_rows;
    uint32_t   num_cols;
    uint32_t   num_nonzeros;
    uint32_t   row_ptr[435456];   //2916*100  
    uint32_t   col_ind[435456]; //2916*100
    double     values[435456]; //2916*100
} CSRMatrix;

typedef struct {
    uint32_t   num_rows;
    uint32_t   num_cols;
    uint32_t   num_nonzeros;
    uint32_t   row_ptr[435456];   //2916*100  
    uint32_t   col_ind[435456]; //2916*100
    __fp16     __attribute__ ((aligned(8))) values[435456]; //2916*100
} CSRMatrix_fp16;

//-- struct that groups the csr compression of single vectors
typedef struct {
    uint32_t   r_ptr;           //-- tot. number of nn elements  
    uint32_t   col_ind[7*7*64]; 
    __fp16     __attribute__ ((aligned(8))) values[7*7*64];
} csr_vects_fp16;

typedef struct {
    uint32_t   num_rows;
    uint32_t   num_cols;
    uint32_t   num_nonzeros;
    uint32_t   row_ptr[435456];  //2916*100  
    uint32_t   col_ind[435456];  //2916*100
    int        values[435456]; //2916*100
} CSRint;

typedef struct {
    uint32_t   num_rows;
    uint32_t   num_cols;
    uint32_t   num_nonzeros;
    uint32_t   row_ptr[435456];   
    uint32_t   col_ind[435456]; 
} CSRr;

typedef struct {
    uint32_t   rows;
    uint32_t   cols;
    uint32_t   channels;
    double     values[320 * 240]; //CONV_W * CONV_H * CONV_C
} dense_matrix;

// =================================================================================
// im2col function
// =================================================================================
// Function to fill a row of a matrix with a specified number of ones

void fillRowWithOnes(double* matrix, int numRows, int numCols, int rowToFill, int numOnes) {
    if (rowToFill < 0 || rowToFill >= numRows) {
        printf("Error: Invalid row index.\n");
        return;
    }

    if (numOnes > numCols) {
        printf("Error: The number of ones exceeds the number of columns.\n");
        return;
    }

    // Seed the random number generator
    srand(5);

    // Fill the row with ones at random positions
    int placedOnes = 0;
    while (placedOnes < numOnes) {
        int randomColumn = rand() % numCols;
        if (*(matrix + rowToFill * numCols + randomColumn) != 1.0) {
            *(matrix + rowToFill * numCols + randomColumn) = 1.0;
            placedOnes++;
        }
    }
}

void img2col(//double* image, 
            float*   image,
            int      height, 
            int      width, 
            int      patch_size, 
            float*   output
            //double*  output
            ) {
    int output_rows = patch_size * patch_size;
    int output_cols = (height - patch_size + 1) * (width - patch_size + 1);

    int output_index = 0;

    // Iterate over each patch
    for (int c = 0; c < width - patch_size + 1; c++) {
        for (int r = 0; r < height - patch_size + 1; r++) {
            // Iterate over each element within the patch
            for (int i = 0; i < patch_size; i++) {
                for (int j = 0; j < patch_size; j++) {
                    int image_row = r + i;
                    int image_col = c + j;
                    int image_index = image_row * width + image_col;

                    output[output_index] = image[image_index];
                    output_index++;
                }
            }
        }
    }
}

void conv(const double* image, 
          int           height, 
          int           width, 
          const double* filter, 
          int           kernel_size, 
          double*       output
          ) {
    int output_height = height - kernel_size + 1;
    int output_width  = width - kernel_size + 1;
    int image_row, image_col;
    int filter_row, filter_col;
    double sum, image_element, filter_element;

    for (int i = 0; i < output_height; i++) {
        for (int j = 0; j < output_width; j++) {
            sum = 0.0f;
            
            for (int m = 0; m < kernel_size; m++) {
                for (int n = 0; n < kernel_size; n++) {
                    image_row = i + m;
                    image_col = j + n;
                    filter_row = m;
                    filter_col = n;
                    
                    // Access elements in row-major format
                    image_element = image[image_row * width + image_col];
                    filter_element = filter[filter_row * kernel_size + filter_col];
                    //printf("image elem: %f filter_elem: %f mul: %f\n", image_element, filter_element, image_element*filter_element);
                    sum += image_element * filter_element;
                }
            }
            
            // Assign the result to the output matrix
            output[i * output_width + j] = sum;
            //printf("\nout val: %f\n", sum);
        }
    }
}

void conv_float(const float*  image, 
                int           height, 
                int           width, 
                const float*  filter, 
                int           kernel_size, 
                float*        output
            ) {
    int output_height = height - kernel_size + 1;
    int output_width  = width - kernel_size + 1;
    int image_row, image_col;
    int filter_row, filter_col;
    float sum, image_element, filter_element;

    for (int i = 0; i < output_height; i++) {
        for (int j = 0; j < output_width; j++) {
            sum = 0.0f;
            
            for (int m = 0; m < kernel_size; m++) {
                for (int n = 0; n < kernel_size; n++) {
                    image_row = i + m;
                    image_col = j + n;
                    filter_row = m;
                    filter_col = n;
                    
                    // Access elements in row-major format
                    image_element = image[image_row * width + image_col];
                    filter_element = filter[filter_row * kernel_size + filter_col];
                    //printf("image elem: %f filter_elem: %f mul: %f\n", image_element, filter_element, image_element*filter_element);
                    sum += image_element * filter_element;
                }
            }
            
            // Assign the result to the output matrix
            output[i * output_width + j] = sum;
            //printf("\nout val: %f\n", sum);
        }
    }
}

// =================================================================================
// im2row function
// =================================================================================
float printDenseMatrix(const double* matrix, int num_rows, int num_cols) {
    float sum = 0;
    for (int i = 0; i < num_rows; i++) {
        for (int j = 0; j < num_cols; j++) {
            printf("%f\t", matrix[i * num_cols + j]);
            sum += matrix[i * num_cols + j];
        }
        printf("\n");
    }
    return sum;
}

void printCSRMatrix(const CSRMatrix* csr) {
    printf("CSR Matrix:\n");
    printf("Num Rows: %d\n", csr->num_rows);
    printf("Num Cols: %d\n", csr->num_cols);
    printf("Num Nonzeros: %d\n", csr->num_nonzeros);

    printf("Row Pointer: ");
    for (int i = 0; i <= csr->num_rows; i++) {
        printf("%d ", csr->row_ptr[i]);
    }
    printf("\n");

    printf("Column Indices: ");
    for (int i = 0; i < csr->num_nonzeros; i++) {
        printf("%d ", csr->col_ind[i]);
    }
    printf("\n");

    printf("Values: ");
    for (int i = 0; i < csr->num_nonzeros; i++) {
        printf("%f ", csr->values[i]);
    }
    printf("\n");
}

void im2row(const double* image, int height, int width, int channels, int kernel_size, double* output) {
    int row_size = kernel_size * kernel_size * channels;
    
    int output_index  = 0;
    int input_index   = 0;
    int output_height = height - kernel_size + 1;
    int output_width  = width - kernel_size + 1;

    for (int i = 0; i < output_height; i++) {
        for (int j = 0; j < output_width; j++) {
            for (int c = 0; c < channels; c++) {
                output_index = (i * output_width + j) * row_size + c * kernel_size * kernel_size;
                
                for (int k = 0; k < kernel_size; k++) {
                    for (int l = 0; l < kernel_size; l++) {
                        input_index = ((i + k) * width + (j + l)) * channels + c;
                        output[output_index++] = image[input_index];
                    }
                }
            }
        }
    }
}

void im2row_int_hwc_to_hw(const int* image, int height, int width, int channels, int kernel_size, int* output) {
    int row_size = kernel_size * kernel_size * channels;
   
    int output_index  = 0;
    int input_index   = 0;
    int output_height = height - kernel_size + 1;
    int output_width  = width - kernel_size + 1;

    for (int i = 0; i < output_height; i++) {
        for (int j = 0; j < output_width; j++) {
            for (int c = 0; c < channels; c++) {
                output_index = (i * output_width + j) * row_size + c * kernel_size * kernel_size;
                for (int k = 0; k < kernel_size; k++) {
                    for (int l = 0; l < kernel_size; l++) {
                        input_index = ((i + k) * width + (j + l)) * channels + c;
                        output[output_index++] = image[input_index];
                        printf("val: %d\n", input_index);
                    }
                }
            }
        }
    }
}

void im2row_int_chw_to_hw_real(const int* image, int height, int width, int channels, int kernel_size, int* output) {
    int row_size = kernel_size * kernel_size * channels;
   
    int output_index  = 0;
    int input_index   = 0;
    int output_height = height - kernel_size + 1;
    int output_width  = width - kernel_size + 1;

    for (int i = 0; i < output_height; i++) {
        for (int j = 0; j < output_width; j++) {
            //printf("change receptive field\n");
            for (int k = 0; k < kernel_size; k++) {
                for (int l = 0; l < kernel_size; l++) {
                    for (int c = 0; c < channels; c++) {
                        input_index = c + channels * l + k * channels * width + j * channels + i * width * channels;
                        output[output_index++] = image[input_index];
                        //printf("val: %d\n", input_index);
                    }
                }
            }
        }
    }
}

void im2row_double_chw_to_hw_full(const double* image, int height, int width, int channels, int kernel_size, double* output) {
    int row_size = kernel_size * kernel_size * channels;
   
    int output_index  = 0;
    int input_index   = 0;
    int output_height = height - kernel_size + 1;
    int output_width  = width - kernel_size + 1;

    for (int i = 0; i < output_height; i++) {
        for (int j = 0; j < output_width; j++) {
            //printf("change receptive field\n");
            for (int k = 0; k < kernel_size; k++) {
                for (int l = 0; l < kernel_size; l++) {
                    for (int c = 0; c < channels; c++) {
                        input_index = c + channels * l + k * channels * width + j * channels + i * width * channels;
                        output[output_index++] = image[input_index];
                        //printf("val: %d\n", input_index);
                    }
                }
            }
        }
    }
}


void im2col(const int* input, int channels, int height, int width, int filter_size, int stride, int* output) {
    int output_height = (height - filter_size) / stride + 1;
    int output_width = (width - filter_size) / stride + 1;
    int col_height = channels * filter_size * filter_size;
    int col_width = output_height * output_width;
    int col_index = 0;
    for (int c = 0; c < channels; ++c) {
        for (int fy = 0; fy < filter_size; ++fy) {
            for (int fx = 0; fx < filter_size; ++fx) {
                for (int y = 0; y < output_height; ++y) {
                    for (int x = 0; x < output_width; ++x) {
                        int input_y = y * stride + fy;
                        int input_x = x * stride + fx;
                        //int col_index = (((c * filter_size + fy) * filter_size + fx) * col_width) + (y * output_width + x);
                        //printf("a_val elem: %d\n", input[(c * height + input_y) * width + input_x]);
                        output[col_index++] = input[(c * height + input_y) * width + input_x];
                    }
                }
            }
        }
    }
}

void im2row_float(const float* image, int height, int width, int channels, int kernel_size, float* output) {
    int row_size = kernel_size * kernel_size * channels;
    
    int output_index  = 0;
    int input_index   = 0;
    int output_height = height - kernel_size + 1;
    int output_width  = width - kernel_size + 1;

    for (int i = 0; i < output_height; i++) {
        for (int j = 0; j < output_width; j++) {
            for (int c = 0; c < channels; c++) {
                output_index = (i * output_width + j) * row_size + c * kernel_size * kernel_size;
                
                for (int k = 0; k < kernel_size; k++) {
                    for (int l = 0; l < kernel_size; l++) {
                        input_index = ((i + k) * width + (j + l)) * channels + c;
                        output[output_index++] = image[input_index];
                    }
                }
            }
        }
    }
}

void image_to_csrXXX(const double* In, int H, int W, int C, int k, CSRMatrix* B) {
    int NNZ = 0;
    int H_o = H - k + 1;
    int W_o = W - k + 1;
    double value = 0;
    B->num_nonzeros = 0;
    B->row_ptr[0]   = 0;

    // Step 2: Perform the im2row transformation and compress to CSR format
    int h, w, c, x, y;
    for (h = 0; h < H_o; h++) {
        for (w = 0; w < W_o; w++) {
            for (c = 0; c < C; c++) {
                for (x = 0; x < k; x++) {
                    for (y = 0; y < k; y++) {
                        value = In[((h + x) * W + (w + y)) * C + c];
                        //printf("inpux idx im2csr: %d\n", ((h + x) * W + (w + y)) * C + c);
                        if (value != 0) {
                            B->values[NNZ]  = value;
                            B->col_ind[NNZ] = (c * k + x) * k + y;
                            NNZ++;
                        }
                    }
                }
            }
            B->row_ptr[h * W_o + w + 1] = NNZ;
        }
    }
    B->num_nonzeros = NNZ;
}
void image_to_csrXXX_float(const float* In, int H, int W, int C, int k, CSRMatrix* B) {
    int NNZ = 0;
    int H_o = H - k + 1;
    int W_o = W - k + 1;
    float value = 0;
    B->num_nonzeros = 0;
    B->row_ptr[0]   = 0;

    // Step 2: Perform the im2row transformation and compress to CSR format
    int h, w, c, x, y;
    for (h = 0; h < H_o; h++) {
        for (w = 0; w < W_o; w++) {
            for (c = 0; c < C; c++) {
                for (x = 0; x < k; x++) {
                    for (y = 0; y < k; y++) {
                        value = In[((h + x) * W + (w + y)) * C + c];
                        //printf("inpux idx im2csr: %d\n", ((h + x) * W + (w + y)) * C + c);
                        if (value != 0) {
                            B->values[NNZ]  = value;
                            B->col_ind[NNZ] = (c * k + x) * k + y;
                            NNZ++;
                        }
                    }
                }
            }
            B->row_ptr[h * W_o + w + 1] = NNZ;
        }
    }
    B->num_nonzeros = NNZ;
}

void image_to_csr(double* In, int H, int W, int C, int k, CSRMatrix* B) {
    int NNZ = 0;
    int H_o = H - k + 1;
    int W_o = W - k + 1;

    B->num_nonzeros = 0;
    B->row_ptr[0]   = 0;

    // Step 2: Perform the im2row transformation and compress to CSR format
    int h, w, c, x, y;
    for (h = 0; h < H_o; h++) {
        for (w = 0; w < W_o; w++) {
            for (c = 0; c < C; c++) {
                for (x = 0; x < k; x++) {
                    for (y = 0; y < k; y++) {
                        double value = In[(c * H * W) + ((h + x) * W) + (w + y)];
                        if (value != 0) {
                            B->values[NNZ]  = value;
                            B->col_ind[NNZ] = (c * k + x) * k + y;
                            NNZ++;
                        }
                    }
                }
            }
            B->row_ptr[h * W_o + w + 1] = NNZ;
        }
    }
    B->num_nonzeros = NNZ;
}

void im2csr_hwc(double* In, int H, int W, int C, int k, CSRMatrix* B) {
    int NNZ = 0;
    int H_o = H - k + 1;
    int W_o = W - k + 1;

    B->num_nonzeros = 0;
    B->row_ptr[0]   = 0;

    for (int h = 0; h < H_o; h++) {
        for (int w = 0; w < W_o; w++) {
            for (int x = 0; x < k; x++) {
                for (int y = 0; y < k; y++) {
                    for (int c = 0; c < C; c++) {
                        double value = In[(h + x) * W * C + (w + y) * C + c];
                        if (value != 0) {
                            //B->values[NNZ]  = value;
                            B->col_ind[NNZ] = c + y * C + x * C * k;
                            NNZ++;
                        }
                    }
                }
            }
            B->row_ptr[h * W_o + w + 1] = NNZ;
        }
    }
    B->num_nonzeros = NNZ;
}

void im2csr_hwc_fp16(__fp16* In, int H, int W, int C, int k, CSRMatrix_fp16* B) {
    int NNZ = 0;
    int H_o = H - k + 1;
    int W_o = W - k + 1;

    B->num_nonzeros = 0;
    B->row_ptr[0]   = 0;

    for (int h = 0; h < H_o; h++) {
        for (int w = 0; w < W_o; w++) {
            for (int x = 0; x < k; x++) {
                for (int y = 0; y < k; y++) {
                    for (int c = 0; c < C; c++) {
                        double value = In[(h + x) * W * C + (w + y) * C + c];
                        if (value != 0) {
                            B->values[NNZ]  = value;
                            B->col_ind[NNZ] = c + y * C + x * C * k;
                            NNZ++;
                        }
                    }
                }
            }
            B->row_ptr[h * W_o + w + 1] = NNZ;
        }
    }
    B->num_nonzeros = NNZ;
}

void image_to_csr_float(float* In, int H, int W, int C, int k, CSRMatrix* B) {
    int NNZ = 0;
    int H_o = H - k + 1;
    int W_o = W - k + 1;

    B->num_nonzeros = 0;
    B->row_ptr[0]   = 0;

    // Step 2: Perform the im2row transformation and compress to CSR format
    int h, w, c, x, y;
    for (h = 0; h < H_o; h++) {
        for (w = 0; w < W_o; w++) {
            for (c = 0; c < C; c++) {
                for (x = 0; x < k; x++) {
                    for (y = 0; y < k; y++) {
                        float value = In[(c * H * W) + ((h + x) * W) + (w + y)];
                        if (value != 0) {
                            B->values[NNZ]  = value;
                            B->col_ind[NNZ] = (c * k + x) * k + y;
                            NNZ++;
                        }
                    }
                }
            }
            B->row_ptr[h * W_o + w + 1] = NNZ;
        }
    }
    B->num_nonzeros = NNZ;
}

void dense_matmul(const double* image, int height, int width, const double* filter, int kernel_height, int kernel_width, double* output) {
    // Iterate over each output element
    int image_index, filter_index;
    double sum;
    printf("height: %d, width: %d\n", height, width);
    for (int i = 0; i < height; i++) {
        for (int j = 0; j < width; j++) {
            sum = 0.0f;

            // Perform dot product of the corresponding row in image and column in filter
            for (int k = 0; k < kernel_height; k++) {
                for (int l = 0; l < kernel_width; l++) {
                    image_index = j * kernel_height + k + 16 * i;
                    filter_index = k * kernel_width + l;
                    sum += image[image_index] * filter[filter_index];
                }
            }
            output[i * width + j] = sum;
        }
    }
}

void dense_matmul_lif(const double* image, int height, int width, const double* filter, int kernel_height, int kernel_width, double* v, int* s_out) {
    // Iterate over each output element
    int image_index, filter_index;
    double sum;
    double alpha = 0.2;
    double vth   = 2.54;
    int s_out_idx = 0;
    int v_idx = 0;
    double v_val = 0;
    printf("height: %d, width: %d\n", height, width);
    for (int i = 0; i < height; i++) {
        for (int j = 0; j < width; j++) {
            sum = 0.0f;

            // Perform dot product of the corresponding row in image and column in filter
            for (int k = 0; k < kernel_height; k++) {
                for (int l = 0; l < kernel_width; l++) {
                    //image_index = j * kernel_height + k * kernel_width + 16 * i + l;
                    image_index = j * width + k * kernel_width + i * height + l;
                    filter_index = k * kernel_width + l;
                    sum += image[image_index] * filter[filter_index];
                    printf("image[%d]: %lf, filter[%d]: %lf\n", image_index, image[image_index], filter_index, filter[filter_index]);
                }
            }
            v_idx = i * width + j; 
            //-- LIF dynamics
            v_val = v[v_idx];
            v_val += sum;
            if(v_val >= vth)
                s_out[++s_out_idx] = 1;
            else 
                s_out[++s_out_idx] = 0;
            
            v[v_idx] += v_val * alpha;
            v_idx++;
            printf("    v_val: %lf\n", v_val);
        }
    }
}

void dense_matmul_lif_c(const double* image, int height_a, int width_a, const double* filter, int width_b, double* v, int* s_out) {
    // Iterate over each output element
    int image_index, filter_index;
    double sum;
    double alpha = 0.2;
    double vth   = 2.54;
    int s_out_idx = 0;
    int v_idx = 0;
    double v_val = 0;
    
    for (int i = 0; i < height_a; i++) { // Cahnge row a
        for (int j = 0; j < width_b; j++) { // change b col
            sum = 0.0f;
            // Perform dot product of the corresponding row in image and column in filter
            for(int k = 0; k < width_a; k++){
                //image_index = j * kernel_height + k * kernel_width + 16 * i + l;
                image_index = i * width_a + k;
                filter_index = j + k * 2; //k * width + j
                sum += image[image_index] * filter[filter_index];
                //if(j > 1)
                    //printf("image[%d]: %lf, filter[%d]: %lf\n", image_index, image[image_index], filter_index, filter[filter_index]);
            }
            //-- LIF dynamics
            v_val = v[v_idx];
            v_val += sum;
            if(v_val >= vth)
                s_out[++s_out_idx] = 1;
            else 
                s_out[++s_out_idx] = 0;
            
            v[v_idx] = v_val * alpha;
            v_idx++;
            //printf("    v_val: %lf\n", v_val);
        }
    }
}

static void dmatmul(double *a, double *b, double *c, int astride, int bstride, int cdim_0, int cdim_1)
{
    int i, j, p;

    for (i = 0; i < cdim_0; i++)
    {
        for (j = 0; j < cdim_1; j++)
        {
            c[i * cdim_1 + j] = 0.0;
            for (p = 0; p < (astride); p++)
            {
                c[i * cdim_1 + j] += a[i * (astride) + p] * b[p * (bstride) + j];
                //c[i * cdim_1 + j] += a[j * (astride) + p + 16 * i] * b[p * (bstride)];
            }
        }
    }
}

static void dmatmul_float(float *a, float *b, float *c, int astride, int bstride, int cdim_0, int cdim_1)
{
    int i, j, p;

    for (i = 0; i < cdim_0; i++)
    {
        for (j = 0; j < cdim_1; j++)
        {
            c[i * cdim_1 + j] = 0.0;
            for (p = 0; p < (astride); p++)
            {
                c[i * cdim_1 + j] += a[i * (astride) + p] * b[p * (bstride) + j];
                //c[i * cdim_1 + j] += a[j * (astride) + p + 16 * i] * b[p * (bstride)];
            }
        }
    }
}

//void initializeImage(double* image, int height, int width, int channels, float zero_percentage) {
//    srand(5);
//    // Calculate the total number of elements in the image
//    int num_elements = height * width * channels;
//
//    // Calculate the number of zeros to be filled
//    int num_zeros = (int)(zero_percentage * num_elements);
//    float a = 0.5;
//
//    // Initialize the image with zeros
//    for (int i = 0; i < num_elements; i++) {
//        image[i] = 0.0;
//    }
//
//    // Fill random positions with non-zero values
//    int num_non_zeros = num_elements - num_zeros;
//    for (int i = 0; i < num_non_zeros; i++) {
//        int random_index;
//        do {
//            random_index = rand() % num_elements; // Generate a random index
//        } while (image[random_index] != 0.0); // Repeat if the position is already filled
//
//        image[random_index] = ((float)rand() / (float)(RAND_MAX)) * a; // Fill with a non-zero value
//    }
//}

//void initializeImage_float(float* image, int height, int width, int channels, float zero_percentage) {
//    srand(5);
//    // Calculate the total number of elements in the image
//    int num_elements = height * width * channels;
//
//    // Calculate the number of zeros to be filled
//    int num_zeros = (int)(zero_percentage * num_elements);
//    float a = 0.5;
//
//    // Initialize the image with zeros
//    for (int i = 0; i < num_elements; i++) {
//        image[i] = 0.0;
//    }
//
//    // Fill random positions with non-zero values
//    int num_non_zeros = num_elements - num_zeros;
//    for (int i = 0; i < num_non_zeros; i++) {
//        int random_index;
//        do {
//            random_index = rand() % num_elements; // Generate a random index
//        } while (image[random_index] != 0.0); // Repeat if the position is already filled
//
//        image[random_index] = ((float)rand() / (float)(RAND_MAX)) * a; // Fill with a non-zero value
//    }
//}

//void initializeImage_nnz_elem(double* image, int height, int width, int channels, int number_of_non_zero_elems) {
//    int total_elements = height * width * channels;
//    int zero_elements = total_elements - number_of_non_zero_elems;
//    int random_index;
//    int range = total_elements;
//
//    // Seed the random number generator
//    srand(5);
//
//    // Set all elements to zero initially
//    for (int i = 0; i < total_elements; i++) {
//        image[i] = 0.0;
//    }
//
//    // Set random non-zero elements
//    for (int i = 0; i < number_of_non_zero_elems; i++) {  
//        random_index = rand() % range;
//
//        while (image[random_index] != 0.0) {
//            random_index = rand() % range;
//        }
//        image[random_index] = (float)rand() / RAND_MAX;
//    }
//}

//void initializeImage_nnz_elem_float(float* image, int height, int width, int channels, int number_of_non_zero_elems) {
//    int total_elements = height * width * channels;
//    int zero_elements = total_elements - number_of_non_zero_elems;
//    int random_index;
//    int range = total_elements;
//
//    // Seed the random number generator
//    srand(5);
//
//    // Set all elements to zero initially
//    for (int i = 0; i < total_elements; i++) {
//        image[i] = 0.0;
//    }
//
//    // Set random non-zero elements
//    for (int i = 0; i < number_of_non_zero_elems; i++) {  
//        random_index = rand() % range;
//
//        while (image[random_index] != 0.0) {
//            random_index = rand() % range;
//        }
//        image[random_index] = (float)rand() / RAND_MAX;
//    }
//}

void printDenseMatrix_struct(const dense_matrix matrix) {
    for (int i = 0; i < matrix.rows; i++) {
        for (int j = 0; j < matrix.cols; j++) {
            printf("%f\t", matrix.values[i * matrix.cols + j]);
        }
        printf("\n");
    }
}


void compressToCSRskip(float* matrix, int num_rows, int num_cols, CSRMatrix *csr, int * skip_vector) {

    csr->num_rows     = num_rows;
    csr->num_cols     = num_cols;

    int empty_row  = 0;
    int skip_index = 0;
    //-- Count the number of non-zero elements
    int num_nonzeros = 0;
    int nnz_index = 0;
    float value   = 0;
    for (int i = 0; i < num_rows; i++) {
        csr->row_ptr[i] = nnz_index;
        for (int j = 0; j < num_cols; j++) {
            value = matrix[i * num_cols + j];
            if (value != 0) {
                csr->col_ind[nnz_index] = j;
                //printf("\ncsr.col_ind[nnz_index]: %d\n", csr->col_ind[nnz_index]);
                //printf("\nnnz_index: %d\n", nnz_index);
                //printf("\nj: %d\n", j); 
                num_nonzeros++;
                csr->values[nnz_index] = value;
                //printf("\n csr _val: %f nnz_index: %d\n", csr->values[nnz_index], nnz_index);
                nnz_index++;
                empty_row++;
            }
        }
        if (empty_row != 0){
            skip_vector[skip_index] = i;
            skip_index++;
                
        }
        empty_row = 0;
    }
    csr->num_nonzeros = num_nonzeros;
    csr->row_ptr[num_rows] = nnz_index;
}

// =================================================================================
// Compress to CSR function
// =================================================================================
void compressToCSR(double* matrix, int num_rows, int num_cols, CSRMatrix *csr) {

    csr->num_rows     = num_rows;
    csr->num_cols     = num_cols;

    //-- Count the number of non-zero elements
    int num_nonzeros = 0;
    int nnz_index    = 0;
    int row_start    = 0;
    double value     = 0;
    for (int i = 0; i < num_rows; i++) {
        csr->row_ptr[i] = nnz_index;
        for (int j = 0; j < num_cols; j++) {
            value = matrix[i * num_cols + j];
            if (value != 0) {
                csr->col_ind[nnz_index] = j;
                //printf("\ncsr.col_ind[nnz_index]: %d\n", csr->col_ind[nnz_index]);
                //printf("\nnnz_index: %d\n", nnz_index);
                //printf("\nj: %d\n", j); 
                num_nonzeros++;
                csr->values[nnz_index] = value;
                //printf("\n csr _val: %f nnz_index: %d\n", csr->values[nnz_index], nnz_index);
                nnz_index++;
            }
        }
    }
    csr->num_nonzeros = num_nonzeros;
    csr->row_ptr[num_rows] = nnz_index;
}

static inline void __attribute__ ((noinline)) snn_linear_vect_leaky(
    uint32_t         mbuf_imap_rptr,
    uint8_t  * const mbuf_imap_idcs,
    __fp16   * const mbuf_w,
    __fp16   * const v_d,
    uint32_t * const mbuf_omap_rptr,
    uint8_t  * const mbuf_omap_idcs
){  
    uint32_t ofmap; //-- TODO: repmap it to mbuf_omap_idcs
    
    unsigned long long vth_hex   = 0x4182418241824182;
    double vth_v_d = *(double*)&vth_hex;

    unsigned long long alpha_int = 0x3a663a663a663a66;  // Represents 1.0 in double precision
    double alpha = *(double*)&alpha_int;
    for(int i = 0; i < K * K; i++){
        if(mbuf_imap_rptr != 0){
            //-- Set Stride (?)
            __rt_sssr_cfg_write(__RT_SSSR_IDX_CFG(2,0,0), 1, __RT_SSSR_REG_IDX_CFG);

            //-- Set boundaries of the stream
            __rt_sssr_cfg_write(mbuf_imap_rptr-1, 1, __RT_SSSR_REG_BOUND_0);

            //-- Set w_vals pointer
            __rt_sssr_cfg_write_ptr(mbuf_w, 1, __RT_SSSR_REG_IDX_BASE);

            //-- Set spike indices pointer
            __rt_sssr_cfg_write_ptr(mbuf_imap_idcs, 1, __RT_SSSR_REG_RPTR_INDIR);

            //-- Start stream 
            __RT_SSSR_BLOCK_BEGIN 
            asm volatile (
                //-- Load membrane potential v
                "fld          ft3, 0(%[v_d])           \n"

                //-- Frep with vfadd (SIMD), we employ 4 reduction registers
                "frep.o     %[rptr], 1, 3, 0b0101      \n"
                "vfadd.h     ft3, ft1, ft3             \n"

                //-- Register reduction ft3 to ft6
                "vfadd.h    ft3, ft3, ft4              \n"
                "vfadd.h    ft5, ft5, ft6              \n"
                "vfadd.h    ft3, ft3, ft5              \n" // final result in ft3 = [a, b, c, d]

                //---------- ALIF Dynamics -------------//
                //-- Load the threshold
                "fld          ft4,   0(%[vth_v_d])     \n" //-- Load the mem. pot. 
                //-- Decay and compare
                "vfmul.r.h    ft3, ft3, %[alpha]       \n"   
                "vfle.h       t3, ft3, ft4             \n"  
                // TODO: store t3. how can I do it??
                // The result is i.e.: 0000 0000 0000 1111 if the second entry crosses the vth treshold 
                // which ends in t3 <-- 15 how can I do a SIMD store?? aka scatter

                //-- Bitmasking + branch + store
         //       "andi         t4, t3, 1                \n" //-- Mask it
         //       "bgeu         zero, t4, 1f             \n" //-- Check, if spike --> go forward, if not jump to 1f
         //       "sw           %[bm_1], 0(%[ofmap])     \n" //-- store 1
         //       "j            2f                       \n" //-- jump to 2f
         //  "1:  sw           zero, 0(%[ofmap])        \n" //-- storeero
         //              
         //  "2:  andi         t4, t3, 2                \n"
         //      "bgeu         zero, t4, 3f             \n"
         //      "sw           %[bm_1], 4(%[ofmap])     \n"
         //      "j            4f                       \n"    
         //  "3:  sw           zero, 4(%[ofmap])        \n"
         //  "4:  andi         t4, t3, 4                \n"
         //      "bgeu         zero, t4, 5f             \n"
         //      "sw           %[bm_1],    8(%[ofmap])  \n"
         //      "j            6f                       \n"    
         //  "5:  sw           zero, 8(%[ofmap])        \n"      
         //  "6:  andi         t4, t3, 8                \n"
         //      "bgeu         zero, t4, 7f             \n"
         //      "sw           %[bm_1], 12(%[ofmap])    \n"        
         //      "j            8f                       \n"    
         //  "7:  sw           zero, 12(%[ofmap])       \n"
         //  "8:  add          %[ofmap], %[ofmap], 12   \n"

                //-- Store mem. pot.
                "fsd          ft3, 0(%[v_d])           \n" 

                : [ofmap]"+&r"(ofmap)
                : [rptr]"r"(mbuf_imap_rptr - 1), [v_d]"r"(v_d), [vth_v_d]"r"(&vth_v_d), [zero]"f"(0.0), [alpha]"f"(alpha), [bm_1]"r"(1)
                : "memory", "ft3", "ft4", "ft5", "ft6", "fs0"
            );
            __RT_SSSR_BLOCK_END
        }else
            *v_d *= 0.2;
    }
}

void __attribute__ ((noinline)) compress_to_CSR_fp16(__fp16* matrix, int num_rows, int num_cols, csr_vects_fp16 *csr) {
    //-- Count the number of non-zero elements
    int num_nonzeros = 0;
    int nnz_index    = 0;
    int row_start    = 0;
    __fp16 value     = 0;
    for (int i = 0; i < num_rows; i++) {
        csr->r_ptr = nnz_index;
        for (int j = 0; j < num_cols; j++) {
            value = matrix[i * num_cols + j];
            if (value != 0) {
                csr->col_ind[nnz_index] = j;
                //printf("\ncsr.col_ind[nnz_index]: %d\n", csr->col_ind[nnz_index]);
                //printf("\nnnz_index: %d\n", nnz_index);
                //printf("\nj: %d\n", j); 
                num_nonzeros++;
                csr->values[nnz_index] = value;
                //printf("\n csr _val: %f nnz_index: %d\n", csr->values[nnz_index], nnz_index);
                nnz_index++;
            }
        }
    }
    csr->r_ptr = nnz_index;
    return;
}

void __attribute__ ((noinline)) compress_to_csr_vects_fp16(__fp16* matrix, int h, int w, int c, csr_vects_fp16 *csr) {
    //-- Count the number of non-zero elements
    int nnz_index    = 0;
    __fp16 value     = 0;
    for(int i = 0; i < h * w; i += h*w){
        for (int j = 0; j < c; j++) {
            value = matrix[i + j];
            if (value != 0) {
                csr->col_ind[nnz_index] = j;
                csr->values[nnz_index]  = value;
                nnz_index++;
            }
        }
        csr->r_ptr = nnz_index;
    }
    return;
}

void compressToCSR_int(int* matrix, int num_rows, int num_cols, CSRMatrix *csr) {

    csr->num_rows     = num_rows;
    csr->num_cols     = num_cols;

    //-- Count the number of non-zero elements
    int num_nonzeros = 0;
    int nnz_index    = 0;
    int row_start    = 0;
    int value     = 0;
    for (int i = 0; i < num_rows; i++) {
        csr->row_ptr[i] = nnz_index;
        for (int j = 0; j < num_cols; j++) {
            value = matrix[i * num_cols + j];
            if (value != 0) {
                csr->col_ind[nnz_index] = j;
                //printf("\ncsr.col_ind[nnz_index]: %d\n", csr->col_ind[nnz_index]);
                //printf("\nnnz_index: %d\n", nnz_index);
                //printf("\nj: %d\n", j); 
                num_nonzeros++;
                csr->values[nnz_index] = value;
                //printf("\n csr _val: %f nnz_index: %d\n", csr->values[nnz_index], nnz_index);
                nnz_index++;
            }
        }
    }
    csr->num_nonzeros = num_nonzeros;
    csr->row_ptr[num_rows] = nnz_index;
}

void reduced_compressToCSR(int* matrix, int num_rows, int num_cols, CSRr *csr) {

    csr->num_rows     = num_rows;
    csr->num_cols     = num_cols;

    //-- Count the number of non-zero elements
    int num_nonzeros = 0;
    int nnz_index = 0;
    int row_start = 0;
    double value  = 0;
    for (int i = 0; i < num_rows; i++) {
        csr->row_ptr[i] = nnz_index;
        for (int j = 0; j < num_cols; j++) {
            value = matrix[i * num_cols + j];
            if (value != 0) {
                csr->col_ind[nnz_index] = j;
                num_nonzeros++;
                nnz_index++;
            }
        }
    }
    csr->num_nonzeros = num_nonzeros;
    csr->row_ptr[num_rows] = nnz_index;
}

void compressToCSR_float(float* matrix, int num_rows, int num_cols, CSRMatrix *csr) {

    csr->num_rows     = num_rows;
    csr->num_cols     = num_cols;

    //-- Count the number of non-zero elements
    int num_nonzeros = 0;
    int nnz_index = 0;
    int row_start = 0;
    float value   = 0;
    for (int i = 0; i < num_rows; i++) {
        csr->row_ptr[i] = nnz_index;
        for (int j = 0; j < num_cols; j++) {
            value = matrix[i * num_cols + j];
            if (value != 0) {
                csr->col_ind[nnz_index] = j;
                //printf("\ncsr.col_ind[nnz_index]: %d\n", csr->col_ind[nnz_index]);
                //printf("\nnnz_index: %d\n", nnz_index);
                //printf("\nj: %d\n", j); 
                num_nonzeros++;
                csr->values[nnz_index] = value;
                //printf("\n csr _val: %f nnz_index: %d\n", csr->values[nnz_index], nnz_index);
                nnz_index++;
            }
        }
    }
    csr->num_nonzeros = num_nonzeros;
    csr->row_ptr[num_rows] = nnz_index;
}

// ============================================================================
//    snn_c_sz8_dm_if
//    snn kernel with sparse vector of spikes (z) and dense weights matrix
//    result is stored in a dense vector. Neuron model: Integrate and FIRE (IF).
//    It implements a single SNN layer
// ============================================================================

static __attribute__((always_inline)) void snn_c_sz8_dm_if(
    uint8_t  * z_idcs, // Indexes of the Input Spike Vector (Z)
    uint32_t   z_len,  // Lenght of the Input Spike Vector
    double   * w_vals, // Weights of the layer
    uint32_t   w_cols, // Number of columns of the weight matrix
    uint32_t   w_rows, // Number of rows of the weight matrix
    double   * v     , // Memebrane potential 
    uint32_t * z_out_d,// Dense Spike output vector 
    double     v_th[]  // thresold 
) { 
    for(int i = 0; i < w_cols; i++){
        for(int j = 0; j < z_len; j++)
            v[i] += w_vals[z_idcs[j] + i*w_rows]; //-- if we store the matrix by stacking the columns
        
        //-- Compare membrane potential with the thresold, let's do it outside the for cycle
        if(v[i] >= v_th[i]){
            v[i]     = 0; //-- Reset the membrane potential
            *z_out_d = 1; //-- Update the output spikes vector
        }
        z_out_d += 1;
    }
}

static __attribute__((always_inline)) uint32_t snn_c_sz8_dm_s(
    uint8_t  * z_idcs ,
    uint32_t   z_len  ,
    double   * w_vals ,
    uint32_t   w_cols ,
    uint32_t   w_rows ,
    double   * v      ,
    uint8_t  * z_out_s,
    double     v_th[]
) { 
    uint32_t z_out_len = 0;
    
    for(int i = 0; i < w_cols; i++){
        for(int j = 0; j < z_len; j++)
            v[i] += w_vals[z_idcs[j] + i*w_rows]; //-- if we store the matrix by stacking the columns
        
        //printf("v: %lf i: %d\n", v[i], i);
        //-- Compare membrane potential with the thresold, let's do it outside the for cycle
        if(v[i] >= v_th[i]){
            v[i]                 = 0; //-- Reset the membrane potential
            z_out_s[z_out_len]   = i; //-- Update the output spikes vector
            z_out_len++; //-- 
        }
    }
    return z_out_len;
}