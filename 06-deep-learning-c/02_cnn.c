/*
 * =============================================================================
 * FASE 6 — MODUL 2: CONVOLUTIONAL NEURAL NETWORK (CNN) DI C
 * =============================================================================
 *
 * CNN = Neural Network untuk data spasial (gambar, sinyal, time series).
 *
 * Key insight: CNN mengeksploitasi LOCAL PATTERNS.
 * - Di gambar: edge, corner, texture
 * - Di sinyal: frequency components, transients
 *
 * Analogi Teknik Elektro:
 * - Convolution di CNN = PERSIS convolution di signal processing!
 * - Filter/kernel di CNN = FIR filter coefficients
 * - Feature map = output sinyal setelah filtering
 * - Pooling = downsampling
 *
 * COMPILE:
 * gcc -Wall -Wextra -std=c11 -O2 -o cnn 02_cnn.c -lm
 *
 * =============================================================================
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <float.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* =========================================================================
 * BAGIAN 1: Convolution Operation
 * =========================================================================
 * Convolution 2D pada image:
 *
 * Input:     Kernel:     Output:
 * [1 2 3]   [1 0]       [1*1+2*0+4*0+5*1] = [6 ...]
 * [4 5 6]   [0 1]       [...]
 * [7 8 9]
 *
 * output[i][j] = sum over (ki,kj) of input[i+ki][j+kj] * kernel[ki][kj]
 */

typedef struct {
    float *data;
    int height;
    int width;
    int channels;
} Image;

Image image_create(int h, int w, int c) {
    Image img;
    img.height = h;
    img.width = w;
    img.channels = c;
    img.data = (float *)calloc(h * w * c, sizeof(float));
    return img;
}

void image_free(Image *img) {
    free(img->data);
    img->data = NULL;
}

/* Access pixel: data[channel][row][col] layout (CHW) */
static inline float img_at(const Image *img, int c, int h, int w) {
    return img->data[c * img->height * img->width + h * img->width + w];
}

static inline void img_set(Image *img, int c, int h, int w, float val) {
    img->data[c * img->height * img->width + h * img->width + w] = val;
}

/* =========================================================================
 * Conv2D Layer
 * =========================================================================
 * Parameters:
 * - n_filters: jumlah filter (= output channels)
 * - kernel_size: ukuran kernel (3x3, 5x5, dll)
 * - Stride dan padding untuk simplicity = 1 dan 0
 */

typedef struct {
    float *kernels;   /* [n_filters x in_channels x kh x kw] */
    float *biases;    /* [n_filters] */
    int n_filters;
    int in_channels;
    int kernel_h;
    int kernel_w;
} Conv2DLayer;

Conv2DLayer conv2d_create(int n_filters, int in_channels, int kernel_size) {
    Conv2DLayer l;
    l.n_filters = n_filters;
    l.in_channels = in_channels;
    l.kernel_h = kernel_size;
    l.kernel_w = kernel_size;

    int kernel_total = n_filters * in_channels * kernel_size * kernel_size;
    l.kernels = (float *)malloc(kernel_total * sizeof(float));
    l.biases = (float *)calloc(n_filters, sizeof(float));

    /* Kaiming/He initialization */
    float scale = sqrtf(2.0f / (in_channels * kernel_size * kernel_size));
    for (int i = 0; i < kernel_total; i++) {
        float u1 = ((float)rand() + 1) / (RAND_MAX + 1.0f);
        float u2 = (float)rand() / RAND_MAX;
        l.kernels[i] = scale * sqrtf(-2.0f * logf(u1)) * cosf(2.0f * M_PI * u2);
    }

    return l;
}

void conv2d_free(Conv2DLayer *l) {
    free(l->kernels);
    free(l->biases);
}

/* Forward pass: convolution */
Image conv2d_forward(const Conv2DLayer *l, const Image *input) {
    int out_h = input->height - l->kernel_h + 1;  /* valid padding */
    int out_w = input->width - l->kernel_w + 1;
    Image output = image_create(out_h, out_w, l->n_filters);

    for (int f = 0; f < l->n_filters; f++) {
        for (int oh = 0; oh < out_h; oh++) {
            for (int ow = 0; ow < out_w; ow++) {
                float sum = l->biases[f];

                /* Convolve across all input channels */
                for (int c = 0; c < l->in_channels; c++) {
                    for (int kh = 0; kh < l->kernel_h; kh++) {
                        for (int kw = 0; kw < l->kernel_w; kw++) {
                            int kernel_idx = f * l->in_channels * l->kernel_h * l->kernel_w
                                           + c * l->kernel_h * l->kernel_w
                                           + kh * l->kernel_w + kw;
                            sum += img_at(input, c, oh + kh, ow + kw)
                                 * l->kernels[kernel_idx];
                        }
                    }
                }

                img_set(&output, f, oh, ow, sum);
            }
        }
    }

    return output;
}

/* ReLU activation (in-place) */
void image_relu(Image *img) {
    int total = img->height * img->width * img->channels;
    for (int i = 0; i < total; i++) {
        if (img->data[i] < 0) img->data[i] = 0;
    }
}

/* =========================================================================
 * BAGIAN 2: Max Pooling
 * =========================================================================
 * Pooling = downsampling. Reduce spatial dimensions.
 * Max pool 2x2: dari setiap 2x2 region, ambil nilai terbesar.
 */

Image max_pool_2d(const Image *input) {
    int out_h = input->height / 2;
    int out_w = input->width / 2;
    Image output = image_create(out_h, out_w, input->channels);

    for (int c = 0; c < input->channels; c++) {
        for (int oh = 0; oh < out_h; oh++) {
            for (int ow = 0; ow < out_w; ow++) {
                float max_val = -FLT_MAX;
                for (int ph = 0; ph < 2; ph++) {
                    for (int pw = 0; pw < 2; pw++) {
                        float val = img_at(input, c, oh * 2 + ph, ow * 2 + pw);
                        if (val > max_val) max_val = val;
                    }
                }
                img_set(&output, c, oh, ow, max_val);
            }
        }
    }

    return output;
}

/* =========================================================================
 * BAGIAN 3: Flatten - Convert image ke vector untuk dense layer
 * =========================================================================
 */

float *image_flatten(const Image *img) {
    int total = img->height * img->width * img->channels;
    float *flat = (float *)malloc(total * sizeof(float));
    memcpy(flat, img->data, total * sizeof(float));
    return flat;
}

/* =========================================================================
 * BAGIAN 4: Simple CNN Forward (LeNet-like)
 * =========================================================================
 * Architecture:
 * Input (1, 8, 8) -> Conv(4, 3x3) -> ReLU -> Pool(2x2)
 *                  -> Conv(8, 3x3) -> ReLU -> Flatten -> Dense -> Softmax
 */

void demo_cnn_forward(void) {
    printf("=== CNN Forward Pass Demo ===\n\n");

    srand(42);

    /* Create a simple 8x8 grayscale "image" */
    Image input = image_create(8, 8, 1);
    for (int h = 0; h < 8; h++) {
        for (int w = 0; w < 8; w++) {
            /* Simple pattern: top-left bright, bottom-right dark */
            img_set(&input, 0, h, w, 1.0f - (h + w) / 14.0f);
        }
    }

    printf("Input: %dx%dx%d\n", input.channels, input.height, input.width);

    /* Conv layer 1: 1 channel -> 4 filters, 3x3 kernel */
    Conv2DLayer conv1 = conv2d_create(4, 1, 3);
    Image out1 = conv2d_forward(&conv1, &input);
    image_relu(&out1);
    printf("After Conv1 (4 filters, 3x3) + ReLU: %dx%dx%d\n",
           out1.channels, out1.height, out1.width);

    /* Max pooling 2x2 */
    Image pool1 = max_pool_2d(&out1);
    printf("After MaxPool 2x2: %dx%dx%d\n",
           pool1.channels, pool1.height, pool1.width);

    /* Conv layer 2: 4 channels -> 8 filters, 3x3 */
    Conv2DLayer conv2 = conv2d_create(8, 4, 3);
    Image out2 = conv2d_forward(&conv2, &pool1);
    image_relu(&out2);
    printf("After Conv2 (8 filters, 3x3) + ReLU: %dx%dx%d\n",
           out2.channels, out2.height, out2.width);

    /* Flatten */
    int flat_size = out2.height * out2.width * out2.channels;
    float *flat = image_flatten(&out2);
    printf("After Flatten: %d\n", flat_size);

    /* Show some feature values */
    printf("\nFeature map values (first 3 filters, first row):\n");
    for (int f = 0; f < 3 && f < out1.channels; f++) {
        printf("  Filter %d: [", f);
        for (int w = 0; w < out1.width && w < 6; w++) {
            printf("%.2f ", img_at(&out1, f, 0, w));
        }
        printf("]\n");
    }

    printf("\nTotal parameters:\n");
    printf("  Conv1: %d weights + %d biases = %d\n",
           conv1.n_filters * conv1.in_channels * conv1.kernel_h * conv1.kernel_w,
           conv1.n_filters,
           conv1.n_filters * conv1.in_channels * conv1.kernel_h * conv1.kernel_w + conv1.n_filters);
    printf("  Conv2: %d weights + %d biases = %d\n",
           conv2.n_filters * conv2.in_channels * conv2.kernel_h * conv2.kernel_w,
           conv2.n_filters,
           conv2.n_filters * conv2.in_channels * conv2.kernel_h * conv2.kernel_w + conv2.n_filters);

    /* Cleanup */
    free(flat);
    image_free(&input); image_free(&out1); image_free(&pool1); image_free(&out2);
    conv2d_free(&conv1); conv2d_free(&conv2);
}

/* =========================================================================
 * MAIN
 * =========================================================================
 */

int main(void) {
    printf("============================================================\n");
    printf("  FASE 6 - MODUL 2: CNN (Convolutional Neural Network)\n");
    printf("============================================================\n\n");

    demo_cnn_forward();

    printf("\n============================================================\n");
    printf("  MODUL 2 SELESAI\n");
    printf("============================================================\n");
    printf("Next: ../07-ml-libraries/01_onnx_inference.cpp\n");

    return 0;
}

/*
 * =============================================================================
 * EXERCISE
 * =============================================================================
 *
 * Exercise 1: Implement backpropagation untuk Conv2D layer:
 *             - Gradient terhadap kernel (weight gradient)
 *             - Gradient terhadap input (untuk chain rule ke layer sebelumnya)
 *             Full conv backprop melibatkan "full convolution" dengan
 *             rotated kernel.
 *
 * Exercise 2: Implement "same" padding untuk Conv2D sehingga output
 *             spatial dimensions = input spatial dimensions.
 *
 * Exercise 3: Implement average pooling selain max pooling.
 *             Kapan average pooling lebih baik dari max pooling?
 *
 * Exercise 4: Implement depthwise separable convolution:
 *             - Depthwise: satu filter per input channel
 *             - Pointwise: 1x1 convolution untuk combine channels
 *             Ini yang digunakan MobileNet dan sangat efisien.
 *
 * Exercise 5: Implement 1D convolution (Conv1D):
 *             Ini berguna untuk time series dan sinyal.
 *             Test pada synthetic sinusoidal signal untuk
 *             signal classification.
 *
 * =============================================================================
 * CHALLENGE: Build sebuah CNN lengkap yang bisa:
 *            1. Load gambar dari binary file (raw pixel data)
 *            2. Forward through: Conv -> ReLU -> Pool -> Conv -> Pool ->
 *               Flatten -> Dense -> Softmax
 *            3. Backward through semua layer
 *            4. Train pada synthetic image dataset
 *               (misal: vertical vs horizontal lines)
 *            5. Evaluate accuracy pada test set
 *
 *            Ini benar-benar mini deep learning framework!
 * =============================================================================
 */
