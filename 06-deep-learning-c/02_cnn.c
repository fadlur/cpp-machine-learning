/*
 * =============================================================================
 * FASE 6 — MODUL 2: CONVOLUTIONAL NEURAL NETWORK (CNN) DI C
 * =============================================================================
 *
 * 🎯 TUJUAN: Memahami CNN untuk data spasial (gambar, sinyal, time series).
 *
 * 📋 DAFTAR ISI:
 *   Bagian 1: Convolution Operation ................... [~baris 60]
 *   Bagian 2: Max Pooling ............................. [~baris 180]
 *   Bagian 3: Flatten & Dense ......................... [~baris 220]
 *   Bagian 4: Full CNN Forward Pass ................... [~baris 260]
 *   Exercise & Challenge .............................. [~baris 340]
 *
 * ⏱️  ESTIMASI WAKTU: 60–90 menit
 *
 * 🧠 ANALOGI UTAMA:
 *   - Convolution = "menggeser template ke seluruh gambar"
 *   - Kernel/filter = "template/pola yang dicari"
 *   - Feature map = "peta kecocokan template"
 *   - Pooling = "downsampling / merangkum informasi"
 *   - Flatten = "meratakan peta fitur menjadi vektor"
 *
 *   Analogi Teknik Elektro:
 *   - Convolution di CNN = PERSIS convolution di signal processing!
 *   - Filter/kernel di CNN = FIR filter coefficients
 *   - Feature map = output sinyal setelah filtering
 *   - Pooling = downsampling
 *
 * 💡 KEY INSIGHT:
 *   CNN mengeksploitasi LOCAL PATTERNS.
 *   - Di gambar: edge, corner, texture
 *   - Di sinyal: frequency components, transients
 *
 * COMPILE:
 *   gcc -Wall -Wextra -std=c11 -O2 -o cnn 02_cnn.c -lm
 *   ./cnn
 *
 * CHECK MEMORY:
 *   valgrind --leak-check=full ./cnn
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
 * [Bagian 1 dari 4] CONVOLUTION OPERATION
 * =========================================================================
 *
 * 🔄 CONVOLUTION 2D pada image:
 *
 *   Input:     Kernel:     Output:
 *   [1 2 3]   [1 0]       [1*1+2*0+4*0+5*1] = [6 ...]
 *   [4 5 6]   [0 1]       [...]
 *   [7 8 9]
 *
 *   output[i][j] = Σ over (ki,kj) input[i+ki][j+kj] * kernel[ki][kj]
 *
 *   Analogi: Convolution = "menggeser stempel ke seluruh kertas".
 *   Setiap posisi stempel menghasilkan satu angka = seberapa cocok
 *   stempel dengan area kertas di posisi tersebut.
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
 *   - n_filters: jumlah filter (= output channels)
 *   - kernel_size: ukuran kernel (3x3, 5x5, dll)
 *   - Stride dan padding untuk simplicity = 1 dan 0
 */

typedef struct {
    float *kernels;
    float *biases;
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
    int out_h = input->height - l->kernel_h + 1;
    int out_w = input->width - l->kernel_w + 1;
    Image output = image_create(out_h, out_w, l->n_filters);

    for (int f = 0; f < l->n_filters; f++) {
        for (int oh = 0; oh < out_h; oh++) {
            for (int ow = 0; ow < out_w; ow++) {
                float sum = l->biases[f];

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
 * [Bagian 2 dari 4] MAX POOLING
 * =========================================================================
 *
 * 🔄 POOLING = downsampling. Reduce spatial dimensions.
 *   Max pool 2x2: dari setiap 2x2 region, ambil nilai terbesar.
 *
 *   Analogi: Pooling = "merangkum informasi".
 *   Seperti survei: tanya 4 orang, ambil jawaban paling ekstrem.
 *   Ini mengurangi noise dan membuat model lebih robust.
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
 * [Bagian 3 dari 4] FLATTEN & DENSE
 * =========================================================================
 *
 * 🔄 FLATTEN = Convert image ke vector untuk dense layer.
 *   DENSE = Fully connected layer (seperti neural network biasa).
 */

float *image_flatten(const Image *img) {
    int total = img->height * img->width * img->channels;
    float *flat = (float *)malloc(total * sizeof(float));
    memcpy(flat, img->data, total * sizeof(float));
    return flat;
}

/* =========================================================================
 * [Bagian 4 dari 4] FULL CNN FORWARD PASS (LeNet-like)
 * =========================================================================
 *
 * 🔄 ARSITEKTUR:
 *   Input (1, 8, 8) -> Conv(4, 3x3) -> ReLU -> Pool(2x2)
 *                    -> Conv(8, 3x3) -> ReLU -> Flatten -> Dense -> Softmax
 */

void demo_cnn_forward(void) {
    printf("╔════════════════════════════════════════════════════════════╗\n");
    printf("║  BAGIAN 4: Full CNN Forward Pass (LeNet-like)            ║\n");
    printf("╚════════════════════════════════════════════════════════════╝\n\n");

    srand(42);

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 1: Create input image
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("STEP 1 — Create 8x8 grayscale input image:\n\n");

    Image input = image_create(8, 8, 1);
    for (int h = 0; h < 8; h++) {
        for (int w = 0; w < 8; w++) {
            /* Simple pattern: top-left bright, bottom-right dark */
            img_set(&input, 0, h, w, 1.0f - (h + w) / 14.0f);
        }
    }
    printf("  Input: %dx%dx%d\n\n", input.channels, input.height, input.width);

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 2: Conv layer 1
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("STEP 2 — Conv Layer 1 (1 -> 4 filters, 3x3) + ReLU:\n\n");

    Conv2DLayer conv1 = conv2d_create(4, 1, 3);
    Image out1 = conv2d_forward(&conv1, &input);
    image_relu(&out1);
    printf("  Output: %dx%dx%d\n\n", out1.channels, out1.height, out1.width);

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 3: Max pooling
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("STEP 3 — Max Pooling 2x2:\n\n");

    Image pool1 = max_pool_2d(&out1);
    printf("  Output: %dx%dx%d\n\n", pool1.channels, pool1.height, pool1.width);

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 4: Conv layer 2
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("STEP 4 — Conv Layer 2 (4 -> 8 filters, 3x3) + ReLU:\n\n");

    Conv2DLayer conv2 = conv2d_create(8, 4, 3);
    Image out2 = conv2d_forward(&conv2, &pool1);
    image_relu(&out2);
    printf("  Output: %dx%dx%d\n\n", out2.channels, out2.height, out2.width);

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 5: Flatten
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("STEP 5 — Flatten:\n\n");

    int flat_size = out2.height * out2.width * out2.channels;
    float *flat = image_flatten(&out2);
    printf("  Flattened size: %d\n\n", flat_size);

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 6: Feature values
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("STEP 6 — Feature map values (first 3 filters, first row):\n\n");

    for (int f = 0; f < 3 && f < out1.channels; f++) {
        printf("  Filter %d: [", f);
        for (int w = 0; w < out1.width && w < 6; w++) {
            printf("%.2f ", img_at(&out1, f, 0, w));
        }
        printf("]\n");
    }

    printf("\n  Total parameters:\n");
    printf("    Conv1: %d weights + %d biases = %d\n",
           conv1.n_filters * conv1.in_channels * conv1.kernel_h * conv1.kernel_w,
           conv1.n_filters,
           conv1.n_filters * conv1.in_channels * conv1.kernel_h * conv1.kernel_w + conv1.n_filters);
    printf("    Conv2: %d weights + %d biases = %d\n",
           conv2.n_filters * conv2.in_channels * conv2.kernel_h * conv2.kernel_w,
           conv2.n_filters,
           conv2.n_filters * conv2.in_channels * conv2.kernel_h * conv2.kernel_w + conv2.n_filters);

    printf("\n  💡 Key insight:\n");
    printf("     - Conv layers mengekstrak fitur lokal (edges, textures).\n");
    printf("     - Pooling mengurangi dimensi spasial.\n");
    printf("     - Flatten + Dense = klasifikasi akhir.\n\n");

    /* Cleanup */
    free(flat);
    image_free(&input); image_free(&out1); image_free(&pool1); image_free(&out2);
    conv2d_free(&conv1); conv2d_free(&conv2);

    /* ═══════════════════════════════════════════════════════════════════════
     * 📌 SUMMARY
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("┌────────────────────────────────────────────────────────────┐\n");
    printf("│  📌 SUMMARY                                                │\n");
    printf("│  • Conv2D = menggeser kernel ke seluruh gambar.            │\n");
    printf("│  • Feature map = seberapa cocok kernel di setiap posisi.   │\n");
    printf("│  • ReLU = non-linear activation.                           │\n");
    printf("│  • MaxPool = downsampling, ambil nilai maksimum.           │\n");
    printf("│  • Flatten = ubah peta fitur menjadi vektor.               │\n");
    printf("└────────────────────────────────────────────────────────────┘\n\n");

    /* ⚠️ COMMON PITFALLS */
    printf("⚠️  COMMON PITFALLS:\n");
    printf("   1. Kernel size terlalu besar → parameter banyak, overfit.\n");
    printf("   2. Lupa ReLU → network jadi linear.\n");
    printf("   3. Padding salah → spatial dimensions tidak sesuai.\n\n");

    /* ⏸️ CHECKPOINT */
    printf("⏸️  CHECKPOINT: Output dims harus berkurang setelah conv+pool.\n\n");
}

/* =========================================================================
 * MAIN
 * =========================================================================
 */

int main(void) {
    printf("╔════════════════════════════════════════════════════════════╗\n");
    printf("║                                                            ║\n");
    printf("║     FASE 6 — MODUL 2: CNN (Convolutional Neural Network)  ║\n");
    printf("║                                                            ║\n");
    printf("╚════════════════════════════════════════════════════════════╝\n\n");

    demo_cnn_forward();

    printf("╔════════════════════════════════════════════════════════════╗\n");
    printf("║  🎉 MODUL 2 SELESAI                                        ║\n");
    printf("╠════════════════════════════════════════════════════════════╣\n");
    printf("║  Next: ../07-ml-libraries/01_onnx_inference.cpp            ║\n");
    printf("╚════════════════════════════════════════════════════════════╝\n");

    return 0;
}

/*
 * =============================================================================
 * 📝 EXERCISE
 * =============================================================================
 *
 * ⭐ Exercise 1 — HARD:
 *     Implement backpropagation untuk Conv2D layer:
 *       - Gradient terhadap kernel (weight gradient)
 *       - Gradient terhadap input (untuk chain rule ke layer sebelumnya)
 *       Full conv backprop melibatkan 'full convolution' dengan rotated kernel.
 *
 *     💡 HINT:
 *       - Rotate kernel 180 derajat.
 *       - Full convolution (dengan padding) untuk grad_input.
 *       - Valid convolution untuk grad_kernel.
 *       - Ini rumit tapi fundamental untuk understanding CNN.
 *
 * ⭐⭐ Exercise 2 — MEDIUM:
 *     Implement 'same' padding untuk Conv2D sehingga output
 *     spatial dimensions = input spatial dimensions.
 *
 *     💡 HINT:
 *       - padding = (kernel_size - 1) / 2.
 *       - Pad input dengan zeros di sekeliling.
 *       - Output size = input size (untuk stride=1).
 *
 * ⭐⭐ Exercise 3 — EASY:
 *     Implement average pooling selain max pooling.
 *     Kapan average pooling lebih baik dari max pooling?
 *
 *     💡 HINT:
 *       - Average pool = mean dari setiap region.
 *       - Max pool = paling robust terhadap noise.
 *       - Average pool = lebih smooth, cocok untuk feature maps yang dense.
 *
 * ⭐⭐⭐ Exercise 4 — HARD:
 *     Implement depthwise separable convolution:
 *       - Depthwise: satu filter per input channel
 *       - Pointwise: 1x1 convolution untuk combine channels
 *       Ini yang digunakan MobileNet dan sangat efisien.
 *
 *     💡 HINT:
 *       - Depthwise: apply 1 kernel per channel (no cross-channel mixing).
 *       - Pointwise: 1x1 conv dengan n_filters output channels.
 *       - Parameters jauh lebih sedikit dari standard conv.
 *       - MobileNet menggunakan ini untuk edge devices.
 *
 * ⭐⭐⭐ Exercise 5 — MEDIUM:
 *     Implement 1D convolution (Conv1D):
 *       Ini berguna untuk time series dan sinyal.
 *       Test pada synthetic sinusoidal signal untuk signal classification.
 *
 *     💡 HINT:
 *       - Conv1D = Conv2D dengan height = 1.
 *       - Kernel size = panjang window (misal 7).
 *       - Output = sequence dengan panjang yang sama (dengan padding).
 *       - Cocok untuk ECG, audio, accelerometer data.
 *
 * =============================================================================
 * 🏆 CHALLENGE (EXPERT):
 *     Build sebuah CNN lengkap yang bisa:
 *       1. Load gambar dari binary file (raw pixel data)
 *       2. Forward through: Conv -> ReLU -> Pool -> Conv -> Pool ->
 *          Flatten -> Dense -> Softmax
 *       3. Backward through semua layer
 *       4. Train pada synthetic image dataset
 *          (misal: vertical vs horizontal lines)
 *       5. Evaluate accuracy pada test set
 *
 *     💡 HINT:
 *       - Generate synthetic data: random vertical/horizontal lines.
 *       - Label: 0 = vertical, 1 = horizontal.
 *       - Architecture: 1x16x16 -> Conv(8,3x3) -> ReLU -> Pool(2x2) ->
 *         Conv(16,3x3) -> ReLU -> Pool(2x2) -> Flatten -> Dense(32) ->
 *         ReLU -> Dense(2) -> Softmax.
 *       - Ini benar-benar mini deep learning framework!
 * =============================================================================
 */
