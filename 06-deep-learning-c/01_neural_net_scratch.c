/*
 * =============================================================================
 * FASE 6 — MODUL 1: NEURAL NETWORK DARI NOL DI C
 * =============================================================================
 *
 * 🎯 TUJUAN: Build neural network LENGKAP dari nol di C:
 *            forward pass, backpropagation, weight updates, training loop.
 *
 * 📋 DAFTAR ISI:
 *   Bagian 1: Activation Functions .................... [~baris 60]
 *   Bagian 2: Dense Layer ............................. [~baris 120]
 *   Bagian 3: Neural Network Architecture ............. [~baris 220]
 *   Bagian 4: Training Loop ........................... [~baris 280]
 *   Exercise & Challenge .............................. [~baris 380]
 *
 * ⏱️  ESTIMASI WAKTU: 90–120 menit
 *
 * 🧠 ANALOGI UTAMA:
 *   - Neuron        = "unit pemroses" yang menerima input, hitung weighted sum,
 *                     lalu aplikasikan activation function
 *   - Layer         = "lapisan" neuron yang bekerja paralel
 *   - Forward pass  = "menebak" → input → network → output
 *   - Backprop      = "belajar dari kesalahan" → hitung gradient dari loss
 *   - Weight update = "memperbaiki" → adjust weights untuk mengurangi loss
 *
 *   Analogi Teknik Elektro:
 *   - Neuron = op-amp dengan non-linear transfer function
 *   - Layer  = cascaded filter stages
 *   - Backprop = feedback control system (error → correction)
 *
 * 💡 SETELAH MODUL INI:
 *   Kamu akan BENAR-BENAR paham apa yang PyTorch/TensorFlow lakukan
 *   di balik layar.
 *
 * COMPILE:
 *   gcc -Wall -Wextra -std=c11 -O2 -o neural_net 01_neural_net_scratch.c -lm
 *   ./neural_net
 *
 * CHECK MEMORY:
 *   valgrind --leak-check=full ./neural_net
 *
 * =============================================================================
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <stdbool.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* =========================================================================
 * [Bagian 1 dari 4] ACTIVATION FUNCTIONS & THEIR DERIVATIVES
 * =========================================================================
 *
 * 🔄 BACKPROPAGATION MEMERLUKAN derivative dari setiap activation.
 *   Chain rule: dL/dx = dL/dy * dy/dx  dimana y = activation(x)
 *
 *   Activation    Forward              Backward
 *   ----------    -------              --------
 *   ReLU          max(0, x)            x > 0 ? 1 : 0
 *   Sigmoid       1/(1+e^-x)           f(x) * (1 - f(x))
 *   Tanh          tanh(x)              1 - tanh(x)^2
 *   Softmax       e^x_i / Σ e^x_j      (combined dengan CE loss)
 */

typedef enum {
    ACT_RELU,
    ACT_SIGMOID,
    ACT_TANH,
    ACT_SOFTMAX
} ActivationType;

/* ReLU: f(x) = max(0, x), f'(x) = x > 0 ? 1 : 0 */
float relu_forward(float x) { return x > 0 ? x : 0; }
float relu_backward(float x) { return x > 0 ? 1.0f : 0.0f; }

/* Sigmoid: f(x) = 1/(1+e^-x), f'(x) = f(x) * (1 - f(x)) */
float sigmoid_forward(float x) {
    if (x >= 0) return 1.0f / (1.0f + expf(-x));
    float ez = expf(x);
    return ez / (1.0f + ez);
}
float sigmoid_backward(float output) {
    return output * (1.0f - output);
}

/* Tanh: f'(x) = 1 - tanh(x)^2 */
float tanh_forward(float x) { return tanhf(x); }
float tanh_backward(float output) { return 1.0f - output * output; }

/* =========================================================================
 * [Bagian 2 dari 4] DENSE (FULLY CONNECTED) LAYER
 * =========================================================================
 *
 * 🔄 MODEL:
 *   y = W * x + b
 *
 *   Dimensions:
 *   - x: (input_size,)
 *   - W: (output_size, input_size)
 *   - b: (output_size,)
 *   - y: (output_size,)
 *
 *   Analogi: Dense layer = "panel kontrol".
 *   Setiap output neuron menerima input dari SEMUA input neuron,
 *   dengan weights yang berbeda.
 */

typedef struct {
    float *weights;
    float *biases;
    float *input;
    float *output;
    float *activated;
    float *grad_weights;
    float *grad_biases;
    float *grad_input;
    int input_size;
    int output_size;
    ActivationType activation;
} DenseLayer;

DenseLayer layer_create(int input_size, int output_size, ActivationType act) {
    DenseLayer l;
    l.input_size = input_size;
    l.output_size = output_size;
    l.activation = act;

    l.weights = (float *)malloc(output_size * input_size * sizeof(float));
    l.biases = (float *)calloc(output_size, sizeof(float));
    l.input = (float *)malloc(input_size * sizeof(float));
    l.output = (float *)malloc(output_size * sizeof(float));
    l.activated = (float *)malloc(output_size * sizeof(float));
    l.grad_weights = (float *)calloc(output_size * input_size, sizeof(float));
    l.grad_biases = (float *)calloc(output_size, sizeof(float));
    l.grad_input = (float *)malloc(input_size * sizeof(float));

    /* He initialization: w ~ N(0, sqrt(2/n_in)) */
    float scale = sqrtf(2.0f / input_size);
    for (int i = 0; i < output_size * input_size; i++) {
        float u1 = ((float)rand() + 1) / (RAND_MAX + 1.0f);
        float u2 = (float)rand() / RAND_MAX;
        l.weights[i] = scale * sqrtf(-2.0f * logf(u1)) * cosf(2.0f * M_PI * u2);
    }

    return l;
}

void layer_free(DenseLayer *l) {
    free(l->weights); free(l->biases);
    free(l->input); free(l->output); free(l->activated);
    free(l->grad_weights); free(l->grad_biases); free(l->grad_input);
}

/* Forward pass */
void layer_forward(DenseLayer *l, const float *input) {
    memcpy(l->input, input, l->input_size * sizeof(float));

    /* y = W * x + b */
    for (int i = 0; i < l->output_size; i++) {
        float sum = l->biases[i];
        for (int j = 0; j < l->input_size; j++) {
            sum += l->weights[i * l->input_size + j] * input[j];
        }
        l->output[i] = sum;
    }

    /* Apply activation */
    if (l->activation == ACT_SOFTMAX) {
        float max_val = l->output[0];
        for (int i = 1; i < l->output_size; i++)
            if (l->output[i] > max_val) max_val = l->output[i];

        float sum = 0.0f;
        for (int i = 0; i < l->output_size; i++) {
            l->activated[i] = expf(l->output[i] - max_val);
            sum += l->activated[i];
        }
        for (int i = 0; i < l->output_size; i++)
            l->activated[i] /= sum;
    } else {
        for (int i = 0; i < l->output_size; i++) {
            switch (l->activation) {
                case ACT_RELU:    l->activated[i] = relu_forward(l->output[i]); break;
                case ACT_SIGMOID: l->activated[i] = sigmoid_forward(l->output[i]); break;
                case ACT_TANH:    l->activated[i] = tanh_forward(l->output[i]); break;
                default:          l->activated[i] = l->output[i]; break;
            }
        }
    }
}

/* Backward pass */
void layer_backward(DenseLayer *l, const float *grad_output) {
    float *grad_pre_activation = (float *)malloc(l->output_size * sizeof(float));

    if (l->activation == ACT_SOFTMAX) {
        memcpy(grad_pre_activation, grad_output,
               l->output_size * sizeof(float));
    } else {
        for (int i = 0; i < l->output_size; i++) {
            float dact;
            switch (l->activation) {
                case ACT_RELU:    dact = relu_backward(l->output[i]); break;
                case ACT_SIGMOID: dact = sigmoid_backward(l->activated[i]); break;
                case ACT_TANH:    dact = tanh_backward(l->activated[i]); break;
                default:          dact = 1.0f; break;
            }
            grad_pre_activation[i] = grad_output[i] * dact;
        }
    }

    /* Gradient for weights: dL/dW = grad_pre_act * input^T */
    for (int i = 0; i < l->output_size; i++) {
        for (int j = 0; j < l->input_size; j++) {
            l->grad_weights[i * l->input_size + j] =
                grad_pre_activation[i] * l->input[j];
        }
        l->grad_biases[i] = grad_pre_activation[i];
    }

    /* Gradient for input: dL/dx = W^T * grad_pre_act */
    for (int j = 0; j < l->input_size; j++) {
        float sum = 0.0f;
        for (int i = 0; i < l->output_size; i++) {
            sum += l->weights[i * l->input_size + j] * grad_pre_activation[i];
        }
        l->grad_input[j] = sum;
    }

    free(grad_pre_activation);
}

/* =========================================================================
 * [Bagian 3 dari 4] NEURAL NETWORK ARCHITECTURE
 * =========================================================================
 *
 * 🔄 MULTI-LAYER NETWORK:
 *   Input → Layer 1 → Layer 2 → ... → Output
 *
 *   Forward:  propagasi input dari layer 1 ke output
 *   Backward: propagasi gradient dari output ke layer 1
 *   Update:   adjust weights berdasarkan gradient
 */

#define MAX_LAYERS 10

typedef struct {
    DenseLayer layers[MAX_LAYERS];
    int n_layers;
} NeuralNetwork;

NeuralNetwork nn_create(const int *layer_sizes, const ActivationType *activations,
                         int n_layers) {
    NeuralNetwork nn;
    nn.n_layers = n_layers;

    for (int i = 0; i < n_layers; i++) {
        nn.layers[i] = layer_create(layer_sizes[i], layer_sizes[i + 1],
                                     activations[i]);
    }

    return nn;
}

void nn_free(NeuralNetwork *nn) {
    for (int i = 0; i < nn->n_layers; i++) {
        layer_free(&nn->layers[i]);
    }
}

/* Forward pass through all layers */
const float *nn_forward(NeuralNetwork *nn, const float *input) {
    const float *current = input;
    for (int i = 0; i < nn->n_layers; i++) {
        layer_forward(&nn->layers[i], current);
        current = nn->layers[i].activated;
    }
    return nn->layers[nn->n_layers - 1].activated;
}

/* Cross-entropy loss */
float cross_entropy_loss(const float *probs, int true_label, int n_classes) {
    (void)n_classes;
    float p = probs[true_label];
    if (p < 1e-7f) p = 1e-7f;
    return -logf(p);
}

/* Softmax + Cross-entropy gradient (combined for numerical stability) */
void softmax_ce_gradient(float *grad, const float *probs, int true_label,
                          int n_classes) {
    for (int i = 0; i < n_classes; i++) {
        grad[i] = probs[i];
    }
    grad[true_label] -= 1.0f;
}

/* Backward pass through all layers */
void nn_backward(NeuralNetwork *nn, const float *grad_output) {
    const float *current_grad = grad_output;
    for (int i = nn->n_layers - 1; i >= 0; i--) {
        layer_backward(&nn->layers[i], current_grad);
        current_grad = nn->layers[i].grad_input;
    }
}

/* SGD update */
void nn_update_sgd(NeuralNetwork *nn, float learning_rate) {
    for (int l = 0; l < nn->n_layers; l++) {
        DenseLayer *layer = &nn->layers[l];
        int w_size = layer->output_size * layer->input_size;

        for (int i = 0; i < w_size; i++) {
            layer->weights[i] -= learning_rate * layer->grad_weights[i];
        }
        for (int i = 0; i < layer->output_size; i++) {
            layer->biases[i] -= learning_rate * layer->grad_biases[i];
        }
    }
}

/* =========================================================================
 * [Bagian 4 dari 4] TRAINING LOOP
 * =========================================================================
 */

void demo_training(void) {
    printf("╔════════════════════════════════════════════════════════════╗\n");
    printf("║  BAGIAN 4: Training Neural Network                       ║\n");
    printf("╚════════════════════════════════════════════════════════════╝\n\n");

    srand(42);

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 1: Generate XOR-like dataset
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("STEP 1 — Generate XOR-like dataset (non-linear):\n\n");

    int n_samples = 200;
    int n_features = 2;
    int n_classes = 2;
    float *X = (float *)malloc(n_samples * n_features * sizeof(float));
    int *y = (int *)malloc(n_samples * sizeof(int));

    for (int i = 0; i < n_samples; i++) {
        float x1 = (float)rand() / RAND_MAX * 2 - 1;
        float x2 = (float)rand() / RAND_MAX * 2 - 1;
        X[i * 2] = x1;
        X[i * 2 + 1] = x2;
        y[i] = (x1 * x2 < 0) ? 1 : 0;
    }
    printf("  %d samples, class 1 if x1*x2 < 0\n\n", n_samples);

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 2: Create network
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("STEP 2 — Network Architecture: 2 -> 16 (ReLU) -> 8 (ReLU) -> 2 (Softmax)\n\n");

    int sizes[] = {2, 16, 8, 2};
    ActivationType acts[] = {ACT_RELU, ACT_RELU, ACT_SOFTMAX};
    NeuralNetwork nn = nn_create(sizes, acts, 3);

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 3: Training loop
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("STEP 3 — Training (SGD, lr=0.01, 100 epochs):\n\n");

    int n_epochs = 100;
    float lr = 0.01f;
    float *grad = (float *)malloc(n_classes * sizeof(float));

    printf("  %-8s %-12s %-12s\n", "Epoch", "Loss", "Accuracy");
    printf("  %-8s %-12s %-12s\n", "-----", "----", "--------");

    for (int epoch = 0; epoch < n_epochs; epoch++) {
        float total_loss = 0.0f;
        int correct = 0;

        for (int i = 0; i < n_samples; i++) {
            /* Forward */
            const float *probs = nn_forward(&nn, &X[i * n_features]);

            /* Loss */
            total_loss += cross_entropy_loss(probs, y[i], n_classes);

            /* Accuracy */
            int pred = probs[0] > probs[1] ? 0 : 1;
            if (pred == y[i]) correct++;

            /* Backward */
            softmax_ce_gradient(grad, probs, y[i], n_classes);
            nn_backward(&nn, grad);

            /* Update */
            nn_update_sgd(&nn, lr);
        }

        if (epoch < 5 || epoch % 10 == 0 || epoch == n_epochs - 1) {
            printf("  %-8d %-12.4f %-12.1f%%\n",
                   epoch, total_loss / n_samples,
                   100.0f * correct / n_samples);
        }
    }

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 4: Test predictions
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("\nSTEP 4 — Test predictions:\n\n");

    float test[][2] = {
        {-0.8f, -0.8f}, {-0.8f, 0.8f}, {0.8f, -0.8f}, {0.8f, 0.8f},
        {0.0f, 0.0f}, {0.5f, 0.5f}, {-0.5f, 0.5f}
    };
    for (int i = 0; i < 7; i++) {
        const float *probs = nn_forward(&nn, test[i]);
        int pred = probs[0] > probs[1] ? 0 : 1;
        printf("  (%.1f, %.1f) -> class %d (prob=[%.2f, %.2f])\n",
               test[i][0], test[i][1], pred, probs[0], probs[1]);
    }

    printf("\n  💡 Key insight:\n");
    printf("     - XOR problem = non-linear → butuh hidden layer.\n");
    printf("     - Single layer (perceptron) TIDAK bisa solve XOR.\n");
    printf("     - Hidden layer memungkinkan non-linear decision boundary.\n\n");

    free(X); free(y); free(grad);
    nn_free(&nn);

    /* ═══════════════════════════════════════════════════════════════════════
     * 📌 SUMMARY
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("┌────────────────────────────────────────────────────────────┐\n");
    printf("│  📌 SUMMARY                                                │\n");
    printf("│  • Forward = hitung output layer demi layer.               │\n");
    printf("│  • Backward = propagasi gradient dengan chain rule.        │\n");
    printf("│  • SGD = update weights = w - lr * grad.                   │\n");
    printf("│  • Hidden layer = non-linear transformations.              │\n");
    printf("│  • Softmax + CE = output layer untuk classification.       │\n");
    printf("└────────────────────────────────────────────────────────────┘\n\n");

    /* ⚠️ COMMON PITFALLS */
    printf("⚠️  COMMON PITFALLS:\n");
    printf("   1. Initialize weights = 0 → semua neuron belajar hal yang sama.\n");
    printf("   2. Learning rate terlalu besar → loss NaN.\n");
    printf("   3. Lupa activation → network jadi linear (bisa diganti 1 layer).\n");
    printf("   4. Gradient check numerical vs analytical → pastikan match!\n\n");

    /* ⏸️ CHECKPOINT */
    printf("⏸️  CHECKPOINT: Accuracy harus > 90%% setelah 100 epochs.\n\n");
}

/* =========================================================================
 * MAIN
 * =========================================================================
 */

int main(void) {
    printf("╔════════════════════════════════════════════════════════════╗\n");
    printf("║                                                            ║\n");
    printf("║     FASE 6 — MODUL 1: Neural Network dari Nol             ║\n");
    printf("║                                                            ║\n");
    printf("╚════════════════════════════════════════════════════════════╝\n\n");

    demo_training();

    printf("╔════════════════════════════════════════════════════════════╗\n");
    printf("║  🎉 MODUL 1 SELESAI                                        ║\n");
    printf("╠════════════════════════════════════════════════════════════╣\n");
    printf("║  Next: 02_cnn.c                                            ║\n");
    printf("╚════════════════════════════════════════════════════════════╝\n");

    return 0;
}

/*
 * =============================================================================
 * 📝 EXERCISE
 * =============================================================================
 *
 * ⭐ Exercise 1 — MEDIUM:
 *     Implement batch training (mini-batch gradient descent):
 *       - Accumulate gradients over batch_size samples
 *       - Average gradients dan update sekali per batch
 *       - Compare convergence vs online learning (batch=1)
 *
 *     💡 HINT:
 *       - batch_size = 32.
 *       - Accumulate grad_weights += grad per sample.
 *       - Update: w -= lr * (grad_weights / batch_size).
 *       - Mini-batch = balance antara SGD dan batch GD.
 *
 * ⭐⭐ Exercise 2 — MEDIUM:
 *     Implement Adam optimizer:
 *       Tambahkan m (first moment), v (second moment), dan
 *       t (timestep) ke setiap layer. Implement bias correction.
 *
 *     💡 HINT:
 *       - m = beta1 * m + (1-beta1) * grad.
 *       - v = beta2 * v + (1-beta2) * grad^2.
 *       - m_hat = m / (1 - beta1^t).
 *       - v_hat = v / (1 - beta2^t).
 *       - update = lr * m_hat / (sqrt(v_hat) + eps).
 *
 * ⭐⭐⭐ Exercise 3 — HARD:
 *     Implement dropout regularization:
 *       - Selama training: randomly set neurons ke 0 dengan prob p
 *       - Selama inference: scale output dengan (1-p)
 *       - Compare training vs test accuracy dengan/tanpa dropout
 *
 *     💡 HINT:
 *       - Mask = array of 0/1, generate per forward pass.
 *       - During training: output *= mask / (1-p).
 *       - During inference: no mask, but scale by (1-p).
 *       - Dropout mencegah co-adaptation antar neuron.
 *
 * ⭐⭐⭐ Exercise 4 — HARD:
 *     Implement gradient clipping:
 *       Jika ||gradient|| > max_norm, scale down:
 *       grad = grad * max_norm / ||grad||
 *       Ini mencegah exploding gradients.
 *
 *     💡 HINT:
 *       - norm = sqrt(sum(grad^2)).
 *       - if norm > max_norm: grad *= max_norm / norm.
 *       - max_norm biasanya 1.0 atau 5.0.
 *       - Sangat penting untuk RNN/LSTM.
 *
 * ⭐⭐⭐ Exercise 5 — EXPERT:
 *     Implement numerical gradient checking:
 *       Perturb setiap weight, hitung finite difference gradient,
 *       bandingkan dengan backprop gradient.
 *       Ini HARUS dilakukan sebelum mempercayai backprop kamu.
 *
 *     💡 HINT:
 *       - epsilon = 1e-5.
 *       - f(x+eps) - f(x-eps) / (2*eps).
 *       - Relative error = |analytical - numerical| / (|analytical| + |numerical|).
 *       - Should be < 1e-7 untuk single precision.
 *
 * =============================================================================
 * 🏆 CHALLENGE (EXPERT):
 *     Buat mini deep learning framework:
 *       - Layer registry (bisa add berbagai jenis layer)
 *       - Multiple loss functions (MSE, BCE, CE)
 *       - Multiple optimizers (SGD, Momentum, Adam)
 *       - Model save/load ke binary file
 *       - Training history tracking
 *       - Validation during training
 *       Ini framework kamu sendiri - seperti PyTorch versi mini!
 *
 *     💡 HINT:
 *       - Gunakan function pointers untuk layer_forward/backward.
 *       - Registry = array of layer structs.
 *       - Optimizer = struct dengan state (m, v, t).
 *       - Save/load = fwrite/fread weights dan biases.
 * =============================================================================
 */
