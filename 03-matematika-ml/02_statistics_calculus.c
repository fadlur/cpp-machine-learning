/*
 * =============================================================================
 * FASE 3 — MODUL 2: STATISTIK & KALKULUS NUMERIK UNTUK ML
 * =============================================================================
 *
 * ML pada dasarnya adalah STATISTIK + OPTIMISASI.
 * - Statistik: memahami data, distribusi, uncertainty
 * - Kalkulus: gradient, optimisasi, backpropagation
 *
 * Di Python:
 *   loss.backward()  # Magic! Tapi apa sebenarnya yang terjadi?
 *
 * Di C, kamu TAHU:
 *   // Menghitung turunan parsial secara eksplisit
 *   // dL/dw = (2/n) * sum(x * (w*x + b - y))
 *
 * COMPILE:
 * gcc -Wall -Wextra -std=c11 -O2 -o stats 02_statistics_calculus.c -lm
 *
 * =============================================================================
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>
#include <time.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* =========================================================================
 * BAGIAN 1: Descriptive Statistics
 * =========================================================================
 */

typedef struct {
    double mean;
    double variance;
    double std;
    double min;
    double max;
    double median;
} Stats;

/* Welford's online algorithm untuk menghitung mean dan variance
 * dalam satu pass tanpa overflow issues.
 *
 * Ini jauh lebih numerically stable dari:
 *   mean = sum(x) / n
 *   var = sum(x^2)/n - mean^2  <- catastrophic cancellation! */
Stats compute_stats(const double *data, int n) {
    Stats s = {0};
    if (n == 0) return s;

    /* Welford's algorithm */
    double M = 0.0;  /* Running mean */
    double S = 0.0;  /* Running sum of squared differences */
    s.min = data[0];
    s.max = data[0];

    for (int i = 0; i < n; i++) {
        double old_M = M;
        M += (data[i] - M) / (i + 1);         /* Update mean */
        S += (data[i] - M) * (data[i] - old_M); /* Update variance */

        if (data[i] < s.min) s.min = data[i];
        if (data[i] > s.max) s.max = data[i];
    }

    s.mean = M;
    s.variance = S / n;  /* Population variance */
    s.std = sqrt(s.variance);

    /* Median (sort needed - simple insertion sort for small n) */
    double *sorted = (double *)malloc(n * sizeof(double));
    memcpy(sorted, data, n * sizeof(double));
    for (int i = 1; i < n; i++) {
        double key = sorted[i];
        int j = i - 1;
        while (j >= 0 && sorted[j] > key) {
            sorted[j + 1] = sorted[j];
            j--;
        }
        sorted[j + 1] = key;
    }
    s.median = (n % 2 == 0) ?
        (sorted[n/2 - 1] + sorted[n/2]) / 2.0 :
        sorted[n/2];
    free(sorted);

    return s;
}

void demo_statistics(void) {
    printf("=== BAGIAN 1: Descriptive Statistics ===\n\n");

    /* Simulasi sensor data (misal accelerometer) */
    double sensor_data[] = {
        2.3, 2.5, 2.1, 2.4, 2.3, 2.6, 2.2, 2.5, 2.3, 2.4,
        2.7, 2.1, 2.5, 2.3, 2.4, 2.6, 2.2, 15.0, 2.3, 2.4
    };
    /* Perhatikan: 15.0 adalah outlier! (misal spike/noise di sensor) */
    int n = 20;

    Stats s = compute_stats(sensor_data, n);

    printf("Sensor data statistics (n=%d):\n", n);
    printf("  Mean:     %.4f\n", s.mean);
    printf("  Median:   %.4f  (lebih robust terhadap outlier!)\n", s.median);
    printf("  Std:      %.4f\n", s.std);
    printf("  Variance: %.4f\n", s.variance);
    printf("  Min:      %.4f\n", s.min);
    printf("  Max:      %.4f  <- outlier!\n", s.max);

    printf("\nLesson: Mean terpengaruh outlier, median tidak.\n");
    printf("Di ML, selalu cek data kamu untuk outliers sebelum training.\n\n");
}

/* =========================================================================
 * BAGIAN 2: Probability Distributions
 * =========================================================================
 * Di ML, data diasumsikan datang dari distribusi tertentu.
 * Memahami distribusi = memahami data kamu.
 */

/* Gaussian PDF */
double gaussian_pdf(double x, double mean, double std) {
    double z = (x - mean) / std;
    return exp(-0.5 * z * z) / (std * sqrt(2.0 * M_PI));
}

/* Log probability - SELALU gunakan log space untuk probability! */
double gaussian_log_pdf(double x, double mean, double std) {
    double z = (x - mean) / std;
    return -0.5 * z * z - log(std) - 0.5 * log(2.0 * M_PI);
}

/* Box-Muller transform: generate normal random */
void random_normal(double *output, int n, double mean, double std) {
    for (int i = 0; i < n - 1; i += 2) {
        double u1 = (double)(rand() + 1) / (RAND_MAX + 1.0);
        double u2 = (double)rand() / RAND_MAX;
        double z0 = sqrt(-2.0 * log(u1)) * cos(2.0 * M_PI * u2);
        double z1 = sqrt(-2.0 * log(u1)) * sin(2.0 * M_PI * u2);
        output[i] = mean + std * z0;
        if (i + 1 < n) output[i + 1] = mean + std * z1;
    }
    if (n % 2 != 0) {
        double u1 = (double)(rand() + 1) / (RAND_MAX + 1.0);
        double u2 = (double)rand() / RAND_MAX;
        output[n - 1] = mean + std * sqrt(-2.0 * log(u1)) * cos(2.0 * M_PI * u2);
    }
}

void demo_distributions(void) {
    printf("=== BAGIAN 2: Probability Distributions ===\n\n");

    /* Gaussian distribution */
    printf("Gaussian PDF (mean=0, std=1):\n");
    for (double x = -3; x <= 3; x += 0.5) {
        double p = gaussian_pdf(x, 0, 1);
        int bar = (int)(p * 60);
        printf("  x=%5.1f: p=%.4f  ", x, p);
        for (int i = 0; i < bar; i++) printf("#");
        printf("\n");
    }

    /* Log probability demo */
    printf("\n--- Mengapa Log Probability? ---\n");
    double p1 = 0.001;
    double p2 = 0.002;
    double p3 = 0.0005;

    printf("Regular: P1*P2*P3 = %.20f (underflow risk!)\n", p1 * p2 * p3);
    printf("Log:     log(P1)+log(P2)+log(P3) = %.4f (safe!)\n",
           log(p1) + log(p2) + log(p3));
    printf("Back:    exp(log_sum) = %.20f (identical result)\n\n",
           exp(log(p1) + log(p2) + log(p3)));

    /* Generate samples dan verify */
    printf("--- Verify: Generated Normal Distribution ---\n");
    int n = 10000;
    double *samples = (double *)malloc(n * sizeof(double));
    srand(42);
    random_normal(samples, n, 0.0, 1.0);

    Stats s = compute_stats(samples, n);
    printf("Generated %d samples from N(0,1):\n", n);
    printf("  Mean: %.4f (expected: 0.0)\n", s.mean);
    printf("  Std:  %.4f (expected: 1.0)\n\n", s.std);

    free(samples);
}

/* =========================================================================
 * BAGIAN 3: Numerical Differentiation
 * =========================================================================
 * Derivative = rate of change = gradient.
 * Gradient descent memerlukan gradient dari loss function.
 *
 * Di PyTorch: loss.backward() menghitung semua gradient otomatis.
 * Di sini, kita hitung manual DAN dengan finite differences.
 *
 * Analogi Teknik Elektro:
 * - Derivative = kecepatan perubahan sinyal = slew rate
 * - Gradient = sinyal error di control loop
 */

typedef double (*math_fn)(double);

/* Central difference: f'(x) ≈ (f(x+h) - f(x-h)) / (2h) */
double numerical_derivative(math_fn f, double x, double h) {
    return (f(x + h) - f(x - h)) / (2.0 * h);
}

/* Second derivative: f''(x) ≈ (f(x+h) - 2f(x) + f(x-h)) / h^2 */
double numerical_second_derivative(math_fn f, double x, double h) {
    return (f(x + h) - 2.0 * f(x) + f(x - h)) / (h * h);
}

/* Test functions */
double square(double x) { return x * x; }
double cube(double x) { return x * x * x; }
double sigmoid_func(double x) { return 1.0 / (1.0 + exp(-x)); }

void demo_derivatives(void) {
    printf("=== BAGIAN 3: Numerical Differentiation ===\n\n");

    double h = 1e-7;  /* Step size */

    printf("--- f(x) = x^2, f'(x) = 2x ---\n");
    for (double x = -2; x <= 2; x += 1.0) {
        double numerical = numerical_derivative(square, x, h);
        double exact = 2.0 * x;
        printf("  x=%.1f: numerical=%.6f, exact=%.6f, error=%.2e\n",
               x, numerical, exact, fabs(numerical - exact));
    }

    printf("\n--- f(x) = x^3, f'(x) = 3x^2 ---\n");
    for (double x = -2; x <= 2; x += 1.0) {
        double numerical = numerical_derivative(cube, x, h);
        double exact = 3.0 * x * x;
        printf("  x=%.1f: numerical=%.6f, exact=%.6f, error=%.2e\n",
               x, numerical, exact, fabs(numerical - exact));
    }

    printf("\n--- sigmoid'(x) = sigmoid(x) * (1 - sigmoid(x)) ---\n");
    for (double x = -3; x <= 3; x += 1.0) {
        double numerical = numerical_derivative(sigmoid_func, x, h);
        double s = sigmoid_func(x);
        double exact = s * (1.0 - s);
        printf("  x=%.1f: numerical=%.6f, exact=%.6f, error=%.2e\n",
               x, numerical, exact, fabs(numerical - exact));
    }

    printf("\nNumerical differentiation berguna untuk:\n");
    printf("  1. Gradient checking (verify backprop implementation)\n");
    printf("  2. Debugging (ketika analytic gradient berbeda)\n");
    printf("  3. Quick prototyping sebelum derive analytical gradient\n\n");
}

/* =========================================================================
 * BAGIAN 4: Gradient Descent dari Nol
 * =========================================================================
 * Gradient Descent = inti dari training ML.
 *
 * w = w - learning_rate * dL/dw
 *
 * Analogi Control Theory:
 * - Gradient descent = proportional controller
 * - Learning rate = gain
 * - Loss = error signal
 * - Weights = control output
 */

/* Loss function: MSE(w) = (1/n) * sum((w*x - y)^2) */
/* untuk simple linear y = w * x */

typedef struct {
    double *losses;
    int n_iterations;
    double final_w;
    double final_b;
} GDResult;

GDResult gradient_descent_1d(const double *x, const double *y, int n,
                              double lr, int max_iter) {
    double w = 0.1;   /* weight */
    double b = 0.0;   /* bias */

    GDResult result;
    result.losses = (double *)malloc(max_iter * sizeof(double));

    for (int iter = 0; iter < max_iter; iter++) {
        /* Forward pass: compute predictions and loss */
        double loss = 0.0;
        double dw = 0.0;
        double db = 0.0;

        for (int i = 0; i < n; i++) {
            double pred = w * x[i] + b;
            double error = pred - y[i];

            loss += error * error;

            /* Gradients (chain rule) */
            dw += 2.0 * error * x[i];  /* dL/dw = 2 * (pred - y) * x */
            db += 2.0 * error;          /* dL/db = 2 * (pred - y) */
        }

        loss /= n;      /* Mean */
        dw /= n;
        db /= n;

        result.losses[iter] = loss;

        /* Update step */
        w -= lr * dw;
        b -= lr * db;

        if (iter < 5 || iter % 100 == 0 || iter == max_iter - 1) {
            printf("  Iter %4d: loss=%.6f, w=%.4f, b=%.4f, dw=%.6f, db=%.6f\n",
                   iter, loss, w, b, dw, db);
        }
    }

    result.n_iterations = max_iter;
    result.final_w = w;
    result.final_b = b;
    return result;
}

void demo_gradient_descent(void) {
    printf("=== BAGIAN 4: Gradient Descent ===\n\n");

    /* Generate data: y = 3x + 2 + noise */
    int n = 50;
    double *x = (double *)malloc(n * sizeof(double));
    double *y = (double *)malloc(n * sizeof(double));

    srand(42);
    for (int i = 0; i < n; i++) {
        x[i] = (double)i / n * 10.0;  /* 0 to 10 */
        y[i] = 3.0 * x[i] + 2.0 + ((double)rand() / RAND_MAX - 0.5) * 2.0;
    }

    printf("True: y = 3.0 * x + 2.0\n");
    printf("Running gradient descent (lr=0.001, 500 iterations):\n\n");

    GDResult result = gradient_descent_1d(x, y, n, 0.001, 500);

    printf("\nResult: y = %.4f * x + %.4f\n", result.final_w, result.final_b);
    printf("True:   y = 3.0000 * x + 2.0000\n\n");

    /* Demonstrasi learning rate yang terlalu besar */
    printf("--- Efek Learning Rate ---\n");
    double learning_rates[] = {0.0001, 0.001, 0.01};
    for (int lr_idx = 0; lr_idx < 3; lr_idx++) {
        double lr = learning_rates[lr_idx];
        double w = 0.1, b_val = 0.0;
        int diverged = 0;

        for (int iter = 0; iter < 1000; iter++) {
            double dw = 0.0, db = 0.0;
            for (int i = 0; i < n; i++) {
                double error = w * x[i] + b_val - y[i];
                dw += 2.0 * error * x[i] / n;
                db += 2.0 * error / n;
            }
            w -= lr * dw;
            b_val -= lr * db;

            if (isnan(w) || isinf(w)) {
                diverged = 1;
                break;
            }
        }

        printf("  lr=%.4f: w=%.4f, b=%.4f %s\n",
               lr, w, b_val, diverged ? "(DIVERGED!)" : "");
    }

    printf("\nTerlalu kecil = lambat convergence.\n");
    printf("Terlalu besar = diverge (NaN/Inf).\n");
    printf("Optimal = experiment! (atau pakai adaptive lr seperti Adam)\n\n");

    free(x);
    free(y);
    free(result.losses);
}

/* =========================================================================
 * BAGIAN 5: Softmax & Cross-Entropy (Multi-class Classification)
 * =========================================================================
 * Softmax: mengubah raw scores (logits) menjadi probabilitas
 * Cross-entropy: loss function untuk classification
 *
 * Ini adalah combo yang digunakan di SEMUA classifier:
 * - Logistic regression
 * - Neural network classification
 * - Transformer output layer
 */

/* Numerically stable softmax */
void softmax(const double *logits, double *probs, int n) {
    /* Trick: kurangi max untuk numerical stability */
    double max_val = logits[0];
    for (int i = 1; i < n; i++) {
        if (logits[i] > max_val) max_val = logits[i];
    }

    double sum = 0.0;
    for (int i = 0; i < n; i++) {
        probs[i] = exp(logits[i] - max_val);
        sum += probs[i];
    }
    for (int i = 0; i < n; i++) {
        probs[i] /= sum;
    }
}

/* Cross-entropy loss */
double cross_entropy(const double *probs, int true_label, int n_classes) {
    (void)n_classes;
    /* Clip untuk hindari log(0) */
    double p = probs[true_label];
    if (p < 1e-15) p = 1e-15;
    return -log(p);
}

void demo_softmax_cross_entropy(void) {
    printf("=== BAGIAN 5: Softmax & Cross-Entropy ===\n\n");

    /* Simulasi output layer neural network */
    /* 3 classes: cat, dog, bird */
    double logits[] = {2.0, 1.0, 0.5};
    double probs[3];
    int n_classes = 3;
    const char *classes[] = {"cat", "dog", "bird"};

    softmax(logits, probs, n_classes);

    printf("Logits -> Probabilities (softmax):\n");
    for (int i = 0; i < n_classes; i++) {
        printf("  %-5s: logit=%5.2f -> prob=%.4f (%.1f%%)\n",
               classes[i], logits[i], probs[i], probs[i] * 100);
    }

    printf("\nCross-entropy loss:\n");
    for (int true_label = 0; true_label < n_classes; true_label++) {
        double loss = cross_entropy(probs, true_label, n_classes);
        printf("  True=%s: loss=%.4f %s\n",
               classes[true_label], loss,
               true_label == 0 ? "(confident & correct -> low loss)" :
               "(confident & WRONG -> high loss!)");
    }

    printf("\n--- Softmax numerical stability demo ---\n");
    double big_logits[] = {1000.0, 1000.1, 999.9};
    double big_probs[3];

    /* Tanpa stability trick, exp(1000) = infinity! */
    softmax(big_logits, big_probs, 3);
    printf("Big logits [1000.0, 1000.1, 999.9]:\n");
    for (int i = 0; i < 3; i++) {
        printf("  prob[%d] = %.4f (should be ~0.33)\n", i, big_probs[i]);
    }
    printf("Stability trick (subtract max) mencegah overflow!\n\n");
}

/* =========================================================================
 * MAIN
 * =========================================================================
 */

int main(void) {
    printf("============================================================\n");
    printf("  FASE 3 - MODUL 2: Statistik & Kalkulus Numerik\n");
    printf("============================================================\n\n");

    srand(42);

    demo_statistics();
    demo_distributions();
    demo_derivatives();
    demo_gradient_descent();
    demo_softmax_cross_entropy();

    printf("============================================================\n");
    printf("  MODUL 2 SELESAI\n");
    printf("============================================================\n");
    printf("Next: ../04-ml-dari-nol/01_linear_regression.c\n");

    return 0;
}

/*
 * =============================================================================
 * EXERCISE
 * =============================================================================
 *
 * Exercise 1: Implement gradient descent untuk polynomial regression
 *             y = w0 + w1*x + w2*x^2 + w3*x^3.
 *             Hitung semua partial derivatives manually.
 *
 * Exercise 2: Implement gradient descent with momentum:
 *             v = beta * v + (1-beta) * gradient
 *             w = w - lr * v
 *             Bandingkan konvergensi dengan vanilla GD.
 *
 * Exercise 3: Implement Adam optimizer dari nol:
 *             m = beta1 * m + (1-beta1) * g
 *             v = beta2 * v + (1-beta2) * g^2
 *             m_hat = m / (1 - beta1^t)
 *             v_hat = v / (1 - beta2^t)
 *             w = w - lr * m_hat / (sqrt(v_hat) + epsilon)
 *
 * Exercise 4: Implement numerical gradient checking:
 *             Hitung gradient dengan finite difference, bandingkan
 *             dengan analytical gradient. Jika perbedaan > 1e-5,
 *             print warning. Ini KRUSIAL untuk debugging backprop.
 *
 * =============================================================================
 * CHALLENGE: Implement mini-batch gradient descent:
 *            - Shuffle dataset setiap epoch
 *            - Process dalam batches of size B
 *            - Implement learning rate scheduling:
 *              a. Step decay
 *              b. Cosine annealing
 *              c. Warm-up + decay
 *            Bandingkan ketiga scheduler pada dataset sintetik.
 * =============================================================================
 */
