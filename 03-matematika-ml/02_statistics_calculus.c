/*
 * =============================================================================
 * FASE 3 — MODUL 2: STATISTIK & KALKULUS NUMERIK UNTUK ML
 * =============================================================================
 *
 * 🎯 TUJUAN: Memahami statistik deskriptif, distribusi probabilitas,
 *            dan kalkulus numerik — fondasi dari semua algoritma ML.
 *
 * 📋 DAFTAR ISI:
 *   Bagian 1: Descriptive Statistics ................... [~baris 70]
 *   Bagian 2: Probability Distributions ................ [~baris 180]
 *   Bagian 3: Numerical Differentiation ................ [~baris 300]
 *   Bagian 4: Gradient Descent dari Nol ................ [~baris 390]
 *   Bagian 5: Softmax & Cross-Entropy .................. [~baris 520]
 *   Exercise & Challenge ............................... [~baris 630]
 *
 * ⏱️  ESTIMASI WAKTU: 90–120 menit
 *
 * 🧠 ANALOGI UTAMA:
 *   - Mean       = "pusat massa" data
 *   - Variance   = seberapa "menyebar" data dari pusat
 *   - Gaussian   = bentuk lonceng yang sering muncul di alam
 *   - Derivative = kecepatan perubahan (slew rate di sinyal)
 *   - Gradient   = arah menurun yang paling curam di lereng (loss landscape)
 *   - Softmax    = "normalisasi" skor jadi probabilitas (persentase)
 *
 *   Analogi Teknik Elektro:
 *   - Mean & variance = DC offset dan noise power dari sinyal
 *   - Derivative      = slew rate / rate of change
 *   - Gradient        = error signal di control loop (PID controller)
 *
 *   Analogi Backend:
 *   - Descriptive stats = monitoring metrics (p50, p95, p99)
 *   - Gradient descent  = auto-tuning parameter berdasarkan error rate
 *
 * 🎯 KENAPA PENTING UNTUK ML?
 *   - Statistik: memahami data, detect outliers, normalize features
 *   - Kalkulus: gradient descent, backpropagation, optimization
 *   - Di Python: loss.backward() → di sini kita hitung manual!
 *
 * COMPILE:
 *   gcc -Wall -Wextra -std=c11 -O2 -o stats 02_statistics_calculus.c -lm
 *   ./stats
 *
 * CHECK MEMORY:
 *   valgrind --leak-check=full ./stats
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
 * [Bagian 1 dari 5] DESCRIPTIVE STATISTICS
 * =========================================================================
 * Statistik deskriptif = ringkasan data dalam beberapa angka.
 *
 * 🔄 CARA KERJA WELFORD'S ALGORITHM:
 *   Algoritma online untuk hitung mean dan variance dalam SATU pass.
 *   Lebih numerically stable dari rumus biasa:
 *     var = E[x²] - (E[x])²  ← bisa catastrophic cancellation!
 *
 *   Welford update:
 *     M_new = M_old + (x - M_old) / n
 *     S_new = S_old + (x - M_new) * (x - M_old)
 *     var   = S / n
 *
 *   Analogi: Kamu menghitung rata-rata nilai ujian.
 *   Cara naive: jumlahkan semua, lalu bagi. Tapi kalau ada 1 juta siswa,
 *   jumlah bisa overflow!
 *   Welford: update rata-rata satu per satu — tidak perlu jumlah besar.
 */

typedef struct {
    double mean;
    double variance;
    double std;
    double min;
    double max;
    double median;
} Stats;

/* Welford's online algorithm — numerically stable */
Stats compute_stats(const double *data, int n) {
    Stats s = {0};
    if (n == 0) return s;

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

    /* Median (sort needed — simple insertion sort for small n) */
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
    printf("╔════════════════════════════════════════════════════════════╗\n");
    printf("║  BAGIAN 1 dari 5: Descriptive Statistics                  ║\n");
    printf("╚════════════════════════════════════════════════════════════╝\n\n");

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 1: Data sensor dengan outlier
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("STEP 1 — Data sensor (simulasi accelerometer):\n\n");

    double sensor_data[] = {
        2.3, 2.5, 2.1, 2.4, 2.3, 2.6, 2.2, 2.5, 2.3, 2.4,
        2.7, 2.1, 2.5, 2.3, 2.4, 2.6, 2.2, 15.0, 2.3, 2.4
    };
    int n = 20;

    printf("  Raw data: ");
    for (int i = 0; i < n; i++) printf("%.1f ", sensor_data[i]);
    printf("\n\n");

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 2: Compute statistics
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("STEP 2 — Compute statistics (Welford's algorithm):\n\n");

    Stats s = compute_stats(sensor_data, n);

    printf("  %-12s %8.4f\n", "Mean:", s.mean);
    printf("  %-12s %8.4f  ← lebih robust terhadap outlier!\n", "Median:", s.median);
    printf("  %-12s %8.4f\n", "Std:", s.std);
    printf("  %-12s %8.4f\n", "Variance:", s.variance);
    printf("  %-12s %8.4f\n", "Min:", s.min);
    printf("  %-12s %8.4f  ← outlier!\n", "Max:", s.max);

    printf("\n  ⚠️  Mean = %.4f terpengaruh outlier (15.0).\n", s.mean);
    printf("     Median = %.4f lebih representatif!\n\n", s.median);

    /* ═══════════════════════════════════════════════════════════════════════
     * 📌 SUMMARY BAGIAN 1
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("┌────────────────────────────────────────────────────────────┐\n");
    printf("│  📌 SUMMARY                                                │\n");
    printf("│  • Mean = rata-rata (sensitif terhadap outlier).           │\n");
    printf("│  • Median = nilai tengah (robust terhadap outlier).        │\n");
    printf("│  • Std = sebaran data (std kecil = data terkumpul).        │\n");
    printf("│  • Welford = algoritma online, numerically stable.         │\n");
    printf("│  • Di ML: selalu cek outlier sebelum training!             │\n");
    printf("└────────────────────────────────────────────────────────────┘\n\n");

    /* ⚠️ COMMON PITFALLS */
    printf("⚠️  COMMON PITFALLS:\n");
    printf("   1. Menggunakan mean untuk data dengan outlier → bias.\n");
    printf("   2. Lupa free(sorted) → memory leak.\n");
    printf("   3. Variance dengan n-1 (sample) vs n (population) → salah interpretasi.\n\n");

    /* ⏸️ CHECKPOINT */
    printf("⏸️  CHECKPOINT: Median harus ~2.4, mean harus lebih tinggi karena outlier.\n\n");
}

/* =========================================================================
 * [Bagian 2 dari 5] PROBABILITY DISTRIBUTIONS
 * =========================================================================
 * Di ML, data diasumsikan datang dari distribusi tertentu.
 * Memahami distribusi = memahami data kamu.
 *
 * 📊 GAUSSIAN (NORMAL) DISTRIBUTION:
 *   f(x) = (1 / (σ√(2π))) * exp(-(x-μ)² / (2σ²))
 *
 *   Analogi: Distribusi nilai ujian kelas. Kebanyakan di sekitar mean,
 *   sedikit yang sangat tinggi atau sangat rendah.
 *
 * 💡 LOG PROBABILITY:
 *   Kalau multiply banyak probability kecil → underflow!
 *   Solusi: work in log space.
 *   log(P(a) * P(b)) = log(P(a)) + log(P(b))
 */

/* Gaussian PDF */
double gaussian_pdf(double x, double mean, double std) {
    double z = (x - mean) / std;
    return exp(-0.5 * z * z) / (std * sqrt(2.0 * M_PI));
}

/* Log probability — SELALU gunakan log space untuk probability! */
double gaussian_log_pdf(double x, double mean, double std) {
    double z = (x - mean) / std;
    return -0.5 * z * z - log(std) - 0.5 * log(2.0 * M_PI);
}

/* Box-Muller transform: generate normal random dari uniform random */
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
    printf("╔════════════════════════════════════════════════════════════╗\n");
    printf("║  BAGIAN 2 dari 5: Probability Distributions               ║\n");
    printf("╚════════════════════════════════════════════════════════════╝\n\n");

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 1: Gaussian PDF visualization
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("STEP 1 — Gaussian PDF (mean=0, std=1):\n\n");

    printf("  x      PDF      Histogram\n");
    printf("  ---    ---      ---------\n");
    for (double x = -3; x <= 3; x += 0.5) {
        double p = gaussian_pdf(x, 0, 1);
        int bar = (int)(p * 60);
        printf("  %+4.1f   %.4f   ", x, p);
        for (int i = 0; i < bar; i++) printf("#");
        printf("\n");
    }

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 2: Log probability demo
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("\nSTEP 2 — Mengapa Log Probability?\n\n");

    double p1 = 0.001;
    double p2 = 0.002;
    double p3 = 0.0005;

    printf("  Regular multiply: P1*P2*P3 = %.20f\n", p1 * p2 * p3);
    printf("                    ⚠️  Underflow risk! Angka terlalu kecil.\n\n");

    printf("  Log space:        log(P1)+log(P2)+log(P3) = %.4f\n",
           log(p1) + log(p2) + log(p3));
    printf("                    ✅ Safe! Bisa dijumlahkan tanpa underflow.\n\n");

    printf("  Back to prob:     exp(log_sum) = %.20f\n",
           exp(log(p1) + log(p2) + log(p3)));
    printf("                    ✅ Identical result!\n\n");

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 3: Generate samples dan verify
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("STEP 3 — Verify: Generate Normal Distribution (Box-Muller):\n\n");

    int n = 10000;
    double *samples = (double *)malloc(n * sizeof(double));
    srand(42);
    random_normal(samples, n, 0.0, 1.0);

    Stats s = compute_stats(samples, n);
    printf("  Generated %d samples from N(0,1):\n", n);
    printf("  Mean: %.4f (expected: 0.0)\n", s.mean);
    printf("  Std:  %.4f (expected: 1.0)\n\n", s.std);

    free(samples);

    /* ═══════════════════════════════════════════════════════════════════════
     * 📌 SUMMARY BAGIAN 2
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("┌────────────────────────────────────────────────────────────┐\n");
    printf("│  📌 SUMMARY                                                │\n");
    printf("│  • Gaussian = distribusi paling umum di ML.                │\n");
    printf("│  • PDF = probability density function (bukan probability). │\n");
    printf("│  • Log probability = hindari underflow saat multiply.      │\n");
    printf("│  • Box-Muller = ubah uniform random jadi normal random.    │\n");
    printf("└────────────────────────────────────────────────────────────┘\n\n");

    /* ⚠️ COMMON PITFALLS */
    printf("⚠️  COMMON PITFALLS:\n");
    printf("   1. Multiply banyak probability → underflow (jadi 0).\n");
    printf("   2. Lupa stability trick di exp → overflow.\n");
    printf("   3. PDF > 1? Ya, PDF bisa > 1, yang penting integral = 1.\n\n");

    /* ⏸️ CHECKPOINT */
    printf("⏸️  CHECKPOINT: Mean sample harus ≈ 0, std harus ≈ 1.\n\n");
}

/* =========================================================================
 * [Bagian 3 dari 5] NUMERICAL DIFFERENTIATION
 * =========================================================================
 * Derivative = rate of change = gradient.
 * Gradient descent memerlukan gradient dari loss function.
 *
 * 🔄 CENTRAL DIFFERENCE:
 *   f'(x) ≈ (f(x+h) - f(x-h)) / (2h)
 *
 *   Kenapa central difference lebih baik dari forward difference?
 *   - Forward: (f(x+h) - f(x)) / h → error O(h)
 *   - Central: (f(x+h) - f(x-h)) / (2h) → error O(h²)
 *
 *   Analogi Teknik Elektro:
 *   - Derivative = slew rate (kecepatan perubahan sinyal)
 *   - Central diff = differential amplifier (mengurangi common-mode noise)
 *
 * 🎯 DI ML:
 *   - Numerical gradient checking: verify analytical gradient
 *   - Debugging backpropagation
 *   - Quick prototyping
 */

typedef double (*math_fn)(double);

/* Central difference: f'(x) ≈ (f(x+h) - f(x-h)) / (2h) */
double numerical_derivative(math_fn f, double x, double h) {
    return (f(x + h) - f(x - h)) / (2.0 * h);
}

/* Second derivative: f''(x) ≈ (f(x+h) - 2f(x) + f(x-h)) / h² */
double numerical_second_derivative(math_fn f, double x, double h) {
    return (f(x + h) - 2.0 * f(x) + f(x - h)) / (h * h);
}

/* Test functions */
double square(double x) { return x * x; }
double cube(double x) { return x * x * x; }
double sigmoid_func(double x) { return 1.0 / (1.0 + exp(-x)); }

void demo_derivatives(void) {
    printf("╔════════════════════════════════════════════════════════════╗\n");
    printf("║  BAGIAN 3: Numerical Differentiation                      ║\n");
    printf("╚════════════════════════════════════════════════════════════╝\n\n");

    double h = 1e-7;  /* Step size — sweet spot untuk double precision */

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 1: f(x) = x², f'(x) = 2x
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("STEP 1 — f(x) = x², f'(x) = 2x:\n\n");
    printf("  %-8s %-16s %-16s %-12s\n", "x", "Numerical", "Exact", "Error");
    printf("  %-8s %-16s %-16s %-12s\n", "-", "---------", "-----", "-----");
    for (double x = -2; x <= 2; x += 1.0) {
        double numerical = numerical_derivative(square, x, h);
        double exact = 2.0 * x;
        printf("  %-8.1f %-16.6f %-16.6f %.2e\n",
               x, numerical, exact, fabs(numerical - exact));
    }

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 2: f(x) = x³, f'(x) = 3x²
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("\nSTEP 2 — f(x) = x³, f'(x) = 3x²:\n\n");
    printf("  %-8s %-16s %-16s %-12s\n", "x", "Numerical", "Exact", "Error");
    printf("  %-8s %-16s %-16s %-12s\n", "-", "---------", "-----", "-----");
    for (double x = -2; x <= 2; x += 1.0) {
        double numerical = numerical_derivative(cube, x, h);
        double exact = 3.0 * x * x;
        printf("  %-8.1f %-16.6f %-16.6f %.2e\n",
               x, numerical, exact, fabs(numerical - exact));
    }

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 3: Sigmoid derivative
     * ═══════════════════════════════════════════════════════════════════════
     *   sigmoid'(x) = sigmoid(x) * (1 - sigmoid(x))
     *   Ini adalah activation function paling umum di ML (dulu).
     */
    printf("\nSTEP 3 — sigmoid'(x) = sigmoid(x) * (1 - sigmoid(x)):\n\n");
    printf("  %-8s %-16s %-16s %-12s\n", "x", "Numerical", "Exact", "Error");
    printf("  %-8s %-16s %-16s %-12s\n", "-", "---------", "-----", "-----");
    for (double x = -3; x <= 3; x += 1.0) {
        double numerical = numerical_derivative(sigmoid_func, x, h);
        double s = sigmoid_func(x);
        double exact = s * (1.0 - s);
        printf("  %-8.1f %-16.6f %-16.6f %.2e\n",
               x, numerical, exact, fabs(numerical - exact));
    }

    printf("\n  💡 Numerical differentiation berguna untuk:\n");
    printf("     1. Gradient checking (verify backprop implementation)\n");
    printf("     2. Debugging (ketika analytical gradient berbeda)\n");
    printf("     3. Quick prototyping sebelum derive analytical gradient\n\n");

    /* ═══════════════════════════════════════════════════════════════════════
     * 📌 SUMMARY BAGIAN 3
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("┌────────────────────────────────────────────────────────────┐\n");
    printf("│  📌 SUMMARY                                                │\n");
    printf("│  • Central difference: f'(x) ≈ (f(x+h) - f(x-h)) / (2h).   │\n");
    printf("│  • Error O(h²) — lebih akurat dari forward difference.     │\n");
    printf("│  • h optimal ≈ √ε ≈ 1e-7 untuk double precision.           │\n");
    printf("│  • Di ML: gradient checking SEBELUM mempercayai backprop.  │\n");
    printf("└────────────────────────────────────────────────────────────┘\n\n");

    /* ⚠️ COMMON PITFALLS */
    printf("⚠️  COMMON PITFALLS:\n");
    printf("   1. h terlalu kecil → cancellation error (f(x+h) ≈ f(x)).\n");
    printf("   2. h terlalu besar → truncation error (kurang akurat).\n");
    printf("   3. Lupa fungsi tidak differentiable di titik tersebut.\n\n");

    /* ⏸️ CHECKPOINT */
    printf("⏸️  CHECKPOINT: Error harus < 1e-5 untuk semua fungsi.\n\n");
}

/* =========================================================================
 * [Bagian 4 dari 5] GRADIENT DESCENT DARI NOL
 * =========================================================================
 * Gradient Descent = inti dari training ML.
 *
 * 🔄 RUMUS:
 *   w = w - learning_rate * dL/dw
 *   b = b - learning_rate * dL/db
 *
 *   Analogi Control Theory:
 *   - Gradient descent = proportional controller (P-controller)
 *   - Learning rate    = gain (Kp)
 *   - Loss             = error signal
 *   - Weights          = control output
 *
 *   Analogi: Kamu di lereng gunung, mata tertutup.
 *   - Gradient = arah menurun yang paling curam (berdasarkan kaki).
 *   - Learning rate = panjang langkah.
 *   - Terlalu kecil = lambat sampai bawah.
 *   - Terlalu besar = terjatuh / melompat ke lereng lain.
 */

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
    printf("╔════════════════════════════════════════════════════════════╗\n");
    printf("║  BAGIAN 4: Gradient Descent dari Nol                      ║\n");
    printf("╚════════════════════════════════════════════════════════════╝\n\n");

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 1: Generate data y = 3x + 2 + noise
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("STEP 1 — Generate dataset (y = 3x + 2 + noise):\n\n");

    int n = 50;
    double *x = (double *)malloc(n * sizeof(double));
    double *y = (double *)malloc(n * sizeof(double));

    srand(42);
    for (int i = 0; i < n; i++) {
        x[i] = (double)i / n * 10.0;  /* 0 to 10 */
        y[i] = 3.0 * x[i] + 2.0 + ((double)rand() / RAND_MAX - 0.5) * 2.0;
    }

    printf("  True: y = 3.0 * x + 2.0\n");
    printf("  Samples: %d (x dari 0 sampai 10)\n\n", n);

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 2: Run gradient descent
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("STEP 2 — Gradient Descent (lr=0.001, 500 iterations):\n\n");

    GDResult result = gradient_descent_1d(x, y, n, 0.001, 500);

    printf("\n  Result: y = %.4f * x + %.4f\n", result.final_w, result.final_b);
    printf("  True:   y = 3.0000 * x + 2.0000\n\n");

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 3: Efek learning rate
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("STEP 3 — Efek Learning Rate:\n\n");

    double learning_rates[] = {0.0001, 0.001, 0.01};
    const char *lr_labels[] = {"too small", "good", "too large"};

    printf("  %-12s %-10s %-10s %-10s %-12s\n",
           "LR", "w", "b", "Status", "Note");
    printf("  %-12s %-10s %-10s %-10s %-12s\n",
           "--", "-", "-", "------", "----");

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

        printf("  %-12.4f %-10.4f %-10.4f %-10s %-12s\n",
               lr, w, b_val,
               diverged ? "DIVERGED" : "OK",
               lr_labels[lr_idx]);
    }

    printf("\n  💡 Terlalu kecil = lambat convergence.\n");
    printf("     Terlalu besar = diverge (NaN/Inf).\n");
    printf("     Optimal = experiment! (atau pakai adaptive LR seperti Adam)\n\n");

    free(x);
    free(y);
    free(result.losses);

    /* ═══════════════════════════════════════════════════════════════════════
     * 📌 SUMMARY BAGIAN 4
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("┌────────────────────────────────────────────────────────────┐\n");
    printf("│  📌 SUMMARY                                                │\n");
    printf("│  • Gradient descent: w = w - lr * dL/dw.                   │\n");
    printf("│  • dL/dw = (2/n) * sum((pred - y) * x).                    │\n");
    printf("│  • Learning rate = hyperparameter krusial.                 │\n");
    printf("│  • Chain rule: dL/dw = dL/dpred * dpred/dw.               │\n");
    printf("│  • Di ML: ini adalah FONDASI dari backpropagation.         │\n");
    printf("└────────────────────────────────────────────────────────────┘\n\n");

    /* ⚠️ COMMON PITFALLS */
    printf("⚠️  COMMON PITFALLS:\n");
    printf("   1. Learning rate terlalu besar → loss NaN/Inf.\n");
    printf("   2. Learning rate terlalu kecil → convergence sangat lambat.\n");
    printf("   3. Lupa normalize data → gradient scale tidak seimbang.\n");
    printf("   4. Tidak cek convergence → loop tanpa henti.\n\n");

    /* ⏸️ CHECKPOINT */
    printf("⏸️  CHECKPOINT: w harus mendekati 3.0, b mendekati 2.0.\n\n");
}

/* =========================================================================
 * [Bagian 5 dari 5] SOFTMAX & CROSS-ENTROPY
 * =========================================================================
 * Softmax: mengubah raw scores (logits) menjadi probabilitas.
 * Cross-entropy: loss function untuk classification.
 *
 * 🔄 CARA KERJA SOFTMAX:
 *   prob[i] = exp(logit[i]) / sum(exp(logit[j]))
 *
 *   ⚠️  Numerical stability: kurangi max(logits) sebelum exp!
 *       exp(1000) = overflow! Tapi exp(1000 - 1000) = exp(0) = 1 ✅
 *
 * 🔄 CROSS-ENTROPY:
 *   H(p, q) = -sum(p_true * log(q_pred))
 *   Untuk 1-hot label: H = -log(q_pred[true_label])
 *
 *   Analogi: Cross-entropy = "kebingungan" model terhadap label benar.
 *   Semakin confident & benar → loss kecil.
 *   Semakin confident & SALAH → loss BESAR.
 *
 * 🎯 DI ML:
 *   - Softmax + Cross-Entropy = combo standar untuk multi-class classification.
 *   - Digunakan di: logistic regression, neural network, transformer.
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
    printf("╔════════════════════════════════════════════════════════════╗\n");
    printf("║  BAGIAN 5: Softmax & Cross-Entropy                        ║\n");
    printf("╚════════════════════════════════════════════════════════════╝\n\n");

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 1: Softmax — convert logits ke probabilities
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("STEP 1 — Softmax (logits → probabilities):\n\n");

    double logits[] = {2.0, 1.0, 0.5};
    double probs[3];
    int n_classes = 3;
    const char *classes[] = {"cat", "dog", "bird"};

    softmax(logits, probs, n_classes);

    printf("  %-8s %-12s %-12s %-12s\n", "Class", "Logit", "Probability", "%");
    printf("  %-8s %-12s %-12s %-12s\n", "-----", "-----", "-----------", "-");
    for (int i = 0; i < n_classes; i++) {
        printf("  %-8s %-12.2f %-12.4f %-12.1f%%\n",
               classes[i], logits[i], probs[i], probs[i] * 100);
    }

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 2: Cross-entropy loss untuk setiap true label
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("\nSTEP 2 — Cross-Entropy Loss:\n\n");

    printf("  %-12s %-12s %-30s\n", "True Label", "Loss", "Interpretation");
    printf("  %-12s %-12s %-30s\n", "----------", "----", "--------------");
    for (int true_label = 0; true_label < n_classes; true_label++) {
        double loss = cross_entropy(probs, true_label, n_classes);
        const char *interp;
        if (true_label == 0) {
            interp = "confident & correct → low loss ✅";
        } else {
            interp = "confident & WRONG → high loss ❌";
        }
        printf("  %-12s %-12.4f %-30s\n", classes[true_label], loss, interp);
    }

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 3: Numerical stability demo
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("\nSTEP 3 — Numerical Stability (big logits):\n\n");

    double big_logits[] = {1000.0, 1000.1, 999.9};
    double big_probs[3];

    /* Tanpa stability trick, exp(1000) = infinity! */
    softmax(big_logits, big_probs, 3);

    printf("  Logits: [1000.0, 1000.1, 999.9]\n");
    for (int i = 0; i < 3; i++) {
        printf("  prob[%d] = %.4f (should be ~0.33)\n", i, big_probs[i]);
    }
    printf("  ✅ Stability trick (subtract max) mencegah overflow!\n\n");

    /* ═══════════════════════════════════════════════════════════════════════
     * 📌 SUMMARY BAGIAN 5
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("┌────────────────────────────────────────────────────────────┐\n");
    printf("│  📌 SUMMARY                                                │\n");
    printf("│  • Softmax = ubah logits jadi probabilitas (sum = 1).      │\n");
    printf("│  • Cross-entropy = -log(prob[true_label]).                 │\n");
    printf("│  • Confident & correct → loss ≈ 0.                         │\n");
    printf("│  • Confident & wrong → loss → ∞.                           │\n");
    printf("│  • Stability trick: subtract max(logits) sebelum exp.      │\n");
    printf("└────────────────────────────────────────────────────────────┘\n\n");

    /* ⚠️ COMMON PITFALLS */
    printf("⚠️  COMMON PITFALLS:\n");
    printf("   1. Lupa stability trick → exp(1000) = Inf.\n");
    printf("   2. log(0) = -Inf → clip probability sebelum log.\n");
    printf("   3. Salah true_label → loss tinggi meski prediksi benar.\n\n");

    /* ⏸️ CHECKPOINT */
    printf("⏸️  CHECKPOINT: prob[cat] harus > prob[dog] > prob[bird].\n");
    printf("   Cross-entropy untuk cat harus paling kecil.\n\n");
}

/* =========================================================================
 * MAIN
 * =========================================================================
 */

int main(void) {
    printf("╔════════════════════════════════════════════════════════════╗\n");
    printf("║                                                            ║\n");
    printf("║     FASE 3 — MODUL 2: Statistik & Kalkulus Numerik        ║\n");
    printf("║                                                            ║\n");
    printf("╚════════════════════════════════════════════════════════════╝\n\n");

    srand(42);

    demo_statistics();
    demo_distributions();
    demo_derivatives();
    demo_gradient_descent();
    demo_softmax_cross_entropy();

    printf("╔════════════════════════════════════════════════════════════╗\n");
    printf("║  🎉 MODUL 2 SELESAI                                        ║\n");
    printf("╠════════════════════════════════════════════════════════════╣\n");
    printf("║  Next: 03_probability_theory.c                             ║\n");
    printf("╚════════════════════════════════════════════════════════════╝\n");

    return 0;
}

/*
 * =============================================================================
 * 📝 EXERCISE
 * =============================================================================
 *
 * ⭐ Exercise 1 — HARD:
 *     Implement gradient descent untuk polynomial regression:
 *     y = w0 + w1*x + w2*x² + w3*x³.
 *     Hitung semua partial derivatives manually.
 *
 *     💡 HINT:
 *       - dL/dw0 = (2/n) * sum(error)
 *       - dL/dw1 = (2/n) * sum(error * x)
 *       - dL/dw2 = (2/n) * sum(error * x²)
 *       - dL/dw3 = (2/n) * sum(error * x³)
 *       - Update setiap w secara bersamaan.
 *
 * ⭐⭐ Exercise 2 — MEDIUM:
 *     Implement gradient descent with momentum:
 *       v = beta * v + (1-beta) * gradient
 *       w = w - lr * v
 *     Bandingkan konvergensi dengan vanilla GD.
 *
 *     💡 HINT:
 *       - Momentum = "kecepatan" yang di-update setiap step.
 *       - beta = 0.9 biasanya bagus.
 *       - Dengan momentum, GD bisa melewati local minima kecil.
 *
 * ⭐⭐⭐ Exercise 3 — HARD:
 *     Implement Adam optimizer dari nol:
 *       m = beta1 * m + (1-beta1) * g
 *       v = beta2 * v + (1-beta2) * g²
 *       m_hat = m / (1 - beta1^t)
 *       v_hat = v / (1 - beta2^t)
 *       w = w - lr * m_hat / (sqrt(v_hat) + epsilon)
 *
 *     💡 HINT:
 *       - m = first moment (mean gradient).
 *       - v = second moment (variance gradient).
 *       - Bias correction: m_hat, v_hat untuk iterasi awal.
 *       - epsilon = 1e-8 (hindari divide by zero).
 *
 * ⭐⭐⭐ Exercise 4 — HARD:
 *     Implement numerical gradient checking:
 *     Hitung gradient dengan finite difference, bandingkan
 *     dengan analytical gradient. Jika perbedaan > 1e-5,
 *     print warning. Ini KRUSIAL untuk debugging backprop.
 *
 *     💡 HINT:
 *       - Perturb setiap weight: w_plus = w + h, w_minus = w - h.
 *       - Finite diff = (loss(w_plus) - loss(w_minus)) / (2h).
 *       - Bandingkan dengan analytical gradient.
 *       - Kalau beda > 1e-5, ada bug di backprop!
 *
 * =============================================================================
 * 🏆 CHALLENGE (EXPERT):
 *     Implement mini-batch gradient descent:
 *       - Shuffle dataset setiap epoch
 *       - Process dalam batches of size B
 *       - Implement learning rate scheduling:
 *         a. Step decay (turunkan LR setiap N epoch)
 *         b. Cosine annealing (LR = cosine curve)
 *         c. Warm-up + decay (naikkan LR awal, lalu turun)
 *       Bandingkan ketiga scheduler pada dataset sintetik.
 *
 *     💡 HINT:
 *       - Step decay: lr = lr0 * 0.1^(epoch / step_size).
 *       - Cosine: lr = lr_min + 0.5*(lr_max - lr_min)*(1 + cos(π*t/T)).
 *       - Warm-up: lr linear naik dari 0 ke lr0 di epoch awal.
 * =============================================================================
 */
