/*
 * =============================================================================
 * FASE 0 — SETUP ENVIRONMENT C/C++ UNTUK MACHINE LEARNING
 * =============================================================================
 *
 * File ini akan memverifikasi bahwa environment kamu sudah siap untuk
 * seluruh kurikulum C/C++ ML.
 *
 * SEBELUM menjalankan file ini, pastikan kamu sudah install:
 *
 * === UBUNTU/DEBIAN (WSL) ===
 * sudo apt update
 * sudo apt install -y build-essential cmake valgrind gdb
 * sudo apt install -y libopenblas-dev liblapack-dev  # untuk nanti
 *
 * === FEDORA (WSL) ===
 * # Update sistem
 * sudo dnf update -y
 * # Build tools + cmake + valgrind + gdb
 * sudo dnf install -y gcc gcc-c++ make cmake valgrind gdb
 * # OpenBLAS + LAPACK
 * sudo dnf install -y openblas-devel lapack-devel
 * 
 * === MACOS ===
 * xcode-select --install
 * brew install cmake valgrind   # valgrind mungkin tidak tersedia di ARM Mac
 *
 * === VERIFIKASI ===
 * gcc --version        # minimal GCC 9+
 * g++ --version        # minimal G++ 9+ dengan C++17
 * cmake --version      # minimal 3.16
 * valgrind --version   # untuk memory leak detection
 * make --version       # GNU Make
 *
 * === COMPILE & RUN FILE INI ===
 * gcc -Wall -Wextra -std=c11 -o setup_check 01_setup_check.c -lm
 * ./setup_check
 *
 * =============================================================================
 */

#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>
#include <stdint.h>
#include <stdbool.h>
#include <time.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* =========================================================================
 * BAGIAN 1: Verifikasi Compiler & Standard
 * =========================================================================
 * Kita perlu memastikan compiler mendukung C11 dan fitur-fitur yang
 * akan kita gunakan sepanjang kurikulum.
 */

void check_c_standard(void) {
    printf("=== CHECK 1: C Standard ===\n");

    #if __STDC_VERSION__ >= 201112L
        printf("[OK] C11 atau lebih baru (C%ld)\n", __STDC_VERSION__);
    #elif __STDC_VERSION__ >= 199901L
        printf("[WARN] C99 terdeteksi. Beberapa fitur mungkin tidak tersedia.\n");
        printf("       Compile dengan: gcc -std=c11\n");
    #else
        printf("[ERROR] C standard terlalu lama. Upgrade compiler!\n");
    #endif

    printf("Compiler: %s\n", __VERSION__);
    printf("Compiled: %s %s\n\n", __DATE__, __TIME__);
}

/* =========================================================================
 * BAGIAN 2: Verifikasi Tipe Data
 * =========================================================================
 * Dalam ML, presisi floating point SANGAT penting.
 * Kita perlu tahu persis berapa byte setiap tipe data.
 *
 * Analogi Teknik Elektro:
 * - float (32-bit)  = ADC 8-bit, cukup untuk kebanyakan aplikasi
 * - double (64-bit) = ADC 16-bit, untuk kalkulasi presisi tinggi
 *
 * Di ML:
 * - float32 = training dan inference umum
 * - float64 = gradient computation yang butuh presisi
 * - float16 = inference di edge device (nanti di Fase 7-8)
 */

void check_data_types(void) {
    printf("=== CHECK 2: Data Types ===\n");

    /* Integer types */
    printf("sizeof(char)      = %zu byte  (%zu bit)\n", sizeof(char), sizeof(char) * 8);
    printf("sizeof(short)     = %zu byte  (%zu bit)\n", sizeof(short), sizeof(short) * 8);
    printf("sizeof(int)       = %zu byte  (%zu bit)\n", sizeof(int), sizeof(int) * 8);
    printf("sizeof(long)      = %zu byte  (%zu bit)\n", sizeof(long), sizeof(long) * 8);
    printf("sizeof(long long) = %zu byte  (%zu bit)\n", sizeof(long long), sizeof(long long) * 8);

    /* Fixed-width integers - penting untuk portabilitas */
    printf("sizeof(int8_t)    = %zu byte\n", sizeof(int8_t));
    printf("sizeof(int16_t)   = %zu byte\n", sizeof(int16_t));
    printf("sizeof(int32_t)   = %zu byte\n", sizeof(int32_t));
    printf("sizeof(int64_t)   = %zu byte\n", sizeof(int64_t));

    /* Floating point - KRUSIAL untuk ML */
    printf("\n--- Floating Point (Krusial untuk ML) ---\n");
    printf("sizeof(float)     = %zu byte  (%zu bit)\n", sizeof(float), sizeof(float) * 8);
    printf("sizeof(double)    = %zu byte  (%zu bit)\n", sizeof(double), sizeof(double) * 8);
    printf("sizeof(long double) = %zu byte (%zu bit)\n", sizeof(long double), sizeof(long double) * 8);

    /* Presisi floating point */
    printf("\n--- Floating Point Precision ---\n");
    printf("float  epsilon: %.10e\n", FLT_EPSILON);
    printf("double epsilon: %.20e\n", DBL_EPSILON);
    printf("float  max:     %.5e\n", FLT_MAX);
    printf("double max:     %.5e\n", DBL_MAX);

    /* Pointer size - menentukan 32-bit vs 64-bit */
    printf("\n--- Pointer Size ---\n");
    printf("sizeof(void*)     = %zu byte  -> %s system\n",
           sizeof(void*), sizeof(void*) == 8 ? "64-bit" : "32-bit");

    /* Verifikasi */
    bool all_ok = true;
    if (sizeof(float) != 4) {
        printf("[ERROR] float bukan 4 byte!\n");
        all_ok = false;
    }
    if (sizeof(double) != 8) {
        printf("[ERROR] double bukan 8 byte!\n");
        all_ok = false;
    }
    if (sizeof(void*) != 8) {
        printf("[WARN] Bukan 64-bit system. Beberapa operasi ML mungkin terbatas.\n");
        all_ok = false;
    }

    if (all_ok) printf("\n[OK] Semua data type sesuai ekspektasi.\n");
    printf("\n");
}

/* =========================================================================
 * BAGIAN 3: Verifikasi Floating Point Behavior
 * =========================================================================
 * Bug ML yang paling sulit di-debug biasanya terkait floating point.
 * Kamu HARUS paham ini sebelum lanjut.
 *
 * Ini seperti noise di sirkuit analog - kamu tidak bisa menghilangkannya,
 * tapi kamu bisa memahaminya dan mengatasinya.
 */

void check_floating_point(void) {
    printf("=== CHECK 3: Floating Point Behavior ===\n");

    /* Test 1: Equality trap */
    float a = 0.1f + 0.2f;
    float b = 0.3f;
    printf("0.1 + 0.2 == 0.3?  %s (actual: %.20f)\n",
           a == b ? "true" : "FALSE!", a);
    printf("Lesson: JANGAN pernah compare float dengan ==\n");
    printf("Gunakan: fabs(a - b) < epsilon\n\n");

    /* Test 2: Catastrophic cancellation */
    double x = 1e15;
    double y = x + 1.0;
    printf("1e15 + 1.0 - 1e15 = %.1f (seharusnya 1.0)\n", y - x);

    double p = 1e15 + 1.0;
    double q = 1e15 + 2.0;
    printf("(1e15 + 2.0) - (1e15 + 1.0) = %.1f (seharusnya 1.0)\n\n", q - p);

    /* Test 3: Overflow & Underflow - sering terjadi di ML */
    printf("--- Overflow (sering di softmax/exp) ---\n");
    double big = exp(710);
    printf("exp(710) = %f (overflow? %s)\n", big, isinf(big) ? "YES" : "no");

    double safe = exp(709);
    printf("exp(709) = %e (safe)\n\n", safe);

    printf("--- Underflow (sering di log probability) ---\n");
    double tiny = exp(-746);
    printf("exp(-746) = %e (underflow to zero? %s)\n", tiny, tiny == 0.0 ? "YES" : "no");

    printf("\nLesson: Di ML, selalu gunakan log-space untuk probabilitas!\n");
    printf("        log(P(a)*P(b)) = log(P(a)) + log(P(b))\n\n");

    /* Test 4: NaN propagation */
    double nan_val = 0.0 / 0.0;
    printf("0.0/0.0 = %f (isnan: %s)\n", nan_val, isnan(nan_val) ? "yes" : "no");
    printf("NaN + 5 = %f (NaN menyebar!)\n", nan_val + 5);
    printf("NaN > 0 = %s (NaN membuat semua comparison false!)\n\n",
           nan_val > 0 ? "true" : "false");

    printf("[OK] Floating point behavior check selesai.\n\n");
}

/* =========================================================================
 * BAGIAN 4: Memory Layout Verification
 * =========================================================================
 * Pemahaman memory layout adalah KUNCI mengapa kamu belajar C untuk ML.
 * Ini yang membedakan "pakai ML" vs "paham ML di level mesin".
 *
 * Analogi: Di teknik elektro, kamu harus paham layout PCB untuk
 * mengoptimalkan signal integrity. Di ML, kamu harus paham memory
 * layout untuk mengoptimalkan cache performance.
 */

void check_memory_layout(void) {
    printf("=== CHECK 4: Memory Layout ===\n");

    /* Array layout - PENTING untuk matrix operations */
    float matrix[3][4];
    printf("Matrix 3x4 float:\n");
    printf("  Total size: %zu bytes\n", sizeof(matrix));
    printf("  Per row:    %zu bytes\n", sizeof(matrix[0]));
    printf("  Per element: %zu bytes\n", sizeof(matrix[0][0]));

    /* Buktikan bahwa array 2D adalah contiguous di memory */
    printf("\n  Memory addresses (row-major layout):\n");
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 4; j++) {
            printf("  [%d][%d] = %p", i, j, (void*)&matrix[i][j]);
            if (j < 3) printf("  ");
        }
        printf("\n");
    }

    /* Struct alignment - penting untuk data structures */
    printf("\n--- Struct Alignment ---\n");

    struct BadLayout {
        char a;      /* 1 byte */
        double b;    /* 8 bytes */
        char c;      /* 1 byte */
    };

    struct GoodLayout {
        double b;    /* 8 bytes */
        char a;      /* 1 byte */
        char c;      /* 1 byte */
    };

    printf("BadLayout  size: %zu bytes (ada padding)\n", sizeof(struct BadLayout));
    printf("GoodLayout size: %zu bytes (minimal padding)\n", sizeof(struct GoodLayout));
    printf("Lesson: Urutkan struct members dari besar ke kecil!\n");
    printf("        Ini penting saat bikin dataset struct untuk jutaan data points.\n\n");

    printf("[OK] Memory layout check selesai.\n\n");
}

/* =========================================================================
 * BAGIAN 5: Math Library Check
 * =========================================================================
 * Semua fungsi math yang akan kita gunakan di ML.
 * Compile dengan flag -lm untuk link math library.
 */

void check_math_functions(void) {
    printf("=== CHECK 5: Math Functions ===\n");

    /* Fungsi-fungsi yang krusial di ML */
    printf("exp(1.0)   = %f  (e, basis natural log)\n", exp(1.0));
    printf("log(e)     = %f  (natural log, untuk loss functions)\n", log(exp(1.0)));
    printf("log2(8)    = %f  (untuk entropy/information theory)\n", log2(8.0));
    printf("sqrt(2.0)  = %f  (untuk normalisasi)\n", sqrt(2.0));
    printf("pow(2, 10) = %f  (2^10)\n", pow(2.0, 10.0));
    printf("fabs(-3.5) = %f  (absolute value)\n", fabs(-3.5));
    printf("fmax(3, 5) = %f  (max, berguna untuk ReLU)\n", fmax(3.0, 5.0));
    printf("tanh(1.0)  = %f  (activation function)\n", tanh(1.0));

    /* Sigmoid - activation function terpenting */
    double z = 2.0;
    double sigmoid = 1.0 / (1.0 + exp(-z));
    printf("\nSigmoid(2.0) = %f  (kita akan sering pakai ini!)\n", sigmoid);

    /* ReLU - activation function paling populer */
    double x = -3.0;
    double relu = fmax(0.0, x);
    printf("ReLU(-3.0)   = %f\n", relu);
    x = 5.0;
    relu = fmax(0.0, x);
    printf("ReLU(5.0)    = %f\n\n", relu);

    printf("[OK] Math library berfungsi normal.\n\n");
}

/* =========================================================================
 * BAGIAN 6: Random Number Generation
 * =========================================================================
 * Random numbers penting untuk:
 * - Weight initialization di neural networks
 * - Data shuffling
 * - Stochastic gradient descent
 * - Monte Carlo methods
 */

/* Menghasilkan random float antara min dan max */
float random_float(float min, float max) {
    return min + (float)rand() / RAND_MAX * (max - min);
}

/* Menghasilkan random dari distribusi normal (Box-Muller transform) */
double random_normal(double mean, double stddev) {
    double u1 = (double)rand() / RAND_MAX;
    double u2 = (double)rand() / RAND_MAX;
    /* Hindari log(0) */
    while (u1 == 0.0) u1 = (double)rand() / RAND_MAX;
    double z = sqrt(-2.0 * log(u1)) * cos(2.0 * M_PI * u2);
    return mean + stddev * z;
}

void check_random(void) {
    printf("=== CHECK 6: Random Number Generation ===\n");

    srand(42);  /* Seed tetap untuk reproducibility */

    /* Uniform random */
    printf("5 random float [0, 1]: ");
    for (int i = 0; i < 5; i++) {
        printf("%.4f ", random_float(0.0f, 1.0f));
    }
    printf("\n");

    /* Normal distribution */
    srand(42);
    printf("5 random normal(0,1): ");
    for (int i = 0; i < 5; i++) {
        printf("%.4f ", random_normal(0.0, 1.0));
    }
    printf("\n");

    /* Verifikasi distribusi */
    srand(42);
    int bins[10] = {0};
    int n = 10000;
    for (int i = 0; i < n; i++) {
        int bin = (int)(random_float(0.0f, 1.0f) * 10);
        if (bin >= 0 && bin < 10) bins[bin]++;
    }
    printf("\nDistribusi uniform (10000 samples, 10 bins):\n");
    for (int i = 0; i < 10; i++) {
        printf("  [%.1f-%.1f]: %4d ", i * 0.1, (i + 1) * 0.1, bins[i]);
        int bar = bins[i] / 20;
        for (int j = 0; j < bar; j++) printf("#");
        printf("\n");
    }

    printf("\n[OK] Random number generation berfungsi.\n\n");
}

/* =========================================================================
 * BAGIAN 7: Mini Demo - Perceptron dalam 30 Baris
 * =========================================================================
 * Preview dari apa yang akan kamu bangun!
 * Perceptron = neuron tunggal, ML algorithm paling sederhana.
 *
 * Analogi: Perceptron seperti comparator di sirkuit digital:
 * - Input diberi bobot (resistor divider)
 * - Dijumlahkan (summing amplifier)
 * - Dibandingkan dengan threshold (comparator)
 * - Output: 0 atau 1
 */

void demo_perceptron(void) {
    printf("=== DEMO: Perceptron (AND gate) ===\n");

    /* Training data: AND gate */
    float inputs[][2] = {{0,0}, {0,1}, {1,0}, {1,1}};
    int targets[]     = {  0,     0,     0,     1  };
    int n_samples = 4;

    /* Parameters */
    float w1 = random_float(-1, 1);
    float w2 = random_float(-1, 1);
    float bias = random_float(-1, 1);
    float lr = 0.1f;

    /* Training loop */
    printf("Training perceptron untuk AND gate...\n");
    for (int epoch = 0; epoch < 20; epoch++) {
        int errors = 0;
        for (int i = 0; i < n_samples; i++) {
            /* Forward pass */
            float z = inputs[i][0] * w1 + inputs[i][1] * w2 + bias;
            int prediction = z > 0 ? 1 : 0;

            /* Update (Perceptron learning rule) */
            int error = targets[i] - prediction;
            if (error != 0) {
                w1 += lr * error * inputs[i][0];
                w2 += lr * error * inputs[i][1];
                bias += lr * error;
                errors++;
            }
        }
        if (errors == 0) {
            printf("Converged di epoch %d!\n", epoch);
            break;
        }
    }

    /* Test */
    printf("\nHasil:\n");
    printf("  w1=%.3f, w2=%.3f, bias=%.3f\n", w1, w2, bias);
    for (int i = 0; i < n_samples; i++) {
        float z = inputs[i][0] * w1 + inputs[i][1] * w2 + bias;
        int pred = z > 0 ? 1 : 0;
        printf("  %.0f AND %.0f = %d (target: %d) %s\n",
               inputs[i][0], inputs[i][1], pred, targets[i],
               pred == targets[i] ? "OK" : "WRONG");
    }

    printf("\n[OK] Perceptron demo selesai.\n");
    printf("Di Fase 4+, kamu akan build ini dari nol dengan full control.\n\n");
}

/* =========================================================================
 * MAIN
 * =========================================================================
 */

int main(void) {
    printf("============================================================\n");
    printf("  C/C++ untuk Machine Learning - Environment Check\n");
    printf("============================================================\n\n");

    check_c_standard();
    check_data_types();
    check_floating_point();
    check_memory_layout();
    check_math_functions();
    check_random();
    demo_perceptron();

    printf("============================================================\n");
    printf("  SEMUA CHECK SELESAI!\n");
    printf("============================================================\n");
    printf("\nEnvironment kamu sudah siap. Lanjut ke Fase 1!\n");
    printf("Next: ../01-fondasi-c/01_pointers_arrays.c\n\n");

    return 0;
}

/*
 * =============================================================================
 * EXERCISE
 * =============================================================================
 *
 * Exercise 1: Modifikasi demo_perceptron untuk implement OR gate.
 *             Apa yang berubah?
 *
 * Exercise 2: Coba implement XOR gate dengan perceptron tunggal.
 *             Apa yang terjadi? Mengapa? (Hint: linear separability)
 *
 * Exercise 3: Buat fungsi yang menghitung mean dan standard deviation
 *             dari sebuah array of doubles. Pastikan secara numerik stabil
 *             (Hint: Welford's algorithm).
 *
 * =============================================================================
 * CHALLENGE: Buat CMakeLists.txt untuk seluruh project ini.
 *            Harus bisa compile semua file .c dan .cpp di semua fase.
 *            Bonus: Tambahkan option untuk Debug dan Release build.
 * =============================================================================
 */
