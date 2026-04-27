/*
 * ╔══════════════════════════════════════════════════════════════════════════════╗
 * ║     FASE 0 — VERIFIKASI ENVIRONMENT C/C++ UNTUK MACHINE LEARNING             ║
 * ╠══════════════════════════════════════════════════════════════════════════════╣
 * ║  Compile : gcc -Wall -Wextra -std=c11 -O2 -o setup_check 01_setup_check.c -lm ║
 * ║  Run     : ./setup_check                                                     ║
 * ╚══════════════════════════════════════════════════════════════════════════════╝
 *
 * File ini memverifikasi bahwa environment kamu sudah siap untuk seluruh
 * kurikulum C/C++ ML. Jalankan SEMUA checks dan pastikan semua [OK].
 *
 * SEBELUM menjalankan, install tools berikut:
 *   • Ubuntu/Debian : sudo apt install build-essential cmake gdb
 *   • Fedora        : sudo dnf install gcc gcc-c++ make cmake gdb
 *   • macOS         : xcode-select --install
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

/* ───────────────────────────────────────────────────────────────────────────────
 * Helper: print horizontal rule
 * ───────────────────────────────────────────────────────────────────────────── */
static void hr(void) {
    printf("─────────────────────────────────────────────────────────────────\n\n");
}

/* ╔══════════════════════════════════════════════════════════════════════════════╗
 * ║  BAGIAN 1 dari 7  —  Verifikasi Compiler & C Standard                        ║
 * ╚══════════════════════════════════════════════════════════════════════════════╝ */

void check_c_standard(void) {
    printf("╔════ BAGIAN 1 dari 7 ════ Verifikasi Compiler & C Standard ═════╗\n\n");

    /* STEP 1 — Periksa versi C standard yang didukung compiler */
    printf("STEP 1 — Periksa C Standard yang Didukung:\n");
    printf("  Code:\n");
    printf("    #if __STDC_VERSION__ >= 201112L\n");
    printf("        /* C11 atau lebih baru */\n");
    printf("    #elif __STDC_VERSION__ >= 199901L\n");
    printf("        /* C99 — beberapa fitur mungkin tidak tersedia */\n");
    printf("    #else\n");
    printf("        /* Terlalu lama, perlu upgrade */\n");
    printf("    #endif\n\n");

    printf("  Output:\n");
    #if __STDC_VERSION__ >= 201112L
        printf("    [OK] C11 atau lebih baru (C%ld)\n", __STDC_VERSION__);
    #elif __STDC_VERSION__ >= 199901L
        printf("    [WARN] C99 terdeteksi. Beberapa fitur mungkin tidak tersedia.\n");
        printf("           Compile dengan: gcc -std=c11\n");
    #else
        printf("    [ERROR] C standard terlalu lama. Upgrade compiler!\n");
    #endif
    printf("    Compiler : %s\n", __VERSION__);
    printf("    Compiled : %s %s\n\n", __DATE__, __TIME__);

    printf("┌─ 📌 SUMMARY ─┐\n");
    printf("│ • C11 memberikan _Generic, anonymous structs, dan thread support. │\n");
    printf("│ • Kurikulum ini mengasumsikan C11; C99 masih bisa bekerja.        │\n");
    printf("│ • C89/C90 TIDAK didukung (no variable declaration in for-loop).   │\n");
    printf("└───────────────────────────────────────────────────────────────────┘\n\n");

    printf("⚠️  COMMON PITFALLS:\n");
    printf("    • Lupa flag -std=c11 saat compile → default bisa C89 di GCC lama.\n");
    printf("    • Compiler terlalu tua (GCC < 7) → fitur modern tidak tersedia.\n\n");

    printf("🐛 DEBUG TIP:\n");
    printf("    Jalankan: gcc --version\n");
    printf("    Target  : GCC 9+ atau Clang 10+\n\n");

    printf("⏸️  CHECKPOINT: Pastikan compiler mendukung C11 sebelum lanjut.\n");
    hr();
}

/* ╔══════════════════════════════════════════════════════════════════════════════╗
 * ║  BAGIAN 2 dari 7  —  Verifikasi Tipe Data & Presisi Floating Point           ║
 * ╚══════════════════════════════════════════════════════════════════════════════╝ */

void check_data_types(void) {
    printf("╔════ BAGIAN 2 dari 7 ════ Tipe Data & Presisi Floating Point ═════╗\n\n");

    /* STEP 1 — Ukuran tipe integer */
    printf("STEP 1 — Ukuran Tipe Integer (bit-width integers):\n");
    printf("  Code:\n");
    printf("    printf(\"sizeof(char)      = %%zu byte\\n\", sizeof(char));\n");
    printf("    printf(\"sizeof(int)       = %%zu byte\\n\", sizeof(int));\n");
    printf("    printf(\"sizeof(long long) = %%zu byte\\n\", sizeof(long long));\n\n");

    printf("  Output:\n");
    printf("    sizeof(char)      = %zu byte  (%zu bit)\n", sizeof(char), sizeof(char) * 8);
    printf("    sizeof(short)     = %zu byte  (%zu bit)\n", sizeof(short), sizeof(short) * 8);
    printf("    sizeof(int)       = %zu byte  (%zu bit)\n", sizeof(int), sizeof(int) * 8);
    printf("    sizeof(long)      = %zu byte  (%zu bit)\n", sizeof(long), sizeof(long) * 8);
    printf("    sizeof(long long) = %zu byte  (%zu bit)\n\n", sizeof(long long), sizeof(long long) * 8);

    /* STEP 2 — Fixed-width integers (portable) */
    printf("STEP 2 — Fixed-Width Integers (stdint.h, portable):\n");
    printf("  Output:\n");
    printf("    sizeof(int8_t)    = %zu byte\n", sizeof(int8_t));
    printf("    sizeof(int16_t)   = %zu byte\n", sizeof(int16_t));
    printf("    sizeof(int32_t)   = %zu byte\n", sizeof(int32_t));
    printf("    sizeof(int64_t)   = %zu byte\n\n", sizeof(int64_t));

    /* STEP 3 — Floating point: krusial untuk ML */
    printf("STEP 3 — Floating Point (KRUSIAL untuk ML):\n");
    printf("  Analogi Elektro:\n");
    printf("    • float  (32-bit) = ADC 8-bit  → cukup untuk inference umum\n");
    printf("    • double (64-bit) = ADC 16-bit → gradient computation presisi tinggi\n");
    printf("    • float16         = quantization → edge device (nanti Fase 7-8)\n\n");

    printf("  Output:\n");
    printf("    sizeof(float)       = %zu byte  (%zu bit)\n", sizeof(float), sizeof(float) * 8);
    printf("    sizeof(double)      = %zu byte  (%zu bit)\n", sizeof(double), sizeof(double) * 8);
    printf("    sizeof(long double) = %zu byte  (%zu bit)\n\n", sizeof(long double), sizeof(long double) * 8);

    /* STEP 4 — Presisi floating point */
    printf("STEP 4 — Presisi Floating Point (FLT_EPSILON, DBL_EPSILON):\n");
    printf("  Code:\n");
    printf("    printf(\"float  epsilon: %%.10e\\n\", FLT_EPSILON);\n");
    printf("    printf(\"double epsilon: %%.20e\\n\", DBL_EPSILON);\n\n");

    printf("  Output:\n");
    printf("    float  epsilon: %.10e\n", FLT_EPSILON);
    printf("    double epsilon: %.20e\n", DBL_EPSILON);
    printf("    float  max:     %.5e\n", FLT_MAX);
    printf("    double max:     %.5e\n\n", DBL_MAX);

    /* STEP 5 — Pointer size (32-bit vs 64-bit) */
    printf("STEP 5 — Pointer Size (menentukan arsitektur sistem):\n");
    printf("  Output:\n");
    printf("    sizeof(void*) = %zu byte  -> %s system\n\n",
           sizeof(void*), sizeof(void*) == 8 ? "64-bit" : "32-bit");

    /* Verifikasi akhir */
    bool all_ok = true;
    if (sizeof(float) != 4) {
        printf("    [ERROR] float bukan 4 byte!\n");
        all_ok = false;
    }
    if (sizeof(double) != 8) {
        printf("    [ERROR] double bukan 8 byte!\n");
        all_ok = false;
    }
    if (sizeof(void*) != 8) {
        printf("    [WARN] Bukan 64-bit system. Beberapa operasi ML mungkin terbatas.\n");
        all_ok = false;
    }
    if (all_ok) {
        printf("    [OK] Semua tipe data sesuai ekspektasi.\n");
    }

    printf("\n┌─ 📌 SUMMARY ─┐\n");
    printf("│ • float  = 4 byte (IEEE 754 single precision)                     │\n");
    printf("│ • double = 8 byte (IEEE 754 double precision)                     │\n");
    printf("│ • Presisi menentukan stabilitas numerik saat training deep model. │\n");
    printf("└───────────────────────────────────────────────────────────────────┘\n\n");

    printf("⚠️  COMMON PITFALLS:\n");
    printf("    • Menggunakan float untuk akumulasi gradient → underflow/overflow.\n");
    printf("    • Asumsi sizeof(int) = 4 → di beberapa platform bisa 2 atau 8!\n");
    printf("    • Gunakan int32_t/int64_t untuk data format yang harus portable.\n\n");

    printf("⏸️  CHECKPOINT: Pastikan float=4 byte, double=8 byte, dan 64-bit system.\n");
    hr();
}

/* ╔══════════════════════════════════════════════════════════════════════════════╗
 * ║  BAGIAN 3 dari 7  —  Floating Point Behavior                                 ║
 * ╚══════════════════════════════════════════════════════════════════════════════╝ */

void check_floating_point(void) {
    printf("╔════ BAGIAN 3 dari 7 ════ Floating Point Behavior ═════╗\n\n");

    printf("Kenapa ini penting? Bug ML yang paling sulit di-debug\n");
    printf("biasanya terkait floating point. Seperti noise di sirkuit\n");
    printf("analog — tidak bisa dihilangkan, tapi bisa dipahami.\n\n");

    /* STEP 1 — Equality trap */
    printf("STEP 1 — Equality Trap (0.1 + 0.2 == 0.3?):\n");
    printf("  Code:\n");
    printf("    float a = 0.1f + 0.2f;\n");
    printf("    float b = 0.3f;\n");
    printf("    printf(\"%%s\\n\", a == b ? \"true\" : \"FALSE!\");\n\n");

    float a = 0.1f + 0.2f;
    float b = 0.3f;
    printf("  Output:\n");
    printf("    0.1 + 0.2 == 0.3?  %s\n", a == b ? "true" : "FALSE!");
    printf("    Actual value: %.20f\n\n", a);

    printf("    Lesson: JANGAN pernah compare float dengan ==\n");
    printf("            Gunakan: fabs(a - b) < 1e-6f\n\n");

    /* STEP 2 — Catastrophic cancellation */
    printf("STEP 2 — Catastrophic Cancellation:\n");
    printf("  Code:\n");
    printf("    double x = 1e15;\n");
    printf("    double y = x + 1.0;\n");
    printf("    printf(\"%%.1f\\n\", y - x);  /* seharusnya 1.0 */\n\n");

    double x = 1e15;
    double y = x + 1.0;
    printf("  Output:\n");
    printf("    1e15 + 1.0 - 1e15 = %.1f (seharusnya 1.0)\n", y - x);

    double p = 1e15 + 1.0;
    double q = 1e15 + 2.0;
    printf("    (1e15 + 2.0) - (1e15 + 1.0) = %.1f (seharusnya 1.0)\n\n", q - p);

    /* STEP 3 — Overflow (sering di softmax / exp) */
    printf("STEP 3 — Overflow di exp() (sering di softmax):\n");
    printf("  Code:\n");
    printf("    double big = exp(710);\n");
    printf("    printf(\"%%f (inf? %%s)\\n\", big, isinf(big) ? \"YES\" : \"no\");\n\n");

    double big = exp(710);
    printf("  Output:\n");
    printf("    exp(710) = %f (overflow? %s)\n", big, isinf(big) ? "YES" : "no");

    double safe = exp(709);
    printf("    exp(709) = %e (safe)\n\n", safe);

    /* STEP 4 — Underflow (sering di log probability) */
    printf("STEP 4 — Underflow di exp() (sering di log probability):\n");
    double tiny = exp(-746);
    printf("  Output:\n");
    printf("    exp(-746) = %e (underflow to zero? %s)\n\n", tiny, tiny == 0.0 ? "YES" : "no");

    printf("    Lesson: Di ML, selalu gunakan log-space untuk probabilitas!\n");
    printf("            log(P(a)*P(b)) = log(P(a)) + log(P(b))\n\n");

    /* STEP 5 — NaN propagation */
    printf("STEP 5 — NaN Propagation (Not-a-Number menyebar!):\n");
    double nan_val = 0.0 / 0.0;
    printf("  Output:\n");
    printf("    0.0/0.0 = %f (isnan: %s)\n", nan_val, isnan(nan_val) ? "yes" : "no");
    printf("    NaN + 5 = %f (NaN menyebar!)\n", nan_val + 5);
    printf("    NaN > 0 = %s (NaN membuat semua comparison false!)\n\n",
           nan_val > 0 ? "true" : "false");

    printf("┌─ 📌 SUMMARY ─┐\n");
    printf("│ • Floating point tidak exact — selalu ada round-off error.        │\n");
    printf("│ • exp(x) untuk x besar → overflow (inf); x kecil → underflow (0). │\n");
    printf("│ • NaN menyebar: NaN + anything = NaN, NaN > anything = false.     │\n");
    printf("│ • Solusi: log-space computation, epsilon comparisons, Kahan sum.  │\n");
    printf("└───────────────────────────────────────────────────────────────────┘\n\n");

    printf("⚠️  COMMON PITFALLS:\n");
    printf("    • Softmax tanpa subtraction of max → exp(1000) = inf.\n");
    printf("    • Mean of probabilities tanpa log → underflow untuk prob kecil.\n");
    printf("    • Membandingkan loss == 0.0 → hampir tidak mungkin tercapai.\n\n");

    printf("🐛 DEBUG TIP:\n");
    printf("    Jika model loss = NaN, cek:\n");
    printf("      1. Learning rate terlalu besar (gradient explode).\n");
    printf("      2. Log(0) di cross-entropy (tambahkan epsilon = 1e-7).\n");
    printf("      3. Division by zero di normalisasi.\n\n");

    printf("⏸️  CHECKPOINT: Pahami equality trap, overflow, dan NaN propagation.\n");
    hr();
}

/* ╔══════════════════════════════════════════════════════════════════════════════╗
 * ║  BAGIAN 4 dari 7  —  Memory Layout & Struct Alignment                        ║
 * ╚══════════════════════════════════════════════════════════════════════════════╝ */

void check_memory_layout(void) {
    printf("╔════ BAGIAN 4 dari 7 ════ Memory Layout & Struct Alignment ═════╗\n\n");

    printf("Kenapa ini penting? Memahami memory layout adalah KUNCI\n");
    printf("mengapa kamu belajar C untuk ML. Ini membedakan \"pakai ML\"\n");
    printf("vs \"paham ML di level mesin\".\n\n");

    /* STEP 1 — Array 2D layout (row-major) */
    printf("STEP 1 — Array 2D Layout (Row-Major, penting untuk matrix ops):\n");
    printf("  Code:\n");
    printf("    float matrix[3][4];\n");
    printf("    printf(\"Total size: %%zu bytes\\n\", sizeof(matrix));\n");
    printf("    for (int i = 0; i < 3; i++)\n");
    printf("        for (int j = 0; j < 4; j++)\n");
    printf("            printf(\"&matrix[%%d][%%d] = %%p\\n\", i, j, &matrix[i][j]);\n\n");

    float matrix[3][4];
    printf("  Output:\n");
    printf("    Total size: %zu bytes\n", sizeof(matrix));
    printf("    Per row:    %zu bytes\n", sizeof(matrix[0]));
    printf("    Per element: %zu bytes\n\n", sizeof(matrix[0][0]));

    printf("    Memory addresses (row-major, contiguous):\n");
    for (int i = 0; i < 3; i++) {
        printf("      Row %d: ", i);
        for (int j = 0; j < 4; j++) {
            printf("[%d][%d]=%p  ", i, j, (void*)&matrix[i][j]);
        }
        printf("\n");
    }
    printf("\n");

    /* STEP 2 — Struct alignment */
    printf("STEP 2 — Struct Alignment (padding bytes):\n");
    printf("  Code:\n");
    printf("    struct BadLayout {\n");
    printf("        char a;      /* 1 byte */\n");
    printf("        double b;    /* 8 bytes */\n");
    printf("        char c;      /* 1 byte */\n");
    printf("    };\n");
    printf("    struct GoodLayout {\n");
    printf("        double b;    /* 8 bytes */\n");
    printf("        char a;      /* 1 byte */\n");
    printf("        char c;      /* 1 byte */\n");
    printf("    };\n\n");

    struct BadLayout {
        char a;
        double b;
        char c;
    };
    struct GoodLayout {
        double b;
        char a;
        char c;
    };

    printf("  Output:\n");
    printf("    BadLayout  size: %zu bytes (banyak padding!)\n", sizeof(struct BadLayout));
    printf("    GoodLayout size: %zu bytes (minimal padding)\n\n", sizeof(struct GoodLayout));

    printf("    Lesson: Urutkan struct members dari BESAR ke KECIL!\n");
    printf("            Ini penting saat membuat dataset struct untuk\n");
    printf("            jutaan data points (hemat memory + cache-friendly).\n\n");

    printf("┌─ 📌 SUMMARY ─┐\n");
    printf("│ • Array 2D di C adalah contiguous row-major.                      │\n");
    printf("│ • Struct alignment menambahkan padding untuk alignment requirement.│\n");
    printf("│ • Urutkan field: double (8) → int (4) → short (2) → char (1).    │\n");
    printf("│ • Gunakan __attribute__((packed)) hanya jika perlu (slow access). │\n");
    printf("└───────────────────────────────────────────────────────────────────┘\n\n");

    printf("⚠️  COMMON PITFALLS:\n");
    printf("    • Mengira struct size = sum of fields → lupa padding.\n");
    printf("    • Membaca binary file dengan struct tanpa packed → corrupted.\n");
    printf("    • Cache miss karena struct field tidak aligned → lambat.\n\n");

    printf("🐛 DEBUG TIP:\n");
    printf("    Gunakan offsetof(struct, field) untuk melihat offset tiap field.\n");
    printf("    Contoh: printf(\"offset of b = %%zu\\n\", offsetof(BadLayout, b));\n\n");

    printf("⏸️  CHECKPOINT: Pahami row-major layout dan struct alignment.\n");
    hr();
}

/* ╔══════════════════════════════════════════════════════════════════════════════╗
 * ║  BAGIAN 5 dari 7  —  Verifikasi Math Library                                 ║
 * ╚══════════════════════════════════════════════════════════════════════════════╝ */

void check_math_functions(void) {
    printf("╔════ BAGIAN 5 dari 7 ════ Verifikasi Math Library ═════╗\n\n");

    printf("Compile dengan -lm untuk link math library.\n");
    printf("Semua fungsi ini akan sering digunakan di ML.\n\n");

    /* STEP 1 — Fungsi dasar */
    printf("STEP 1 — Fungsi Dasar (math.h):\n");
    printf("  Code:\n");
    printf("    printf(\"exp(1.0)   = %%f\\n\", exp(1.0));\n");
    printf("    printf(\"log(e)     = %%f\\n\", log(exp(1.0)));\n");
    printf("    printf(\"log2(8)    = %%f\\n\", log2(8.0));\n");
    printf("    printf(\"sqrt(2.0)  = %%f\\n\", sqrt(2.0));\n");
    printf("    printf(\"pow(2,10)  = %%f\\n\", pow(2.0, 10.0));\n\n");

    printf("  Output:\n");
    printf("    exp(1.0)   = %f  (e, basis natural log)\n", exp(1.0));
    printf("    log(e)     = %f  (natural log, untuk loss functions)\n", log(exp(1.0)));
    printf("    log2(8)    = %f  (untuk entropy / information theory)\n", log2(8.0));
    printf("    sqrt(2.0)  = %f  (untuk normalisasi)\n", sqrt(2.0));
    printf("    pow(2, 10) = %f  (2^10)\n", pow(2.0, 10.0));
    printf("    fabs(-3.5) = %f  (absolute value)\n", fabs(-3.5));
    printf("    fmax(3, 5) = %f  (max, berguna untuk ReLU)\n", fmax(3.0, 5.0));
    printf("    tanh(1.0)  = %f  (activation function)\n\n", tanh(1.0));

    /* STEP 2 — Sigmoid */
    printf("STEP 2 — Sigmoid (activation function terpenting):\n");
    printf("  Code:\n");
    printf("    double z = 2.0;\n");
    printf("    double sigmoid = 1.0 / (1.0 + exp(-z));\n\n");

    double z = 2.0;
    double sigmoid = 1.0 / (1.0 + exp(-z));
    printf("  Output:\n");
    printf("    Sigmoid(2.0) = %f  (kita akan sering pakai ini!)\n\n", sigmoid);

    /* STEP 3 — ReLU */
    printf("STEP 3 — ReLU (activation function paling populer):\n");
    printf("  Code:\n");
    printf("    double x = -3.0;\n");
    printf("    double relu = fmax(0.0, x);\n\n");

    double xr = -3.0;
    double relu = fmax(0.0, xr);
    printf("  Output:\n");
    printf("    ReLU(-3.0) = %f\n", relu);
    xr = 5.0; relu = fmax(0.0, xr);
    printf("    ReLU(5.0)  = %f\n\n", relu);

    printf("┌─ 📌 SUMMARY ─┐\n");
    printf("│ • exp, log → loss functions (cross-entropy, log-likelihood).      │\n");
    printf("│ • sqrt, pow  → normalisasi, learning rate decay.                  │\n");
    printf("│ • tanh       → activation function (output range [-1, 1]).        │\n");
    printf("│ • sigmoid    → binary classification (output range [0, 1]).       │\n");
    printf("│ • ReLU       → hidden layer activation (output range [0, inf)).   │\n");
    printf("└───────────────────────────────────────────────────────────────────┘\n\n");

    printf("⚠️  COMMON PITFALLS:\n");
    printf("    • Lupa -lm saat compile → undefined reference to `exp', `log'.\n");
    printf("    • exp(x) untuk x besar → inf (gunakan numerically stable softmax).\n");
    printf("    • log(0) → -inf (tambahkan epsilon sebelum log).\n\n");

    printf("⏸️  CHECKPOINT: Pastikan math library berfungsi dan pahami sigmoid + ReLU.\n");
    hr();
}

/* ╔══════════════════════════════════════════════════════════════════════════════╗
 * ║  BAGIAN 6 dari 7  —  Random Number Generation                                ║
 * ╚══════════════════════════════════════════════════════════════════════════════╝ */

static float random_float(float min, float max) {
    return min + (float)rand() / RAND_MAX * (max - min);
}

static double random_normal(double mean, double stddev) {
    double u1 = (double)rand() / RAND_MAX;
    double u2 = (double)rand() / RAND_MAX;
    while (u1 == 0.0) u1 = (double)rand() / RAND_MAX;
    double z = sqrt(-2.0 * log(u1)) * cos(2.0 * M_PI * u2);
    return mean + stddev * z;
}

void check_random(void) {
    printf("╔════ BAGIAN 6 dari 7 ════ Random Number Generation ═════╗\n\n");

    printf("Random numbers penting untuk:\n");
    printf("  • Weight initialization di neural networks\n");
    printf("  • Data shuffling dan train/test split\n");
    printf("  • Stochastic gradient descent (SGD)\n");
    printf("  • Monte Carlo methods dan dropout\n\n");

    /* STEP 1 — Uniform random */
    printf("STEP 1 — Uniform Random [min, max]:\n");
    printf("  Code:\n");
    printf("    float random_float(float min, float max) {\n");
    printf("        return min + (float)rand() / RAND_MAX * (max - min);\n");
    printf("    }\n\n");

    srand(42);
    printf("  Output (seed=42, 5 samples):\n    ");
    for (int i = 0; i < 5; i++) {
        printf("%.4f ", random_float(0.0f, 1.0f));
    }
    printf("\n\n");

    /* STEP 2 — Normal distribution (Box-Muller) */
    printf("STEP 2 — Normal Distribution (Box-Muller Transform):\n");
    printf("  Code:\n");
    printf("    double random_normal(double mean, double stddev) {\n");
    printf("        double u1 = rand() / (double)RAND_MAX;\n");
    printf("        double u2 = rand() / (double)RAND_MAX;\n");
    printf("        double z = sqrt(-2.0 * log(u1)) * cos(2*M_PI*u2);\n");
    printf("        return mean + stddev * z;\n");
    printf("    }\n\n");

    srand(42);
    printf("  Output (seed=42, 5 samples):\n    ");
    for (int i = 0; i < 5; i++) {
        printf("%.4f ", random_normal(0.0, 1.0));
    }
    printf("\n\n");

    /* STEP 3 — Verifikasi distribusi uniform dengan histogram */
    printf("STEP 3 — Verifikasi Distribusi Uniform (10.000 samples, 10 bins):\n");
    srand(42);
    int bins[10] = {0};
    int n = 10000;
    for (int i = 0; i < n; i++) {
        int bin = (int)(random_float(0.0f, 1.0f) * 10);
        if (bin >= 0 && bin < 10) bins[bin]++;
    }

    printf("  Output:\n");
    for (int i = 0; i < 10; i++) {
        printf("    [%.1f-%.1f]: %4d ", i * 0.1, (i + 1) * 0.1, bins[i]);
        int bar = bins[i] / 20;
        for (int j = 0; j < bar; j++) printf("#");
        printf("\n");
    }

    printf("\n┌─ 📌 SUMMARY ─┐\n");
    printf("│ • rand() / RAND_MAX  → uniform [0, 1] (untuk shuffle, dropout).   │\n");
    printf("│ • Box-Muller         → normal N(0,1) (untuk weight initialization).│\n");
    printf("│ • Seed tetap (srand) → reproducible experiments.                  │\n");
    printf("│ • Untuk production, gunakan PCG atau xoshiro (lebih baik).        │\n");
    printf("└───────────────────────────────────────────────────────────────────┘\n\n");

    printf("⚠️  COMMON PITFALLS:\n");
    printf("    • Lupa srand() → setiap run hasil SAMA (baik untuk debug).\n");
    printf("    • rand() %% N tidak uniform untuk N yang tidak membagi RAND_MAX.\n");
    printf("    • rand() hanya 15-bit di Windows MSVC → gunakan library alternatif.\n\n");

    printf("🐛 DEBUG TIP:\n");
    printf("    Jika weight initialization selalu sama, cek apakah srand(42) dipanggil.\n");
    printf("    Untuk variasi antar run: srand((unsigned)time(NULL));\n\n");

    printf("⏸️  CHECKPOINT: Pahami uniform vs normal random dan gunakan seed dengan bijak.\n");
    hr();
}

/* ╔══════════════════════════════════════════════════════════════════════════════╗
 * ║  BAGIAN 7 dari 7  —  Mini Demo: Perceptron dalam 30 Baris                   ║
 * ╚══════════════════════════════════════════════════════════════════════════════╝ */

void demo_perceptron(void) {
    printf("╔════ BAGIAN 7 dari 7 ════ Mini Demo: Perceptron (AND Gate) ═════╗\n\n");

    printf("Preview dari apa yang akan kamu bangun!\n");
    printf("Perceptron = neuron tunggal, algoritma ML paling sederhana.\n\n");

    printf("Analogi Elektro:\n");
    printf("  • Input diberi bobot      → resistor divider\n");
    printf("  • Dijumlahkan             → summing amplifier (op-amp)\n");
    printf("  • Dibandingkan threshold  → comparator\n");
    printf("  • Output: 0 atau 1        → digital output\n\n");

    /* STEP 1 — Training data */
    printf("STEP 1 — Training Data (AND Gate):\n");
    printf("  x1  x2  |  target\n");
    printf("  ─────────┼────────\n");
    printf("   0   0   |    0\n");
    printf("   0   1   |    0\n");
    printf("   1   0   |    0\n");
    printf("   1   1   |    1\n\n");

    /* STEP 2 — Initialize & train */
    printf("STEP 2 — Training (Perceptron Learning Rule):\n");
    printf("  Code:\n");
    printf("    float w1 = random_float(-1, 1);\n");
    printf("    float w2 = random_float(-1, 1);\n");
    printf("    float bias = random_float(-1, 1);\n");
    printf("    float lr = 0.1f;\n\n");
    printf("    for epoch in range(20):\n");
    printf("        for each sample:\n");
    printf("            z = x1*w1 + x2*w2 + bias\n");
    printf("            pred = z > 0 ? 1 : 0\n");
    printf("            error = target - pred\n");
    printf("            w1 += lr * error * x1  // update rule\n");
    printf("            w2 += lr * error * x2\n");
    printf("            bias += lr * error\n\n");

    float inputs[][2] = {{0,0}, {0,1}, {1,0}, {1,1}};
    int targets[]     = {  0,     0,     0,     1  };
    int n_samples = 4;

    srand(42);
    float w1 = random_float(-1.0f, 1.0f);
    float w2 = random_float(-1.0f, 1.0f);
    float bias = random_float(-1.0f, 1.0f);
    float lr = 0.1f;

    printf("  Output:\n");
    int converged_epoch = -1;
    for (int epoch = 0; epoch < 20; epoch++) {
        int errors = 0;
        for (int i = 0; i < n_samples; i++) {
            float z = inputs[i][0] * w1 + inputs[i][1] * w2 + bias;
            int prediction = z > 0.0f ? 1 : 0;
            int error = targets[i] - prediction;
            if (error != 0) {
                w1 += lr * error * inputs[i][0];
                w2 += lr * error * inputs[i][1];
                bias += lr * error;
                errors++;
            }
        }
        if (errors == 0) {
            converged_epoch = epoch;
            printf("    Converged di epoch %d!\n", epoch);
            break;
        }
    }
    if (converged_epoch < 0) {
        printf("    [WARN] Belum converged dalam 20 epoch.\n");
    }

    /* STEP 3 — Test */
    printf("\nSTEP 3 — Test Hasil:\n");
    printf("  Final weights: w1=%.3f, w2=%.3f, bias=%.3f\n", w1, w2, bias);
    printf("  Predictions:\n");
    for (int i = 0; i < n_samples; i++) {
        float z = inputs[i][0] * w1 + inputs[i][1] * w2 + bias;
        int pred = z > 0.0f ? 1 : 0;
        printf("    %.0f AND %.0f = %d (target: %d)  %s\n",
               inputs[i][0], inputs[i][1], pred, targets[i],
               pred == targets[i] ? "✓ OK" : "✗ WRONG");
    }

    printf("\n┌─ 📌 SUMMARY ─┐\n");
    printf("│ • Perceptron = model linear: y = step(w·x + b).                   │\n");
    printf("│ • Hanya bisa mempelajari fungsi LINEARLY SEPARABLE (AND, OR, NOT).│\n");
    printf("│ • XOR tidak bisa dipelajari perceptron tunggal — butuh hidden layer│\n");
    printf("│   (ini motivasi utama multilayer neural network / MLP).           │\n");
    printf("└───────────────────────────────────────────────────────────────────┘\n\n");

    printf("⚠️  COMMON PITFALLS:\n");
    printf("    • Learning rate terlalu besar → oscillation, tidak converged.\n");
    printf("    • Learning rate terlalu kecil → converged sangat lambat.\n");
    printf("    • Data tidak linearly separable → perceptron TIDAK AKAN converged.\n\n");

    printf("🐛 DEBUG TIP:\n");
    printf("    Jika perceptron tidak converged:\n");
    printf("      1. Visualisasi data — apakah benar linearly separable?\n");
    printf("      2. Coba ubah learning rate (0.01 — 0.5).\n");
    printf("      3. Cek apakah ada bias — tanpa bias decision boundary harus lewat origin.\n\n");

    printf("⏸️  CHECKPOINT: Pahami perceptron rule dan keterbatasannya (linear separability).\n");
    hr();
}

/* ╔══════════════════════════════════════════════════════════════════════════════╗
 * ║                                    MAIN                                      ║
 * ╚══════════════════════════════════════════════════════════════════════════════╝ */

int main(void) {
    printf("╔══════════════════════════════════════════════════════════════════════════════╗\n");
    printf("║         C/C++ UNTUK MACHINE LEARNING — ENVIRONMENT VERIFICATION              ║\n");
    printf("╚══════════════════════════════════════════════════════════════════════════════╝\n\n");

    check_c_standard();
    check_data_types();
    check_floating_point();
    check_memory_layout();
    check_math_functions();
    check_random();
    demo_perceptron();

    printf("╔══════════════════════════════════════════════════════════════════════════════╗\n");
    printf("║                         ✅ SEMUA CHECK SELESAI!                              ║\n");
    printf("╚══════════════════════════════════════════════════════════════════════════════╝\n\n");
    printf("Environment kamu sudah siap. Lanjut ke Fase 1!\n");
    printf("Next: ../01-fondasi-c/01_pointers_arrays.c\n\n");

    return 0;
}

/* ╔══════════════════════════════════════════════════════════════════════════════╗
 * ║                           📝 EXERCISES                                       ║
 * ╠══════════════════════════════════════════════════════════════════════════════╣
 * ║  ⭐ Exercise 1: Modifikasi demo_perceptron untuk implementasi OR gate.       ║
 * ║                Apa yang berubah dari AND gate?                               ║
 * ║                                                                              ║
 * ║  ⭐⭐ Exercise 2: Coba implement XOR gate dengan perceptron tunggal.         ║
 * ║                  Apa yang terjadi? Mengapa tidak bisa converged?             ║
 * ║                  💡 HINT: Gambar decision boundary untuk XOR di grid 2D.     ║
 * ║                  💡💡 HINT: XOR tidak linearly separable — butuh hidden layer.║
 * ║                                                                              ║
 * ║  ⭐⭐ Exercise 3: Buat fungsi yang menghitung mean dan standard deviation    ║
 * ║                  dari array of doubles secara numerik stabil.                ║
 * ║                  💡 HINT: Gunakan Welford's online algorithm.                ║
 * ║                  💡💡 HINT: Jangan hitung mean dulu baru variance —           ║
 * ║                             catastrophic cancellation!                       ║
 * ║                                                                              ║
 * ║  ⭐⭐⭐ CHALLENGE: Buat CMakeLists.txt untuk seluruh project ini.            ║
 * ║                    Harus bisa compile semua file .c dan .cpp di semua fase.  ║
 * ║                    Bonus: Tambahkan option untuk Debug dan Release build.    ║
 * ╚══════════════════════════════════════════════════════════════════════════════╝ */
