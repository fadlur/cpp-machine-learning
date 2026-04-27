/*
 * =============================================================================
 * FASE 5 — MODUL 1: OPTIMASI PERFORMA - SIMD, CACHE, DAN MULTITHREADING
 * =============================================================================
 *
 * 🎯 TUJUAN: Memahami optimasi performa yang membedakan
 *            "code yang jalan" vs "code yang CEPAT".
 *            Di ML production, perbedaan bisa 10-100x!
 *
 * 📋 DAFTAR ISI:
 *   Bagian 1: Cache Optimization ...................... [~baris 80]
 *   Bagian 2: SIMD (Single Instruction, Multiple Data)  [~baris 180]
 *   Bagian 3: Multithreading (OpenMP) ................. [~baris 280]
 *   Bagian 4: Profiling Guide ......................... [~baris 360]
 *   Exercise & Challenge .............................. [~baris 420]
 *
 * ⏱️  ESTIMASI WAKTU: 60–90 menit
 *
 * 🧠 ANALOGI UTAMA:
 *   - Cache          = "meja kerja" (kecil tapi cepat)
 *   - RAM            = "gudang" (besar tapi lambat)
 *   - SIMD           = "assembly line" (proses banyak data sekaligus)
 *   - Multithreading = "banyak pekerja" (parallel processing)
 *
 *   Analogi Teknik Elektro:
 *   - SIMD = pipelining di FPGA (process multiple data per clock)
 *   - Cache = register file vs RAM di microcontroller
 *   - Multithreading = multi-core MCU
 *
 * 💡 TIGA LEVEL OPTIMISASI:
 *   1. Algorithmic: O(n^3) -> O(n^2.37) untuk matrix multiply
 *   2. Memory: Cache-friendly access patterns
 *   3. Hardware: SIMD, multithreading, GPU
 *
 * COMPILE:
 *   gcc -Wall -Wextra -std=c11 -O2 -o optimize 01_performance.c -lm
 *
 *   OPTIONAL (untuk SIMD + multithreading):
 *   gcc -Wall -Wextra -std=c11 -O2 -mavx2 -fopenmp -o optimize \
 *       01_performance.c -lm -lpthread
 *
 *   Catatan: -mavx2 mengaktifkan SIMD instructions
 *            -fopenmp mengaktifkan OpenMP multithreading
 *
 * =============================================================================
 */

#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <stdbool.h>

/* SIMD headers - compile dengan -mavx2 */
#ifdef __AVX2__
#include <immintrin.h>
#define HAS_AVX2 1
#else
#define HAS_AVX2 0
#endif

/* OpenMP - compile dengan -fopenmp */
#ifdef _OPENMP
#include <omp.h>
#define HAS_OPENMP 1
#else
#define HAS_OPENMP 0
#endif

/* =========================================================================
 * Utility: Timer
 * =========================================================================
 */

double get_time(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

/* =========================================================================
 * [Bagian 1 dari 4] CACHE OPTIMIZATION
 * =========================================================================
 *
 * 🔄 HIERARKI CACHE CPU:
 *   L1 Cache (~32KB, ~1ns)     <- SANGAT cepat, tapi kecil
 *   L2 Cache (~256KB, ~5ns)    <- Cukup cepat
 *   L3 Cache (~8MB, ~20ns)     <- Shared antar core
 *   RAM (~GB, ~100ns)          <- 100x lebih lambat dari L1!
 *
 *   Cache line = 64 bytes = 16 floats atau 8 doubles.
 *   Akses sequential = cache hit (cepat)
 *   Akses random = cache miss (lambat)
 *
 *   Analogi: Cache = meja kerja di bengkel.
 *   RAM = gudang di luar gedung.
 *   Kalau alat yang kamu butuhkan sudah di meja → cepat (cache hit).
 *   Kalau harus ambil dari gudang → lambat (cache miss).
 */

/* Matrix multiply: ijk (naive) */
void matmul_ijk(const float *A, const float *B, float *C, int N) {
    memset(C, 0, N * N * sizeof(float));
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++)
            for (int k = 0; k < N; k++)
                C[i * N + j] += A[i * N + k] * B[k * N + j];
}

/* Matrix multiply: ikj (cache-friendly untuk B) */
void matmul_ikj(const float *A, const float *B, float *C, int N) {
    memset(C, 0, N * N * sizeof(float));
    for (int i = 0; i < N; i++)
        for (int k = 0; k < N; k++) {
            float a_ik = A[i * N + k];
            for (int j = 0; j < N; j++)
                C[i * N + j] += a_ik * B[k * N + j];
        }
}

/* Matrix multiply: blocked/tiled (cache-optimal) */
void matmul_blocked(const float *A, const float *B, float *C, int N) {
    int BLOCK = 32;
    memset(C, 0, N * N * sizeof(float));

    for (int ii = 0; ii < N; ii += BLOCK)
        for (int kk = 0; kk < N; kk += BLOCK)
            for (int jj = 0; jj < N; jj += BLOCK)
                for (int i = ii; i < ii + BLOCK && i < N; i++)
                    for (int k = kk; k < kk + BLOCK && k < N; k++) {
                        float a_ik = A[i * N + k];
                        for (int j = jj; j < jj + BLOCK && j < N; j++)
                            C[i * N + j] += a_ik * B[k * N + j];
                    }
}

void demo_cache_optimization(void) {
    printf("╔════════════════════════════════════════════════════════════╗\n");
    printf("║  BAGIAN 1: Cache Optimization                            ║\n");
    printf("╚════════════════════════════════════════════════════════════╝\n\n");

    printf("STEP 1 — Benchmark matrix multiply dengan berbagai ukuran:\n\n");

    int sizes[] = {128, 256, 512};
    int n_sizes = 3;

    printf("  %-8s %-18s %-18s %-18s\n", "Size", "ijk (naive)", "ikj (cache)", "blocked");
    printf("  %-8s %-18s %-18s %-18s\n", "----", "-----------", "-----------", "-------");

    for (int s = 0; s < n_sizes; s++) {
        int N = sizes[s];
        float *A = (float *)malloc(N * N * sizeof(float));
        float *B = (float *)malloc(N * N * sizeof(float));
        float *C = (float *)malloc(N * N * sizeof(float));

        for (int i = 0; i < N * N; i++) {
            A[i] = (float)rand() / RAND_MAX;
            B[i] = (float)rand() / RAND_MAX;
        }

        /* ijk */
        double t = get_time();
        matmul_ijk(A, B, C, N);
        double time_ijk = get_time() - t;

        /* ikj */
        t = get_time();
        matmul_ikj(A, B, C, N);
        double time_ikj = get_time() - t;

        /* blocked */
        t = get_time();
        matmul_blocked(A, B, C, N);
        double time_block = get_time() - t;

        printf("  %-8d %-18.4f %-18.4f %-18.4f\n", N, time_ijk, time_ikj, time_block);
        printf("  %-8s %-18s %-18.1fx %-18.1fx\n", "",
               "", time_ijk / time_ikj, time_ijk / time_block);

        free(A); free(B); free(C);
    }

    printf("\n  💡 Key insight:\n");
    printf("     ijk = akses B secara column-major → cache miss banyak.\n");
    printf("     ikj = akses sequential → cache hit → lebih cepat.\n");
    printf("     blocked = fit ke L1 cache → optimal.\n\n");

    /* ═══════════════════════════════════════════════════════════════════════
     * 📌 SUMMARY BAGIAN 1
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("┌────────────────────────────────────────────────────────────┐\n");
    printf("│  📌 SUMMARY                                                │\n");
    printf("│  • Cache miss = 100x lebih lambat dari cache hit.          │\n");
    printf("│  • Akses sequential = cache friendly.                      │\n");
    printf("│  • Loop reordering (ijk → ikj) bisa 2-5x speedup.          │\n");
    printf("│  • Blocking/tiling = fit data ke L1 cache.                 │\n");
    printf("└────────────────────────────────────────────────────────────┘\n\n");

    /* ⚠️ COMMON PITFALLS */
    printf("⚠️  COMMON PITFALLS:\n");
    printf("   1. Ignore cache → blame compiler padahal masalah access pattern.\n");
    printf("   2. Block size terlalu besar → tidak muat di cache.\n");
    printf("   3. Block size terlalu kecil → overhead loop terlalu tinggi.\n\n");

    /* ⏸️ CHECKPOINT */
    printf("⏸️  CHECKPOINT: ikj harus lebih cepat dari ijk.\n\n");
}

/* =========================================================================
 * [Bagian 2 dari 4] SIMD (SINGLE INSTRUCTION, MULTIPLE DATA)
 * =========================================================================
 *
 * 🔄 SIMD memproses BEBERAPA data sekaligus:
 *
 *   Scalar:  a[0]+b[0], a[1]+b[1], a[2]+b[2], a[3]+b[3]  (4 instruksi)
 *   SSE:     {a[0],a[1],a[2],a[3]} + {b[0],b[1],b[2],b[3]}  (1 instruksi!)
 *   AVX:     8 floats sekaligus
 *   AVX-512: 16 floats sekaligus
 *
 *   Analogi: SIMD = assembly line di pabrik.
 *   Biasanya 1 pekerja membuat 1 mobil.
 *   SIMD = 8 pekerja membuat 8 mobil sekaligus dengan instruksi yang sama.
 *
 *   Analogi Teknik Elektro: SIMD = DSP unit di embedded processor.
 */

/* Scalar dot product */
float dot_scalar(const float *a, const float *b, int n) {
    float sum = 0.0f;
    for (int i = 0; i < n; i++) {
        sum += a[i] * b[i];
    }
    return sum;
}

/* AVX2 dot product (8 floats at a time) */
#if HAS_AVX2
float dot_avx2(const float *a, const float *b, int n) {
    __m256 sum = _mm256_setzero_ps();

    int i;
    for (i = 0; i <= n - 8; i += 8) {
        __m256 va = _mm256_loadu_ps(&a[i]);
        __m256 vb = _mm256_loadu_ps(&b[i]);
        sum = _mm256_fmadd_ps(va, vb, sum);
    }

    float result[8];
    _mm256_storeu_ps(result, sum);
    float total = 0.0f;
    for (int j = 0; j < 8; j++) total += result[j];

    for (; i < n; i++) total += a[i] * b[i];

    return total;
}
#endif

/* Scalar ReLU */
void relu_scalar(float *data, int n) {
    for (int i = 0; i < n; i++) {
        data[i] = data[i] > 0 ? data[i] : 0;
    }
}

/* AVX2 ReLU */
#if HAS_AVX2
void relu_avx2(float *data, int n) {
    __m256 zero = _mm256_setzero_ps();
    int i;
    for (i = 0; i <= n - 8; i += 8) {
        __m256 v = _mm256_loadu_ps(&data[i]);
        v = _mm256_max_ps(v, zero);
        _mm256_storeu_ps(&data[i], v);
    }
    for (; i < n; i++) {
        data[i] = data[i] > 0 ? data[i] : 0;
    }
}
#endif

void demo_simd(void) {
    printf("╔════════════════════════════════════════════════════════════╗\n");
    printf("║  BAGIAN 2: SIMD Optimization                             ║\n");
    printf("╚════════════════════════════════════════════════════════════╝\n\n");

    int n = 10000000;
    float *a = (float *)malloc(n * sizeof(float));
    float *b = (float *)malloc(n * sizeof(float));

    for (int i = 0; i < n; i++) {
        a[i] = (float)rand() / RAND_MAX;
        b[i] = (float)rand() / RAND_MAX;
    }

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 1: Dot product benchmark
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("STEP 1 — Dot product (%d elements):\n\n", n);

    double t = get_time();
    float result_scalar = dot_scalar(a, b, n);
    double time_scalar = get_time() - t;
    printf("  Scalar: result=%.4f, time=%.4f sec\n", result_scalar, time_scalar);

    #if HAS_AVX2
    t = get_time();
    float result_avx = dot_avx2(a, b, n);
    double time_avx = get_time() - t;
    printf("  AVX2:   result=%.4f, time=%.4f sec (%.1fx speedup)\n",
           result_avx, time_avx, time_scalar / time_avx);
    #else
    printf("  AVX2:   not available (compile with -mavx2)\n");
    #endif

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 2: ReLU benchmark
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("\nSTEP 2 — ReLU activation (%d elements):\n\n", n);

    float *data_copy = (float *)malloc(n * sizeof(float));

    for (int i = 0; i < n; i++) data_copy[i] = a[i] - 0.5f;
    t = get_time();
    relu_scalar(data_copy, n);
    double relu_scalar_time = get_time() - t;
    printf("  Scalar: %.4f sec\n", relu_scalar_time);

    #if HAS_AVX2
    for (int i = 0; i < n; i++) data_copy[i] = a[i] - 0.5f;
    t = get_time();
    relu_avx2(data_copy, n);
    double relu_avx_time = get_time() - t;
    printf("  AVX2:   %.4f sec (%.1fx speedup)\n",
           relu_avx_time, relu_scalar_time / relu_avx_time);
    #else
    printf("  AVX2:   not available\n");
    #endif

    free(a); free(b); free(data_copy);
    printf("\n");

    /* ═══════════════════════════════════════════════════════════════════════
     * 📌 SUMMARY BAGIAN 2
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("┌────────────────────────────────────────────────────────────┐\n");
    printf("│  📌 SUMMARY                                                │\n");
    printf("│  • SIMD = 1 instruksi untuk banyak data.                   │\n");
    printf("│  • AVX2 = 8 floats sekaligus.                              │\n");
    printf("│  • FMA (fused multiply-add) = 2 operasi dalam 1 siklus.    │\n");
    printf("│  • Data harus aligned (32-byte boundary untuk AVX2).       │\n");
    printf("└────────────────────────────────────────────────────────────┘\n\n");

    /* ⚠️ COMMON PITFALLS */
    printf("⚠️  COMMON PITFALLS:\n");
    printf("   1. Data tidak aligned → segfault atau performance drop.\n");
    printf("   2. Tail elements (sisa yang tidak kelipatan 8) → handle manual.\n");
    printf("   3. Compile tanpa -mavx2 → fallback ke scalar.\n\n");

    /* ⏸️ CHECKPOINT */
    printf("⏸️  CHECKPOINT: AVX2 harus 4-8x lebih cepat dari scalar.\n\n");
}

/* =========================================================================
 * [Bagian 3 dari 4] MULTITHREADING DENGAN OPENMP
 * =========================================================================
 *
 * 🔄 OPENMP = cara paling mudah untuk parallelize loop di C/C++.
 *   Tambahkan satu baris pragma dan loop berjalan di multiple threads.
 *
 *   Analogi: OpenMP = menyuruh banyak pekerja mengerjakan tugas yang sama.
 *   Seperti 8 pekerja memindahkan batu bata — jauh lebih cepat dari 1 pekerja.
 */

/* Parallel matrix multiply dengan OpenMP */
void matmul_parallel(const float *A, const float *B, float *C, int N) {
    memset(C, 0, N * N * sizeof(float));

    #if HAS_OPENMP
    #pragma omp parallel for collapse(2) schedule(static)
    #endif
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            float sum = 0.0f;
            for (int k = 0; k < N; k++) {
                sum += A[i * N + k] * B[k * N + j];
            }
            C[i * N + j] = sum;
        }
    }
}

/* Parallel vector operations */
void parallel_sigmoid(float *output, const float *input, int n) {
    #if HAS_OPENMP
    #pragma omp parallel for schedule(static)
    #endif
    for (int i = 0; i < n; i++) {
        output[i] = 1.0f / (1.0f + expf(-input[i]));
    }
}

void demo_multithreading(void) {
    printf("╔════════════════════════════════════════════════════════════╗\n");
    printf("║  BAGIAN 3: Multithreading (OpenMP)                       ║\n");
    printf("╚════════════════════════════════════════════════════════════╝\n\n");

    #if HAS_OPENMP
    printf("STEP 1 — OpenMP available, max threads: %d\n\n", omp_get_max_threads());
    #else
    printf("STEP 1 — OpenMP not available. Compile with -fopenmp\n");
    printf("         Showing single-threaded results.\n\n");
    #endif

    int N = 512;
    float *A = (float *)malloc(N * N * sizeof(float));
    float *B = (float *)malloc(N * N * sizeof(float));
    float *C = (float *)malloc(N * N * sizeof(float));

    for (int i = 0; i < N * N; i++) {
        A[i] = (float)rand() / RAND_MAX;
        B[i] = (float)rand() / RAND_MAX;
    }

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 2: Matrix multiply benchmark
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("STEP 2 — Matrix multiply %dx%d:\n\n", N, N);

    double t = get_time();
    matmul_ikj(A, B, C, N);
    double time_single = get_time() - t;
    printf("  Single-thread: %.4f sec\n", time_single);

    t = get_time();
    matmul_parallel(A, B, C, N);
    double time_parallel = get_time() - t;
    printf("  Multi-thread:  %.4f sec (%.1fx speedup)\n\n",
           time_parallel, time_single / time_parallel);

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 3: Sigmoid benchmark
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("STEP 3 — Sigmoid activation:\n\n");

    int vec_n = 10000000;
    float *input = (float *)malloc(vec_n * sizeof(float));
    float *output = (float *)malloc(vec_n * sizeof(float));
    for (int i = 0; i < vec_n; i++) input[i] = (float)rand() / RAND_MAX * 10 - 5;

    t = get_time();
    for (int i = 0; i < vec_n; i++)
        output[i] = 1.0f / (1.0f + expf(-input[i]));
    double time_seq = get_time() - t;
    printf("  Sequential: %.4f sec\n", time_seq);

    t = get_time();
    parallel_sigmoid(output, input, vec_n);
    double time_par = get_time() - t;
    printf("  Parallel:   %.4f sec (%.1fx speedup)\n\n",
           time_par, time_seq / time_par);

    free(A); free(B); free(C);
    free(input); free(output);

    /* ═══════════════════════════════════════════════════════════════════════
     * 📌 SUMMARY BAGIAN 3
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("┌────────────────────────────────────────────────────────────┐\n");
    printf("│  📌 SUMMARY                                                │\n");
    printf("│  • OpenMP = parallelize loop dengan 1 pragma.              │\n");
    printf("│  • Speedup ≈ N threads (ideal), tapi ada overhead.         │\n");
    printf("│  • Gunakan reduction untuk operasi akumulasi (sum, max).   │\n");
    printf("│  • Race condition → hasil salah kalau tidak hati-hati.     │\n");
    printf("└────────────────────────────────────────────────────────────┘\n\n");

    /* ⚠️ COMMON PITFALLS */
    printf("⚠️  COMMON PITFALLS:\n");
    printf("   1. Race condition (write shared variable tanpa protection).\n");
    printf("   2. False sharing (thread menulis ke cache line yang sama).\n");
    printf("   3. Overhead thread creation > benefit untuk loop kecil.\n\n");

    /* ⏸️ CHECKPOINT */
    printf("⏸️  CHECKPOINT: Multi-thread harus lebih cepat dari single-thread.\n\n");
}

/* =========================================================================
 * [Bagian 4 dari 4] PROFILING GUIDE
 * =========================================================================
 */

void demo_profiling_guide(void) {
    printf("╔════════════════════════════════════════════════════════════╗\n");
    printf("║  BAGIAN 4: Profiling Guide                               ║\n");
    printf("╚════════════════════════════════════════════════════════════╝\n\n");

    printf("STEP 1 — Tools untuk profiling code C/C++:\n\n");

    printf("  1. perf (Linux performance counters):\n");
    printf("     $ perf stat ./program\n");
    printf("     → Total cycles, instructions, cache misses\n\n");

    printf("  2. perf record + report:\n");
    printf("     $ perf record -g ./program\n");
    printf("     $ perf report\n");
    printf("     → Function-level hotspot analysis\n\n");

    printf("  3. valgrind --tool=cachegrind:\n");
    printf("     $ valgrind --tool=cachegrind ./program\n");
    printf("     → Cache miss analysis per function\n\n");

    printf("  4. gprof:\n");
    printf("     $ gcc -pg -o program file.c\n");
    printf("     $ ./program\n");
    printf("     $ gprof program gmon.out\n");
    printf("     → Flat profile dan call graph\n\n");

    printf("  5. Time measurement (yang kita pakai):\n");
    printf("     clock_gettime(CLOCK_MONOTONIC, ...)\n");
    printf("     → Wall-clock time per section\n\n");

    printf("STEP 2 — Workflow optimasi:\n\n");
    printf("  1. Profile DULU → temukan bottleneck\n");
    printf("  2. Optimize bottleneck → ukur improvement\n");
    printf("  3. Jangan optimize yang sudah cepat!\n");
    printf("  💡 'Premature optimization is the root of all evil' - Knuth\n\n");

    /* ═══════════════════════════════════════════════════════════════════════
     * 📌 SUMMARY BAGIAN 4
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("┌────────────────────────────────────────────────────────────┐\n");
    printf("│  📌 SUMMARY                                                │\n");
    printf("│  • Profile dulu, optimize kemudian.                        │\n");
    printf("│  • perf = hardware counters.                               │\n");
    printf("│  • cachegrind = cache miss analysis.                       │\n");
    printf("│  • clock_gettime = simple wall-clock timing.               │\n");
    printf("└────────────────────────────────────────────────────────────┘\n\n");

    /* ⏸️ CHECKPOINT */
    printf("⏸️  CHECKPOINT: Pahami setidaknya 1 tool profiling.\n\n");
}

/* =========================================================================
 * MAIN
 * =========================================================================
 */

int main(void) {
    printf("╔════════════════════════════════════════════════════════════╗\n");
    printf("║                                                            ║\n");
    printf("║     FASE 5 — MODUL 1: Optimasi Performa untuk ML          ║\n");
    printf("║                                                            ║\n");
    printf("╚════════════════════════════════════════════════════════════╝\n\n");

    srand(42);

    demo_cache_optimization();
    demo_simd();
    demo_multithreading();
    demo_profiling_guide();

    printf("╔════════════════════════════════════════════════════════════╗\n");
    printf("║  🎉 MODUL 1 SELESAI                                        ║\n");
    printf("╠════════════════════════════════════════════════════════════╣\n");
    printf("║  Next: ../06-deep-learning-c/01_neural_net_scratch.c       ║\n");
    printf("╚════════════════════════════════════════════════════════════╝\n");

    return 0;
}

/*
 * =============================================================================
 * 📝 EXERCISE
 * =============================================================================
 *
 * ⭐ Exercise 1 — MEDIUM:
 *     Implement SIMD version of matrix-vector multiply.
 *     Compare speedup vs scalar version.
 *
 *     💡 HINT:
 *       - Load 8 elements dari matrix row dan vector.
 *       - FMA accumulate.
 *       - Handle tail elements.
 *       - Expected: 4-8x speedup.
 *
 * ⭐⭐ Exercise 2 — MEDIUM:
 *     Implement tiled/blocked matrix multiply dengan ukuran tile
 *     yang bisa dikonfigurasi. Benchmark berbagai tile sizes
 *     (16, 32, 64, 128) dan temukan optimal untuk CPU kamu.
 *
 *     💡 HINT:
 *       - BLOCK size = parameter fungsi.
 *       - Ukur L1 cache size dengan `lscpu` atau `sysctl`.
 *       - Optimal tile = sekitar sqrt(L1_cache_size / 3 / sizeof(float)).
 *
 * ⭐⭐⭐ Exercise 3 — HARD:
 *     Parallelize gradient descent training loop:
 *       - Setiap thread hitung gradient pada batch berbeda
 *       - Accumulate gradients (gunakan reduction)
 *       - Update weights sekali
 *
 *     💡 HINT:
 *       - #pragma omp parallel for reduction(+:dw[:d]).
 *       - Data race → hasil tidak deterministik.
 *       - Reduction menjumlahkan dw dari semua thread.
 *
 * ⭐⭐⭐ Exercise 4 — EXPERT:
 *     Implement memory prefetching menggunakan __builtin_prefetch()
 *     untuk matrix operations. Benchmark improvement.
 *
 *     💡 HINT:
 *       - Prefetch data yang akan dipakai beberapa iterasi ke depan.
 *       - __builtin_prefetch(&A[(i+8)*N + k], 0, 3).
 *       - Jangan prefetch terlalu jauh → cache pollution.
 *
 * =============================================================================
 * 🏆 CHALLENGE (EXPERT):
 *     Optimize seluruh ML pipeline kamu (dari Fase 4):
 *       1. Profile dan identifikasi bottleneck
 *       2. Terapkan cache optimization pada matrix ops
 *       3. Tambahkan SIMD untuk dot product dan activations
 *       4. Parallelize training loop dengan OpenMP
 *       5. Bandingkan total training time sebelum dan sesudah
 *       6. Target: minimal 10x speedup
 *
 *     💡 HINT:
 *       - Mulai dari profiling → jangan asumsi bottleneck.
 *       - Biasanya bottleneck di matrix multiplication.
 *       - Combine semua teknik: cache + SIMD + multithreading.
 * =============================================================================
 */
