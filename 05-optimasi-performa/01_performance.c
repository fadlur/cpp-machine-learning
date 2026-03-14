/*
 * =============================================================================
 * FASE 5 — MODUL 1: OPTIMASI PERFORMA - SIMD, CACHE, DAN MULTITHREADING
 * =============================================================================
 *
 * Ini yang membedakan "code yang jalan" vs "code yang CEPAT".
 * Di ML production, perbedaan bisa 10-100x!
 *
 * Tiga level optimasi:
 * 1. Algorithmic: O(n^3) -> O(n^2.37) untuk matrix multiply
 * 2. Memory: Cache-friendly access patterns
 * 3. Hardware: SIMD, multithreading, GPU
 *
 * Analogi Teknik Elektro:
 * - SIMD = pipelining di FPGA (process multiple data per clock)
 * - Cache = register file vs RAM di microcontroller
 * - Multithreading = multi-core MCU
 *
 * COMPILE:
 * gcc -Wall -Wextra -std=c11 -O2 -mavx2 -fopenmp -o optimize \
 *     01_performance.c -lm -lpthread
 *
 * Catatan: -mavx2 mengaktifkan SIMD instructions
 *          -fopenmp mengaktifkan OpenMP multithreading
 *
 * =============================================================================
 */

#define _POSIX_C_SOURCE 199309L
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
 * BAGIAN 1: Cache Optimization
 * =========================================================================
 * CPU cache hierarchy:
 *
 *   L1 Cache (~32KB, ~1ns)     <- SANGAT cepat, tapi kecil
 *   L2 Cache (~256KB, ~5ns)    <- Cukup cepat
 *   L3 Cache (~8MB, ~20ns)     <- Shared antar core
 *   RAM (~GB, ~100ns)          <- 100x lebih lambat dari L1!
 *
 * Cache line = 64 bytes = 16 floats atau 8 doubles.
 * Akses sequential = cache hit (cepat)
 * Akses random = cache miss (lambat)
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
    int BLOCK = 32;  /* Sesuaikan dengan L1 cache size */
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
    printf("=== BAGIAN 1: Cache Optimization ===\n\n");

    int sizes[] = {128, 256, 512};
    int n_sizes = 3;

    for (int s = 0; s < n_sizes; s++) {
        int N = sizes[s];
        float *A = (float *)malloc(N * N * sizeof(float));
        float *B = (float *)malloc(N * N * sizeof(float));
        float *C = (float *)malloc(N * N * sizeof(float));

        /* Random init */
        for (int i = 0; i < N * N; i++) {
            A[i] = (float)rand() / RAND_MAX;
            B[i] = (float)rand() / RAND_MAX;
        }

        printf("Matrix size: %d x %d\n", N, N);

        /* ijk */
        double t = get_time();
        matmul_ijk(A, B, C, N);
        double time_ijk = get_time() - t;
        float check_ijk = C[0];
        printf("  ijk (naive):   %.4f sec\n", time_ijk);

        /* ikj */
        t = get_time();
        matmul_ikj(A, B, C, N);
        double time_ikj = get_time() - t;
        printf("  ikj (cache):   %.4f sec (%.1fx speedup)\n",
               time_ikj, time_ijk / time_ikj);

        /* blocked */
        t = get_time();
        matmul_blocked(A, B, C, N);
        double time_block = get_time() - t;
        printf("  blocked:       %.4f sec (%.1fx speedup)\n",
               time_block, time_ijk / time_block);

        printf("  Verification: C[0] = %.4f (ijk) vs %.4f (blocked)\n\n",
               check_ijk, C[0]);

        free(A); free(B); free(C);
    }
}

/* =========================================================================
 * BAGIAN 2: SIMD (Single Instruction, Multiple Data)
 * =========================================================================
 *
 * SIMD memproses BEBERAPA data sekaligus:
 *
 * Scalar:  a[0]+b[0], a[1]+b[1], a[2]+b[2], a[3]+b[3]  (4 instruksi)
 * SSE:     {a[0],a[1],a[2],a[3]} + {b[0],b[1],b[2],b[3]}  (1 instruksi!)
 * AVX:     8 floats sekaligus
 * AVX-512: 16 floats sekaligus
 *
 * Analogi: SIMD = DSP unit di embedded processor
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
    __m256 sum = _mm256_setzero_ps();  /* 8 zeros */

    int i;
    for (i = 0; i <= n - 8; i += 8) {
        __m256 va = _mm256_loadu_ps(&a[i]);  /* Load 8 floats from a */
        __m256 vb = _mm256_loadu_ps(&b[i]);  /* Load 8 floats from b */
        sum = _mm256_fmadd_ps(va, vb, sum);  /* sum += a * b (fused multiply-add) */
    }

    /* Horizontal sum */
    float result[8];
    _mm256_storeu_ps(result, sum);
    float total = 0.0f;
    for (int j = 0; j < 8; j++) total += result[j];

    /* Handle remaining elements */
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
        v = _mm256_max_ps(v, zero);  /* max(x, 0) = ReLU */
        _mm256_storeu_ps(&data[i], v);
    }
    for (; i < n; i++) {
        data[i] = data[i] > 0 ? data[i] : 0;
    }
}
#endif

void demo_simd(void) {
    printf("=== BAGIAN 2: SIMD Optimization ===\n\n");

    int n = 10000000;  /* 10M elements */
    float *a = (float *)aligned_alloc(32, n * sizeof(float));
    float *b = (float *)aligned_alloc(32, n * sizeof(float));

    for (int i = 0; i < n; i++) {
        a[i] = (float)rand() / RAND_MAX;
        b[i] = (float)rand() / RAND_MAX;
    }

    printf("Dot product (%d elements):\n", n);

    /* Scalar */
    double t = get_time();
    float result_scalar = dot_scalar(a, b, n);
    double time_scalar = get_time() - t;
    printf("  Scalar: result=%.4f, time=%.4f sec\n", result_scalar, time_scalar);

    /* AVX2 */
    #if HAS_AVX2
    t = get_time();
    float result_avx = dot_avx2(a, b, n);
    double time_avx = get_time() - t;
    printf("  AVX2:   result=%.4f, time=%.4f sec (%.1fx speedup)\n",
           result_avx, time_avx, time_scalar / time_avx);
    #else
    printf("  AVX2:   not available (compile with -mavx2)\n");
    #endif

    /* ReLU benchmark */
    printf("\nReLU activation (%d elements):\n", n);
    float *data_copy = (float *)aligned_alloc(32, n * sizeof(float));

    /* Scalar ReLU */
    for (int i = 0; i < n; i++) data_copy[i] = a[i] - 0.5f;
    t = get_time();
    relu_scalar(data_copy, n);
    double relu_scalar_time = get_time() - t;
    printf("  Scalar: %.4f sec\n", relu_scalar_time);

    /* AVX2 ReLU */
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
}

/* =========================================================================
 * BAGIAN 3: Multithreading dengan OpenMP
 * =========================================================================
 * OpenMP = cara paling mudah untuk parallelize loop di C/C++.
 * Tambahkan satu baris pragma dan loop berjalan di multiple threads.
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

/* Parallel vector operations (common in ML) */
void parallel_sigmoid(float *output, const float *input, int n) {
    #if HAS_OPENMP
    #pragma omp parallel for schedule(static)
    #endif
    for (int i = 0; i < n; i++) {
        output[i] = 1.0f / (1.0f + expf(-input[i]));
    }
}

void demo_multithreading(void) {
    printf("=== BAGIAN 3: Multithreading (OpenMP) ===\n\n");

    #if HAS_OPENMP
    printf("OpenMP available, max threads: %d\n\n", omp_get_max_threads());
    #else
    printf("OpenMP not available. Compile with -fopenmp\n");
    printf("Showing single-threaded results.\n\n");
    #endif

    int N = 512;
    float *A = (float *)malloc(N * N * sizeof(float));
    float *B = (float *)malloc(N * N * sizeof(float));
    float *C = (float *)malloc(N * N * sizeof(float));

    for (int i = 0; i < N * N; i++) {
        A[i] = (float)rand() / RAND_MAX;
        B[i] = (float)rand() / RAND_MAX;
    }

    printf("Matrix multiply %dx%d:\n", N, N);

    /* Single-threaded */
    double t = get_time();
    matmul_ikj(A, B, C, N);
    double time_single = get_time() - t;
    printf("  Single-thread: %.4f sec\n", time_single);

    /* Multi-threaded */
    t = get_time();
    matmul_parallel(A, B, C, N);
    double time_parallel = get_time() - t;
    printf("  Multi-thread:  %.4f sec (%.1fx speedup)\n\n",
           time_parallel, time_single / time_parallel);

    /* Sigmoid benchmark */
    int vec_n = 10000000;
    float *input = (float *)malloc(vec_n * sizeof(float));
    float *output = (float *)malloc(vec_n * sizeof(float));
    for (int i = 0; i < vec_n; i++) input[i] = (float)rand() / RAND_MAX * 10 - 5;

    printf("Sigmoid activation (%d elements):\n", vec_n);
    t = get_time();
    for (int i = 0; i < vec_n; i++)
        output[i] = 1.0f / (1.0f + expf(-input[i]));
    double time_seq = get_time() - t;
    printf("  Sequential: %.4f sec\n", time_seq);

    t = get_time();
    parallel_sigmoid(output, input, vec_n);
    double time_par = get_time() - t;
    printf("  Parallel:   %.4f sec (%.1fx speedup)\n",
           time_par, time_seq / time_par);

    free(A); free(B); free(C);
    free(input); free(output);
    printf("\n");
}

/* =========================================================================
 * BAGIAN 4: Profiling Guide
 * =========================================================================
 */

void demo_profiling_guide(void) {
    printf("=== BAGIAN 4: Profiling Guide ===\n\n");

    printf("Tools untuk profiling code C/C++ kamu:\n\n");

    printf("1. perf (Linux performance counters):\n");
    printf("   $ perf stat ./program\n");
    printf("   -> Total cycles, instructions, cache misses\n\n");

    printf("2. perf record + report:\n");
    printf("   $ perf record -g ./program\n");
    printf("   $ perf report\n");
    printf("   -> Function-level hotspot analysis\n\n");

    printf("3. valgrind --tool=cachegrind:\n");
    printf("   $ valgrind --tool=cachegrind ./program\n");
    printf("   -> Cache miss analysis per function\n\n");

    printf("4. gprof:\n");
    printf("   $ gcc -pg -o program file.c  # compile with -pg\n");
    printf("   $ ./program\n");
    printf("   $ gprof program gmon.out\n");
    printf("   -> Flat profile dan call graph\n\n");

    printf("5. Time measurement (yang kita pakai):\n");
    printf("   clock_gettime(CLOCK_MONOTONIC, ...)\n");
    printf("   -> Wall-clock time per section\n\n");

    printf("Workflow optimasi:\n");
    printf("  1. Profile DULU -> temukan bottleneck\n");
    printf("  2. Optimize bottleneck -> ukur improvement\n");
    printf("  3. Jangan optimize yang sudah cepat!\n");
    printf("  \"Premature optimization is the root of all evil\" - Knuth\n\n");
}

/* =========================================================================
 * MAIN
 * =========================================================================
 */

int main(void) {
    printf("============================================================\n");
    printf("  FASE 5: Optimasi Performa untuk ML\n");
    printf("============================================================\n\n");

    srand(42);

    demo_cache_optimization();
    demo_simd();
    demo_multithreading();
    demo_profiling_guide();

    printf("============================================================\n");
    printf("  FASE 5 SELESAI\n");
    printf("============================================================\n");
    printf("Next: ../06-deep-learning-c/01_neural_net_scratch.c\n");

    return 0;
}

/*
 * =============================================================================
 * EXERCISE
 * =============================================================================
 *
 * Exercise 1: Implement SIMD version of matrix-vector multiply.
 *             Compare speedup vs scalar version.
 *
 * Exercise 2: Implement tiled/blocked matrix multiply dengan ukuran
 *             tile yang bisa dikonfigurasi. Benchmark berbagai tile sizes
 *             (16, 32, 64, 128) dan temukan optimal untuk CPU kamu.
 *
 * Exercise 3: Parallelize gradient descent training loop:
 *             - Setiap thread hitung gradient pada batch berbeda
 *             - Accumulate gradients (gunakan reduction)
 *             - Update weights sekali
 *
 * Exercise 4: Implement memory prefetching menggunakan __builtin_prefetch()
 *             untuk matrix operations. Benchmark improvement.
 *
 * =============================================================================
 * CHALLENGE: Optimize seluruh ML pipeline kamu (dari Fase 4):
 *            1. Profile dan identifikasi bottleneck
 *            2. Terapkan cache optimization pada matrix ops
 *            3. Tambahkan SIMD untuk dot product dan activations
 *            4. Parallelize training loop dengan OpenMP
 *            5. Bandingkan total training time sebelum dan sesudah
 *            6. Target: minimal 10x speedup
 * =============================================================================
 */
