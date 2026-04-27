/*
 * =============================================================================
 * FASE 3 — MODUL 1: LINEAR ALGEBRA DI C
 * =============================================================================
 *
 * 🎯 TUJUAN: Menguasai operasi matrix/vector dari nol —
 *            karena linear algebra adalah BAHASA dari machine learning.
 *
 * 📋 DAFTAR ISI:
 *   Bagian 1 & 2: Operasi Matrix Dasar & Multiply .... [~baris 80]
 *   Bagian 3: Vector Operations ...................... [~baris 250]
 *   Bagian 4: Solving Linear Systems (Gauss) ......... [~baris 340]
 *   Bagian 5: Eigenvalue & Eigenvector ............... [~baris 490]
 *   Exercise & Challenge ............................. [~baris 620]
 *
 * ⏱️  ESTIMASI WAKTU: 90–120 menit
 *
 * 🧠 ANALOGI UTAMA:
 *   - Matrix          = spreadsheet angka (rows × cols)
 *   - Vector          = baris/kolom tunggal di spreadsheet
 *   - Matrix multiply = kombinasi linear dari baris dan kolom
 *   - Gaussian elim   = menyederhanakan sistem persamaan
 *   - Eigenvector     = "arah alami" yang tidak berubah oleh transformasi
 *
 *   Analogi Teknik Elektro:
 *   - State-space: x(t+1) = Ax(t) + Bu(t) → PERSIS neural network layer
 *   - DFT/FFT:     matrix operation pada sinyal
 *   - Filter:      convolution = matrix multiply dengan Toeplitz matrix
 *
 *   Analogi Backend:
 *   - Matrix = tabel database (rows = records, cols = fields)
 *   - Dot product = INNER JOIN dengan weighted aggregation
 *   - Transpose   = pivot table
 *
 * 🎯 KENAPA PENTING UNTUK ML?
 *   Neural Network forward pass: y = activation(W @ x + b)
 *   → Ini cuma matrix multiply + vector add + element-wise function!
 *
 * COMPILE:
 *   gcc -Wall -Wextra -std=c11 -O2 -o linalg 01_linear_algebra.c -lm
 *   ./linalg
 *
 * CHECK MEMORY:
 *   valgrind --leak-check=full ./linalg
 *
 * =============================================================================
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>
#include <stdbool.h>
#include <time.h>

/* =========================================================================
 * MATRIX STRUCT — Foundation Semua Operasi
 * =========================================================================
 * Kita pakai flat array (row-major) untuk semua matrix.
 *
 * 📊 ROW-MAJOR vs COLUMN-MAJOR:
 *
 *   Row-major (C/C++/Python): elemen per BARIS disimpan berurutan
 *     Matrix: [[1, 2, 3],    Memory: [1, 2, 3, 4, 5, 6]
 *              [4, 5, 6]]    Index:   0  1  2  3  4  5
 *                            Access:  M[i][j] = data[i * cols + j]
 *
 *   Column-major (Fortran/MATLAB/Julia): elemen per KOLOM disimpan berurutan
 *     Matrix: [[1, 2, 3],    Memory: [1, 4, 2, 5, 3, 6]
 *              [4, 5, 6]]    Access:  M[i][j] = data[j * rows + i]
 *
 *   ⚠️  BLAS/LAPACK menggunakan column-major (dari Fortran).
 *       Kalau kamu link ke BLAS, perlu transpose atau adjust indexing.
 *
 * 🎯 KENAPA ROW-MAJOR DI C?
 *   - Lebih intuitif: nested loop i, j → sequential access di memory.
 *   - Cache-friendly untuk row-wise operations.
 *   - Consistent dengan array 2D di C: arr[i][j].
 */

typedef struct {
    double *data;  /* flat array: row-major layout */
    int rows;
    int cols;
} Mat;

/* === Constructor / Destructor === */

Mat mat_create(int rows, int cols) {
    Mat m;
    m.rows = rows;
    m.cols = cols;
    m.data = (double *)calloc(rows * cols, sizeof(double));
    if (!m.data) {
        fprintf(stderr, "ERROR: mat_create gagal (%dx%d)\n", rows, cols);
        exit(EXIT_FAILURE);
    }
    return m;
}

void mat_free(Mat *m) {
    free(m->data);
    m->data = NULL;
    m->rows = 0;
    m->cols = 0;
}

/* === Element Access === */

static inline double mat_at(const Mat *m, int i, int j) {
    return m->data[i * m->cols + j];
}

static inline void mat_set(Mat *m, int i, int j, double val) {
    m->data[i * m->cols + j] = val;
}

/* === Utility === */

Mat mat_from_array(int rows, int cols, const double *data) {
    Mat m = mat_create(rows, cols);
    memcpy(m.data, data, rows * cols * sizeof(double));
    return m;
}

Mat mat_zeros(int rows, int cols) {
    return mat_create(rows, cols);  /* calloc sudah zero-init */
}

Mat mat_ones(int rows, int cols) {
    Mat m = mat_create(rows, cols);
    for (int i = 0; i < rows * cols; i++) m.data[i] = 1.0;
    return m;
}

Mat mat_identity(int n) {
    Mat m = mat_create(n, n);
    for (int i = 0; i < n; i++) mat_set(&m, i, i, 1.0);
    return m;
}

Mat mat_random(int rows, int cols, double min, double max) {
    Mat m = mat_create(rows, cols);
    for (int i = 0; i < rows * cols; i++) {
        m.data[i] = min + (double)rand() / RAND_MAX * (max - min);
    }
    return m;
}

void mat_print(const Mat *m, const char *name) {
    printf("%s (%dx%d):\n", name, m->rows, m->cols);
    for (int i = 0; i < m->rows; i++) {
        printf("  [");
        for (int j = 0; j < m->cols; j++) {
            printf(" %8.4f", mat_at(m, i, j));
        }
        printf(" ]\n");
    }
}

/* =========================================================================
 * BAGIAN 1: OPERASI DASAR MATRIX
 * =========================================================================
 * Operasi element-wise: add, sub, scale, Hadamard (element-wise multiply).
 *
 * 🎯 DI ML:
 *   - mat_add: residual connection (skip connection) di ResNet
 *   - mat_scale: learning rate * gradient (weight update)
 *   - mat_hadamard: dropout mask * activations, attention weights
 *   - mat_transpose: swap rows/cols untuk matrix multiply alignment
 */

Mat mat_add(const Mat *a, const Mat *b) {
    if (a->rows != b->rows || a->cols != b->cols) {
        fprintf(stderr, "ERROR: mat_add dimension mismatch\n");
        exit(EXIT_FAILURE);
    }
    Mat c = mat_create(a->rows, a->cols);
    for (int i = 0; i < a->rows * a->cols; i++) {
        c.data[i] = a->data[i] + b->data[i];
    }
    return c;
}

Mat mat_sub(const Mat *a, const Mat *b) {
    if (a->rows != b->rows || a->cols != b->cols) {
        fprintf(stderr, "ERROR: mat_sub dimension mismatch\n");
        exit(EXIT_FAILURE);
    }
    Mat c = mat_create(a->rows, a->cols);
    for (int i = 0; i < a->rows * a->cols; i++) {
        c.data[i] = a->data[i] - b->data[i];
    }
    return c;
}

Mat mat_scale(const Mat *a, double scalar) {
    Mat c = mat_create(a->rows, a->cols);
    for (int i = 0; i < a->rows * a->cols; i++) {
        c.data[i] = a->data[i] * scalar;
    }
    return c;
}

/* Element-wise multiply (Hadamard product) */
Mat mat_hadamard(const Mat *a, const Mat *b) {
    if (a->rows != b->rows || a->cols != b->cols) {
        fprintf(stderr, "ERROR: mat_hadamard dimension mismatch\n");
        exit(EXIT_FAILURE);
    }
    Mat c = mat_create(a->rows, a->cols);
    for (int i = 0; i < a->rows * a->cols; i++) {
        c.data[i] = a->data[i] * b->data[i];
    }
    return c;
}

Mat mat_transpose(const Mat *a) {
    Mat t = mat_create(a->cols, a->rows);
    for (int i = 0; i < a->rows; i++) {
        for (int j = 0; j < a->cols; j++) {
            mat_set(&t, j, i, mat_at(a, i, j));
        }
    }
    return t;
}

/* =========================================================================
 * BAGIAN 2: MATRIX MULTIPLY — OPERASI PALING PENTING DI ML
 * =========================================================================
 *
 * C = A @ B
 * C[i][j] = sum(A[i][k] * B[k][j]) for k = 0..K
 *
 * Dimensi: (M x K) @ (K x N) = (M x N)
 *
 * Complexity: O(M * N * K)
 *
 * 🎯 DI NEURAL NETWORK:
 *   - M = batch size (jumlah sample dalam 1 batch)
 *   - K = input features (dimensi input)
 *   - N = output features (jumlah neuron di layer)
 *   - C = output activations sebelum nonlinearity
 *
 * 💡 CACHE OPTIMIZATION:
 *   Loop order ikj lebih cepat dari ijk karena akses memory sequential.
 *   Lihat penjelasan di mat_multiply_fast() di bawah.
 */

Mat mat_multiply(const Mat *a, const Mat *b) {
    if (a->cols != b->rows) {
        fprintf(stderr, "ERROR: mat_multiply dimension mismatch: (%dx%d) * (%dx%d)\n",
                a->rows, a->cols, b->rows, b->cols);
        exit(EXIT_FAILURE);
    }

    Mat c = mat_create(a->rows, b->cols);

    for (int i = 0; i < a->rows; i++) {
        for (int j = 0; j < b->cols; j++) {
            double sum = 0.0;
            for (int k = 0; k < a->cols; k++) {
                sum += mat_at(a, i, k) * mat_at(b, k, j);
            }
            mat_set(&c, i, j, sum);
        }
    }

    return c;
}

/* Versi cache-friendly: ikj loop order */
Mat mat_multiply_fast(const Mat *a, const Mat *b) {
    if (a->cols != b->rows) {
        fprintf(stderr, "ERROR: mat_multiply_fast dimension mismatch\n");
        exit(EXIT_FAILURE);
    }

    Mat c = mat_zeros(a->rows, b->cols);

    /* ═══════════════════════════════════════════════════════════════════════
     * KENAPA ikj LEBIH CEPAT DARI ijk?
     * ═══════════════════════════════════════════════════════════════════════
     *
     * ijk order (naive):
     *   for i:
     *     for j:
     *       for k:
     *         sum += A[i][k] * B[k][j]
     *   - A[i][k] dengan k changing → sequential access ✅
     *   - B[k][j] dengan k changing → stride = cols (cache miss!) ❌
     *   - C[i][j] fixed per inner loop → OK
     *
     * ikj order (optimized):
     *   for i:
     *     for k:
     *       a_ik = A[i][k]
     *       for j:
     *         C[i][j] += a_ik * B[k][j]
     *   - A[i][k] fixed per inner loop → register
     *   - B[k][j] dengan j changing → sequential access ✅
     *   - C[i][j] dengan j changing → sequential access ✅
     *
     * Result: 2-5x speedup untuk matrix besar!
     */

    for (int i = 0; i < a->rows; i++) {
        for (int k = 0; k < a->cols; k++) {
            double a_ik = mat_at(a, i, k);
            for (int j = 0; j < b->cols; j++) {
                c.data[i * c.cols + j] += a_ik * mat_at(b, k, j);
            }
        }
    }

    return c;
}

void demo_basic_operations(void) {
    printf("╔════════════════════════════════════════════════════════════╗\n");
    printf("║  BAGIAN 1 & 2: Operasi Matrix Dasar & Multiply            ║\n");
    printf("╚════════════════════════════════════════════════════════════╝\n\n");

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 1: Definisi matrix A dan B
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("STEP 1 — Definisi matrix:\n\n");

    double a_data[] = {1, 2, 3, 4, 5, 6};
    double b_data[] = {7, 8, 9, 10, 11, 12};

    Mat a = mat_from_array(2, 3, a_data);
    Mat b = mat_from_array(3, 2, b_data);

    mat_print(&a, "A");
    printf("\n");
    mat_print(&b, "B");
    printf("\n");

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 2: Matrix multiply A @ B
     * ═══════════════════════════════════════════════════════════════════════
     *
     *   A (2x3)        B (3x2)        C (2x2)
     *   ┌         ┐    ┌       ┐      ┌           ┐
     *   │ 1  2  3 │    │ 7   8 │      │ 58   64   │
     *   │ 4  5  6 │ @  │ 9  10 │  =   │ 139  154  │
     *   └         ┘    │ 11 12 │      └           ┘
     *                  └       ┘
     *
     *   C[0][0] = 1*7 + 2*9 + 3*11 = 7 + 18 + 33 = 58
     *   C[0][1] = 1*8 + 2*10 + 3*12 = 8 + 20 + 36 = 64
     *   C[1][0] = 4*7 + 5*9 + 6*11 = 28 + 45 + 66 = 139
     *   C[1][1] = 4*8 + 5*10 + 6*12 = 32 + 50 + 72 = 154
     */
    printf("STEP 2 — Matrix multiply (A @ B = C):\n");
    printf("  Dimensi: (%dx%d) @ (%dx%d) = (%dx%d)\n\n",
           a.rows, a.cols, b.rows, b.cols, a.rows, b.cols);

    Mat c = mat_multiply(&a, &b);
    mat_print(&c, "A * B");
    printf("\n");

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 3: Transpose
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("STEP 3 — Transpose:\n\n");

    Mat at = mat_transpose(&a);
    mat_print(&at, "A^T");
    printf("\n");

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 4: Benchmark — ijk vs ikj loop order
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("STEP 4 — Benchmark: ijk vs ikj loop order (200x200):\n\n");

    int size = 200;
    Mat big_a = mat_random(size, size, -1, 1);
    Mat big_b = mat_random(size, size, -1, 1);

    clock_t start = clock();
    Mat c1 = mat_multiply(&big_a, &big_b);
    double time_ijk = (double)(clock() - start) / CLOCKS_PER_SEC;

    start = clock();
    Mat c2 = mat_multiply_fast(&big_a, &big_b);
    double time_ikj = (double)(clock() - start) / CLOCKS_PER_SEC;

    printf("  ijk (naive):  %.4f sec\n", time_ijk);
    printf("  ikj (cached): %.4f sec\n", time_ikj);
    if (time_ikj > 0) {
        printf("  Speedup: %.2fx\n", time_ijk / time_ikj);
    }
    printf("\n  💡 ikj lebih cepat karena akses memory sequential → cache hit!\n\n");

    mat_free(&a); mat_free(&b); mat_free(&c);
    mat_free(&at);
    mat_free(&big_a); mat_free(&big_b);
    mat_free(&c1); mat_free(&c2);

    /* ═══════════════════════════════════════════════════════════════════════
     * 📌 SUMMARY BAGIAN 1 & 2
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("┌────────────────────────────────────────────────────────────┐\n");
    printf("│  📌 SUMMARY                                                │\n");
    printf("│  • Matrix multiply: C[i,j] = sum_k(A[i,k] * B[k,j]).       │\n");
    printf("│  • Dimensi: (MxK) @ (KxN) = (MxN).                         │\n");
    printf("│  • Complexity: O(M * N * K).                               │\n");
    printf("│  • Loop order ikj 2-5x lebih cepat dari ijk (cache-friendly)│\n");
    printf("│  • Transpose: C[j,i] = A[i,j].                             │\n");
    printf("│  • Hadamard: element-wise multiply (misal: dropout mask).  │\n");
    printf("└────────────────────────────────────────────────────────────┘\n\n");

    /* ⚠️ COMMON PITFALLS */
    printf("⚠️  COMMON PITFALLS:\n");
    printf("   1. Dimensi mismatch: A.cols != B.rows → crash.\n");
    printf("   2. Lupa mat_free untuk hasil mat_multiply → memory leak.\n");
    printf("   3. Shallow copy: Mat d = c; → d.data dan c.data SAMA.\n");
    printf("   4. mat_multiply return Mat by value (OK di C, copy struct).\n");
    printf("      Tapi data pointer SAMA? Tidak, mat_create alloc baru.\n\n");

    printf("🐛 DEBUG TIP: Kalau hasil multiply aneh, cek loop order dan index.\n");
    printf("   Verifikasi dengan matrix kecil (2x2 atau 2x3).\n\n");

    /* ⏸️ CHECKPOINT */
    printf("⏸️  CHECKPOINT: Pastikan A*B = [[58,64],[139,154]].\n");
    printf("   Kalau tidak, cek mat_multiply — mungkin index salah!\n\n");
}


/* =========================================================================
 * BAGIAN 3: VECTOR OPERATIONS
 * =========================================================================
 * Vector = matrix 1D (1 kolom atau 1 baris).
 * Operasi vector fundamental untuk ML:
 *   - Dot product: similarity antara dua vector
 *   - Norm (L2): panjang vector
 *   - Cosine similarity: similarity normalized (range [-1, 1])
 *
 * 🎯 DI ML:
 *   - Dot product: attention mechanism (Query @ Key^T)
 *   - Cosine similarity: word embeddings similarity, recommendation
 *   - Norm: regularization (L2 penalty), gradient clipping
 *
 *   Analogi Backend:
 *   - Dot product = INNER JOIN dengan weighted sum
 *   - Cosine similarity = similarity search (Elasticsearch, FAISS)
 */

double vec_dot(const double *a, const double *b, int n) {
    double sum = 0.0;
    for (int i = 0; i < n; i++) {
        sum += a[i] * b[i];
    }
    return sum;
}

double vec_norm(const double *a, int n) {
    return sqrt(vec_dot(a, a, n));
}

double vec_cosine_similarity(const double *a, const double *b, int n) {
    double dot = vec_dot(a, b, n);
    double norm_a = vec_norm(a, n);
    double norm_b = vec_norm(b, n);
    if (norm_a < 1e-10 || norm_b < 1e-10) return 0.0;
    return dot / (norm_a * norm_b);
}

void demo_vector_operations(void) {
    printf("╔════════════════════════════════════════════════════════════╗\n");
    printf("║  BAGIAN 3: Vector Operations                              ║\n");
    printf("╚════════════════════════════════════════════════════════════╝\n\n");

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 1: Cosine Similarity — Word Embedding Analogy
     * ═══════════════════════════════════════════════════════════════════════
     *   Di NLP, word embeddings adalah vector di high-dimensional space.
     *   Kata yang semantik mirip punya vector yang dekat (cosine ≈ 1).
     */
    printf("STEP 1 — Cosine Similarity (word embedding analogy):\n\n");

    double king[]  = {0.50, 0.68, -0.12, 0.89, 0.34};
    double queen[] = {0.48, 0.72, -0.10, 0.85, 0.38};
    double car[]   = {-0.30, 0.10, 0.95, -0.20, -0.15};
    int dim = 5;

    printf("  king  vs queen = %.4f  ← semantically similar ✅\n",
           vec_cosine_similarity(king, queen, dim));
    printf("  king  vs car   = %.4f  ← different category ❌\n",
           vec_cosine_similarity(king, car, dim));
    printf("  queen vs car   = %.4f  ← different category ❌\n\n",
           vec_cosine_similarity(queen, car, dim));

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 2: Dot Product sebagai similarity measure
     * ═══════════════════════════════════════════════════════════════════════
     *   Dot product = norm_a * norm_b * cosine_similarity
     *   Lebih besar untuk vector panjang, meski angle sama.
     */
    printf("STEP 2 — Dot Product:\n\n");

    printf("  king . queen = %.4f\n", vec_dot(king, queen, dim));
    printf("  king . car   = %.4f\n\n", vec_dot(king, car, dim));

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 3: L2 Norm — panjang vector
     * ═══════════════════════════════════════════════════════════════════════
     *   Norm = sqrt(sum(x_i^2))
     *   Di ML: L2 regularization = penalty untuk weight yang terlalu besar.
     */
    printf("STEP 3 — L2 Norms:\n\n");

    printf("  ||king||  = %.4f\n", vec_norm(king, dim));
    printf("  ||queen|| = %.4f\n", vec_norm(queen, dim));
    printf("  ||car||   = %.4f\n\n", vec_norm(car, dim));

    /* ═══════════════════════════════════════════════════════════════════════
     * 📌 SUMMARY BAGIAN 3
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("┌────────────────────────────────────────────────────────────┐\n");
    printf("│  📌 SUMMARY                                                │\n");
    printf("│  • dot(a, b) = sum(a[i] * b[i])                            │\n");
    printf("│  • norm(a) = sqrt(dot(a, a))                               │\n");
    printf("│  • cosine(a, b) = dot(a, b) / (norm(a) * norm(b))         │\n");
    printf("│  • Cosine range: [-1, 1]. 1 = identical, 0 = orthogonal.   │\n");
    printf("│  • Di ML: attention, similarity search, regularization.    │\n");
    printf("└────────────────────────────────────────────────────────────┘\n\n");

    /* ⚠️ COMMON PITFALLS */
    printf("⚠️  COMMON PITFALLS:\n");
    printf("   1. Divide by zero di cosine similarity (kalau norm ≈ 0).\n");
    printf("   2. Confuse dot product dengan cosine — dot sensitif terhadap panjang.\n");
    printf("   3. Lupa cek dimensi vector sebelum dot product.\n\n");

    /* ⏸️ CHECKPOINT */
    printf("⏸️  CHECKPOINT: king vs queen harus > 0.95 (sangat mirip).\n");
    printf("   king vs car harus < 0 (tidak mirip).\n\n");
}

/* =========================================================================
 * BAGIAN 4: SOLVING LINEAR SYSTEMS (GAUSSIAN ELIMINATION)
 * =========================================================================
 * Menyelesaikan Ax = b
 *
 * 🎯 DI ML:
 *   - Linear regression closed form: w = (X^T X)^(-1) X^T y
 *   - Normal equations: (X^T X) w = X^T y
 *   - Solving Ax = b = langkah utama di normal equations
 *
 * 🔄 CARA KERJA GAUSSIAN ELIMINATION:
 *   1. Forward elimination: ubah A jadi upper triangular
 *   2. Back substitution: solve dari bawah ke atas
 *
 *   Visualisasi (3x3):
 *   ┌           ┐      ┌           ┐
 *   │ a b c | d │  →   │ a b c | d │
 *   │ e f g | h │  →   │ 0 f' g'| h'│
 *   │ i j k | l │  →   │ 0 0  k''|l''│
 *   └           ┘      └           ┘
 *                          ↑ upper triangular
 *
 *   Partial pivoting: tukar baris untuk memastikan pivot terbesar di atas.
 *   Ini meningkatkan numerical stability.
 *
 *   Analogi Teknik Elektro:
 *   Gaussian elimination = reduksi mesh circuit untuk solve node voltages.
 */

/* Solve Ax = b menggunakan Gaussian Elimination with Partial Pivoting */
int mat_solve(const Mat *A, const double *b, double *x) {
    int n = A->rows;
    if (A->rows != A->cols) {
        fprintf(stderr, "ERROR: mat_solve requires square matrix\n");
        return -1;
    }

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 1: Buat augmented matrix [A | b]
     * ═══════════════════════════════════════════════════════════════════════
     */
    Mat aug = mat_create(n, n + 1);
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            mat_set(&aug, i, j, mat_at(A, i, j));
        }
        mat_set(&aug, i, n, b[i]);
    }

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 2: Forward elimination with partial pivoting
     * ═══════════════════════════════════════════════════════════════════════
     */
    for (int col = 0; col < n; col++) {
        /* Cari pivot (baris dengan nilai absolut terbesar di kolom ini) */
        int max_row = col;
        double max_val = fabs(mat_at(&aug, col, col));
        for (int row = col + 1; row < n; row++) {
            double val = fabs(mat_at(&aug, row, col));
            if (val > max_val) {
                max_val = val;
                max_row = row;
            }
        }

        /* Cek singularity */
        if (max_val < 1e-12) {
            fprintf(stderr, "WARNING: Matrix mendekati singular\n");
            mat_free(&aug);
            return -1;
        }

        /* Tukar baris */
        if (max_row != col) {
            for (int j = 0; j <= n; j++) {
                double temp = mat_at(&aug, col, j);
                mat_set(&aug, col, j, mat_at(&aug, max_row, j));
                mat_set(&aug, max_row, j, temp);
            }
        }

        /* Eliminate elements below pivot */
        for (int row = col + 1; row < n; row++) {
            double factor = mat_at(&aug, row, col) / mat_at(&aug, col, col);
            for (int j = col; j <= n; j++) {
                mat_set(&aug, row, j,
                         mat_at(&aug, row, j) - factor * mat_at(&aug, col, j));
            }
        }
    }

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 3: Back substitution
     * ═══════════════════════════════════════════════════════════════════════
     *   x[n-1] = aug[n-1][n] / aug[n-1][n-1]
     *   x[i]   = (aug[i][n] - sum(aug[i][j] * x[j])) / aug[i][i]
     */
    for (int i = n - 1; i >= 0; i--) {
        x[i] = mat_at(&aug, i, n);
        for (int j = i + 1; j < n; j++) {
            x[i] -= mat_at(&aug, i, j) * x[j];
        }
        x[i] /= mat_at(&aug, i, i);
    }

    mat_free(&aug);
    return 0;
}

void demo_linear_solve(void) {
    printf("╔════════════════════════════════════════════════════════════╗\n");
    printf("║  BAGIAN 4: Solving Linear Systems (Gaussian Elimination)  ║\n");
    printf("╚════════════════════════════════════════════════════════════╝\n\n");

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 1: Solve sistem 2x2 sederhana
     * ═══════════════════════════════════════════════════════════════════════
     *   2x + y = 5
     *   x + 3y = 7
     */
    printf("STEP 1 — Solve sistem 2x2:\n\n");

    double A_data[] = {2, 1, 1, 3};
    double b[] = {5, 7};
    double x[2];

    Mat A = mat_from_array(2, 2, A_data);
    mat_print(&A, "A");
    printf("  b = [%.1f, %.1f]\n\n", b[0], b[1]);

    if (mat_solve(&A, b, x) == 0) {
        printf("  x = [%.4f, %.4f]\n", x[0], x[1]);

        /* Verify: Ax should equal b */
        printf("  Verify: A*x = [%.4f, %.4f] (should be [%.1f, %.1f])\n\n",
               A_data[0]*x[0] + A_data[1]*x[1],
               A_data[2]*x[0] + A_data[3]*x[1],
               b[0], b[1]);
    }

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 2: Linear Regression via Normal Equation
     * ═══════════════════════════════════════════════════════════════════════
     *
     *   Normal Equation: w = (X^T X)^(-1) X^T y
     *   Ini sama dengan solve: (X^T X) w = X^T y
     *
     *   Dataset: y = 2*x + 1 + noise
     *   X = [1, x]  (column 1 = bias, column 2 = feature)
     */
    printf("STEP 2 — Linear Regression via Normal Equation:\n\n");
    printf("  w = (X^T X)^(-1) X^T y\n\n");

    int n = 5;
    double X_data[] = {
        1, 1.0,
        1, 2.0,
        1, 3.0,
        1, 4.0,
        1, 5.0
    };
    double y[] = {3.1, 4.9, 7.2, 8.8, 11.1};  /* ~ 2x + 1 */

    Mat X = mat_from_array(n, 2, X_data);
    Mat Xt = mat_transpose(&X);
    Mat XtX = mat_multiply(&Xt, &X);

    /* X^T y */
    double Xty[2] = {0};
    for (int i = 0; i < 2; i++) {
        for (int j = 0; j < n; j++) {
            Xty[i] += mat_at(&Xt, i, j) * y[j];
        }
    }

    /* Solve (X^T X) w = X^T y */
    double w[2];
    if (mat_solve(&XtX, Xty, w) == 0) {
        printf("  Learned:  y = %.4f * x + %.4f\n", w[1], w[0]);
        printf("  Ground truth: y = 2.0000 * x + 1.0000\n\n");

        /* Predictions */
        printf("  Predictions vs Actual:\n");
        printf("  %-8s %-12s %-12s\n", "x", "Predicted", "Actual");
        printf("  %-8s %-12s %-12s\n", "-", "---------", "------");
        for (int i = 0; i < n; i++) {
            double pred = w[0] + w[1] * X_data[i * 2 + 1];
            printf("  %-8.1f %-12.4f %-12.1f\n",
                   X_data[i * 2 + 1], pred, y[i]);
        }
    }

    mat_free(&A);
    mat_free(&X); mat_free(&Xt); mat_free(&XtX);
    printf("\n");

    /* ═══════════════════════════════════════════════════════════════════════
     * 📌 SUMMARY BAGIAN 4
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("┌────────────────────────────────────────────────────────────┐\n");
    printf("│  📌 SUMMARY                                                │\n");
    printf("│  • Gaussian elimination = ubah [A|b] ke upper triangular,  │\n");
    printf("│    lalu back-substitute.                                   │\n");
    printf("│  • Partial pivoting = tukar baris untuk pivot terbesar.   │\n");
    printf("│  • Normal equation: (X^T X) w = X^T y → solve for w.      │\n");
    printf("│  • Kalau X^T X singular → gunakan gradient descent (Fase 4)│\n");
    printf("└────────────────────────────────────────────────────────────┘\n\n");

    /* ⚠️ COMMON PITFALLS */
    printf("⚠️  COMMON PITFALLS:\n");
    printf("   1. Matrix singular → mat_solve return -1.\n");
    printf("      Solusi: gradient descent atau regularization.\n");
    printf("   2. Numerical instability tanpa partial pivoting.\n");
    printf("   3. Lupa mat_free(aug) → memory leak.\n\n");

    /* ⏸️ CHECKPOINT */
    printf("⏸️  CHECKPOINT: Prediksi harus mendekati y = 2x + 1.\n");
    printf("   Kalau tidak, cek mat_solve atau X^T X.\n\n");
}

/* =========================================================================
 * BAGIAN 5: EIGENVALUE & EIGENVECTOR (POWER ITERATION)
 * =========================================================================
 * Eigenvalue decomposition penting untuk:
 *   - PCA (Principal Component Analysis)
 *   - Spectral clustering
 *   - PageRank algorithm
 *   - SVD (Singular Value Decomposition)
 *
 * Definisi: Av = λv
 *   v = eigenvector (direction yang tidak berubah oleh transformasi A)
 *   λ = eigenvalue (skala stretching di direction v)
 *
 * 🔄 POWER ITERATION:
 *   Algoritma paling sederhana untuk cari DOMINANT eigenvalue.
 *   Ide: kalau kita terus kalikan A dengan vector random,
 *   vector tersebut akan konvergen ke eigenvector terbesar.
 *
 *   Analogi Teknik Elektro:
 *   - Eigenvector = mode alami (natural mode) dari sistem
 *   - Eigenvalue  = frekuensi resonansi dari mode tersebut
 *   - Power iteration = excited system dengan input random,
 *     lihat mode mana yang paling dominan (resonansi terkuat)
 *
 *   Analogi Backend:
 *   - Eigenvector = arah traffic utama (principal flow)
 *   - Eigenvalue  = volume traffic di arah tersebut
 */

/* Power iteration: cari eigenvalue dan eigenvector terbesar */
double power_iteration(const Mat *A, double *eigenvector, int max_iter, double tol) {
    int n = A->rows;
    double eigenvalue = 0.0;

    /* Random initial vector */
    for (int i = 0; i < n; i++) {
        eigenvector[i] = (double)rand() / RAND_MAX;
    }

    /* Normalize */
    double norm = vec_norm(eigenvector, n);
    for (int i = 0; i < n; i++) eigenvector[i] /= norm;

    double *new_vec = (double *)malloc(n * sizeof(double));

    for (int iter = 0; iter < max_iter; iter++) {
        /* new_vec = A * eigenvector */
        for (int i = 0; i < n; i++) {
            new_vec[i] = 0.0;
            for (int j = 0; j < n; j++) {
                new_vec[i] += mat_at(A, i, j) * eigenvector[j];
            }
        }

        /* Eigenvalue = Rayleigh quotient: λ = v^T A v / v^T v */
        double new_eigenvalue = vec_dot(eigenvector, new_vec, n);

        /* Normalize new_vec */
        norm = vec_norm(new_vec, n);
        for (int i = 0; i < n; i++) {
            eigenvector[i] = new_vec[i] / norm;
        }

        /* Check convergence */
        if (fabs(new_eigenvalue - eigenvalue) < tol) {
            eigenvalue = new_eigenvalue;
            break;
        }
        eigenvalue = new_eigenvalue;
    }

    free(new_vec);
    return eigenvalue;
}

void demo_eigenvalue(void) {
    printf("╔════════════════════════════════════════════════════════════╗\n");
    printf("║  BAGIAN 5: Eigenvalue & Eigenvector (Power Iteration)     ║\n");
    printf("╚════════════════════════════════════════════════════════════╝\n\n");

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 1: Definisi symmetric matrix (covariance-like)
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("STEP 1 — Definisi matrix symmetric (seperti covariance):\n\n");

    double A_data[] = {
        4.0, 2.0,
        2.0, 3.0
    };
    Mat A = mat_from_array(2, 2, A_data);
    mat_print(&A, "A");
    printf("\n");

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 2: Power iteration untuk cari dominant eigenvalue/vector
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("STEP 2 — Power iteration (cari eigenvalue terbesar):\n\n");

    double eigenvector[2];
    srand(42);
    double eigenvalue = power_iteration(&A, eigenvector, 1000, 1e-10);

    printf("  Dominant eigenvalue: %.4f\n", eigenvalue);
    printf("  Eigenvector: [%.4f, %.4f]\n\n", eigenvector[0], eigenvector[1]);

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 3: Verifikasi — A*v harus sama dengan λ*v
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("STEP 3 — Verifikasi (A*v harus = λ*v):\n\n");

    double Av[2];
    for (int i = 0; i < 2; i++) {
        Av[i] = 0;
        for (int j = 0; j < 2; j++) {
            Av[i] += A_data[i * 2 + j] * eigenvector[j];
        }
    }
    double lv[2] = {eigenvalue * eigenvector[0], eigenvalue * eigenvector[1]};

    printf("  A*v = [%.4f, %.4f]\n", Av[0], Av[1]);
    printf("  λ*v = [%.4f, %.4f]\n\n", lv[0], lv[1]);

    if (fabs(Av[0] - lv[0]) < 1e-6 && fabs(Av[1] - lv[1]) < 1e-6) {
        printf("  ✅ Verifikasi PASS!\n\n");
    } else {
        printf("  ❌ Verifikasi FAIL!\n\n");
    }

    printf("  Eigenvalue = direction of maximum variance.\n");
    printf("  PCA = keep eigenvectors with largest eigenvalues.\n\n");

    mat_free(&A);

    /* ═══════════════════════════════════════════════════════════════════════
     * 📌 SUMMARY BAGIAN 5
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("┌────────────────────────────────────────────────────────────┐\n");
    printf("│  📌 SUMMARY                                                │\n");
    printf("│  • Av = λv: eigenvector v tidak berubah arah oleh A.       │\n");
    printf("│  • Eigenvalue λ = skala stretching di arah v.              │\n");
    printf("│  • Power iteration: iteratif konvergen ke dominant eigen.  │\n");
    printf("│  • PCA = proyeksi data ke eigenvectors dengan λ terbesar.  │\n");
    printf("└────────────────────────────────────────────────────────────┘\n\n");

    /* ⚠️ COMMON PITFALLS */
    printf("⚠️  COMMON PITFALLS:\n");
    printf("   1. Power iteration hanya cari DOMINANT eigenvalue.\n");
    printf("      Untuk semua eigenvalues, gunakan QR iteration atau SVD.\n");
    printf("   2. Konvergensi lambat kalau |λ1| ≈ |λ2|.\n");
    printf("   3. Lupa normalize vector setiap iterasi → overflow.\n\n");

    /* ⏸️ CHECKPOINT */
    printf("⏸️  CHECKPOINT: Verifikasi A*v = λ*v harus PASS.\n");
    printf("   Kalau FAIL, cek power_iteration — mungkin iterasi kurang.\n\n");
}

/* =========================================================================
 * MAIN
 * =========================================================================
 */

int main(void) {
    printf("╔════════════════════════════════════════════════════════════╗\n");
    printf("║                                                            ║\n");
    printf("║     FASE 3 — MODUL 1: Linear Algebra untuk ML             ║\n");
    printf("║                                                            ║\n");
    printf("╚════════════════════════════════════════════════════════════╝\n\n");

    srand(42);

    demo_basic_operations();
    demo_vector_operations();
    demo_linear_solve();
    demo_eigenvalue();

    printf("╔════════════════════════════════════════════════════════════╗\n");
    printf("║  🎉 MODUL 1 SELESAI                                        ║\n");
    printf("╠════════════════════════════════════════════════════════════╣\n");
    printf("║  Next: 02_statistics_calculus.c                            ║\n");
    printf("╚════════════════════════════════════════════════════════════╝\n");

    return 0;
}

/*
 * =============================================================================
 * 📝 EXERCISE
 * =============================================================================
 *
 * ⭐ Exercise 1 — MEDIUM:
 *     Implement mat_inverse() menggunakan Gauss-Jordan elimination.
 *     Verify: A * A_inv ≈ I (identity matrix).
 *
 *     💡 HINT:
 *       - Augment [A | I] → lakukan row operations → [I | A⁻¹].
 *       - Row operations: swap rows, scale row, add row ke row lain.
 *       - Kalau pivot ≈ 0, matrix singular (tidak punya inverse).
 *
 * ⭐⭐ Exercise 2 — HARD:
 *     Implement mat_determinant() menggunakan LU decomposition.
 *
 *     💡 HINT:
 *       - LU decomposition: A = L * U (L = lower triangular, U = upper).
 *       - det(A) = product diagonal U.
 *       - Kalau tukar baris saat pivoting, kalikan det dengan -1.
 *
 * ⭐⭐⭐ Exercise 3 — HARD:
 *     Implement PCA dari nol:
 *       a. Hitung covariance matrix dari dataset
 *       b. Cari eigenvalues/eigenvectors (power iteration)
 *       c. Project data ke dimensi lebih rendah
 *     Test dengan dummy 3D data yang punya 2 principal components.
 *
 *     💡 HINT:
 *       - Covariance: C = (X^T X) / (n - 1)  (X sudah mean-centered).
 *       - Mean-center: subtract mean dari setiap feature.
 *       - Projection: X_proj = X @ V_k  (V_k = k eigenvectors terbesar).
 *
 * ⭐⭐⭐ Exercise 4 — EXPERT:
 *     Implement SVD (Singular Value Decomposition) sederhana
 *     menggunakan power iteration berulang.
 *     SVD digunakan di recommendation systems.
 *
 *     💡 HINT:
 *       - SVD: A = U Σ V^T
 *       - Hitung A^T A → eigenvectors = V, eigenvalues = Σ².
 *       - U = A V Σ⁻¹.
 *       - Power iteration untuk A^T A → dominant singular value/vector.
 *
 * ⭐⭐⭐ Exercise 5 — EXPERT:
 *     Bandingkan numerik precision dari normal equation
 *     vs gradient descent untuk linear regression.
 *     Kapan normal equation gagal?
 *
 *     💡 HINT:
 *       - Normal equation gagal kalau X^T X singular (multicollinearity).
 *       - Gradient descent lebih robust tapi butuh hyperparameter tuning.
 *       - Hitung kondisi number dari X^T X.
 *
 * =============================================================================
 * 🏆 CHALLENGE (EXPERT):
 *     Implement matrix operations yang bekerja pada sparse matrix
 *     (matrix dengan banyak nol).
 *     Gunakan format CSR (Compressed Sparse Row).
 *
 *     💡 HINT:
 *       - CSR: 3 array — values, col_indices, row_pointers.
 *       - Row pointer[i] = index awal row i di values array.
 *       - Sparse matrix multiply jauh lebih cepat untuk NLP (TF-IDF, BoW).
 *
 *     📚 REFERENSI:
 *       Baca "Sparse Matrix Representations" di numerical computing textbooks.
 *       CSR adalah format paling umum untuk sparse linear algebra.
 * =============================================================================
 */
