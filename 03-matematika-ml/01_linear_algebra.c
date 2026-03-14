/*
 * =============================================================================
 * FASE 3 — MODUL 1: LINEAR ALGEBRA DI C
 * =============================================================================
 *
 * Linear algebra adalah BAHASA dari machine learning.
 * Semua operasi ML pada dasarnya adalah operasi matrix/vector.
 *
 * Neural Network forward pass:
 *   y = activation(W * x + b)
 *   Ini cuma matrix multiply + vector add + element-wise function!
 *
 * Background S2 Teknik Elektro kamu sangat membantu di sini:
 * - State-space representation: x(t+1) = Ax(t) + Bu(t) -> persis neural net
 * - DFT/FFT: Matrix operation pada sinyal
 * - Filter design: Convolution = matrix multiply
 *
 * COMPILE:
 * gcc -Wall -Wextra -std=c11 -O2 -o linalg 01_linear_algebra.c -lm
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
 * Matrix struct - Foundation untuk semua operasi
 * =========================================================================
 * Kita pakai flat array (row-major) untuk semua matrix.
 *
 * Row-major (C/C++/Python): elemen per baris disimpan berurutan
 *  [[1, 2, 3],     Memory: [1, 2, 3, 4, 5, 6]
 *   [4, 5, 6]]     Index:   0  1  2  3  4  5
 *                   Access: M[i][j] = data[i * cols + j]
 *
 * Column-major (Fortran/MATLAB/Julia): elemen per kolom berurutan
 *  [[1, 2, 3],     Memory: [1, 4, 2, 5, 3, 6]
 *   [4, 5, 6]]     Access: M[i][j] = data[j * rows + i]
 *
 * BLAS/LAPACK menggunakan column-major (dari Fortran).
 * Kita mulai dengan row-major karena lebih intuitif di C.
 */

typedef struct {
    double *data;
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
 * BAGIAN 1: Operasi Dasar Matrix
 * =========================================================================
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
 * BAGIAN 2: Matrix Multiply - Operasi Paling Penting di ML
 * =========================================================================
 *
 * C = A @ B
 * C[i][j] = sum(A[i][k] * B[k][j]) for k = 0..K
 *
 * Dimensi: (M x K) @ (K x N) = (M x N)
 *
 * Complexity: O(M * N * K)
 *
 * Di neural network:
 * - M = batch size
 * - K = input features
 * - N = output features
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

/* Versi yang lebih cache-friendly: ikj loop order */
Mat mat_multiply_fast(const Mat *a, const Mat *b) {
    if (a->cols != b->rows) {
        fprintf(stderr, "ERROR: mat_multiply_fast dimension mismatch\n");
        exit(EXIT_FAILURE);
    }

    Mat c = mat_zeros(a->rows, b->cols);

    /*
     * Mengapa ikj lebih cepat dari ijk?
     *
     * ijk: B diakses column-wise (b[k][j] dengan j changing)
     *      -> cache miss setiap akses B (stride = cols)
     *
     * ikj: B diakses row-wise (b[k][j] dengan j changing pada baris k)
     *      -> cache hit! (sequential access)
     *
     * Ini bisa 2-5x lebih cepat untuk matrix besar!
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
    printf("=== BAGIAN 1 & 2: Operasi Matrix Dasar ===\n\n");

    double a_data[] = {1, 2, 3, 4, 5, 6};
    double b_data[] = {7, 8, 9, 10, 11, 12};

    Mat a = mat_from_array(2, 3, a_data);
    Mat b = mat_from_array(3, 2, b_data);

    mat_print(&a, "A");
    printf("\n");
    mat_print(&b, "B");
    printf("\n");

    /* Multiply */
    Mat c = mat_multiply(&a, &b);
    mat_print(&c, "A * B");
    printf("\n");

    /* Transpose */
    Mat at = mat_transpose(&a);
    mat_print(&at, "A^T");
    printf("\n");

    /* Benchmark: ijk vs ikj */
    printf("--- Benchmark: ijk vs ikj loop order ---\n");
    int size = 200;
    Mat big_a = mat_random(size, size, -1, 1);
    Mat big_b = mat_random(size, size, -1, 1);

    clock_t start = clock();
    Mat c1 = mat_multiply(&big_a, &big_b);
    double time_ijk = (double)(clock() - start) / CLOCKS_PER_SEC;

    start = clock();
    Mat c2 = mat_multiply_fast(&big_a, &big_b);
    double time_ikj = (double)(clock() - start) / CLOCKS_PER_SEC;

    printf("ijk: %.4f sec\n", time_ijk);
    printf("ikj: %.4f sec\n", time_ikj);
    if (time_ikj > 0) {
        printf("Speedup: %.2fx\n", time_ijk / time_ikj);
    }

    mat_free(&a); mat_free(&b); mat_free(&c);
    mat_free(&at);
    mat_free(&big_a); mat_free(&big_b);
    mat_free(&c1); mat_free(&c2);
    printf("\n");
}

/* =========================================================================
 * BAGIAN 3: Vector Operations (sebagai matrix 1-kolom atau 1-baris)
 * =========================================================================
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
    printf("=== BAGIAN 3: Vector Operations ===\n\n");

    /* Cosine similarity - digunakan untuk word embeddings, search, dll */
    double king[]  = {0.50, 0.68, -0.12, 0.89, 0.34};
    double queen[] = {0.48, 0.72, -0.10, 0.85, 0.38};
    double car[]   = {-0.30, 0.10, 0.95, -0.20, -0.15};

    int dim = 5;

    printf("Cosine Similarity (word embedding analogy):\n");
    printf("  king  vs queen = %.4f (semantically similar)\n",
           vec_cosine_similarity(king, queen, dim));
    printf("  king  vs car   = %.4f (different category)\n",
           vec_cosine_similarity(king, car, dim));
    printf("  queen vs car   = %.4f (different category)\n\n",
           vec_cosine_similarity(queen, car, dim));

    /* Dot product sebagai similarity measure */
    printf("Dot Product:\n");
    printf("  king . queen = %.4f\n", vec_dot(king, queen, dim));
    printf("  king . car   = %.4f\n\n", vec_dot(king, car, dim));

    /* L2 Norm */
    printf("L2 Norms:\n");
    printf("  ||king||  = %.4f\n", vec_norm(king, dim));
    printf("  ||queen|| = %.4f\n", vec_norm(queen, dim));
    printf("  ||car||   = %.4f\n\n", vec_norm(car, dim));
}

/* =========================================================================
 * BAGIAN 4: Solving Linear Systems (Gaussian Elimination)
 * =========================================================================
 * Menyelesaikan Ax = b
 *
 * Di ML, ini digunakan untuk:
 * - Linear regression closed form: w = (X^T X)^(-1) X^T y
 * - Solving normal equations
 *
 * Kita implement Gauss elimination with partial pivoting untuk
 * numerical stability.
 */

/* Solve Ax = b menggunakan Gaussian Elimination with Partial Pivoting */
int mat_solve(const Mat *A, const double *b, double *x) {
    int n = A->rows;
    if (A->rows != A->cols) {
        fprintf(stderr, "ERROR: mat_solve requires square matrix\n");
        return -1;
    }

    /* Buat augmented matrix [A|b] */
    Mat aug = mat_create(n, n + 1);
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            mat_set(&aug, i, j, mat_at(A, i, j));
        }
        mat_set(&aug, i, n, b[i]);
    }

    /* Forward elimination with partial pivoting */
    for (int col = 0; col < n; col++) {
        /* Find pivot (baris dengan nilai absolut terbesar di kolom ini) */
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

        /* Swap rows */
        if (max_row != col) {
            for (int j = 0; j <= n; j++) {
                double temp = mat_at(&aug, col, j);
                mat_set(&aug, col, j, mat_at(&aug, max_row, j));
                mat_set(&aug, max_row, j, temp);
            }
        }

        /* Eliminate below */
        for (int row = col + 1; row < n; row++) {
            double factor = mat_at(&aug, row, col) / mat_at(&aug, col, col);
            for (int j = col; j <= n; j++) {
                mat_set(&aug, row, j,
                         mat_at(&aug, row, j) - factor * mat_at(&aug, col, j));
            }
        }
    }

    /* Back substitution */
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
    printf("=== BAGIAN 4: Solving Linear Systems ===\n\n");

    /* Solve: 2x + y = 5, x + 3y = 7 */
    double A_data[] = {2, 1, 1, 3};
    double b[] = {5, 7};
    double x[2];

    Mat A = mat_from_array(2, 2, A_data);

    printf("Solving Ax = b:\n");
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

    /* === Linear Regression via Normal Equation === */
    printf("--- Linear Regression via Normal Equation ---\n");
    printf("w = (X^T X)^(-1) X^T y\n\n");

    /* Simple dataset: y = 2*x + 1 + noise */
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
        printf("  Learned: y = %.4f * x + %.4f\n", w[1], w[0]);
        printf("  True:    y = 2.0000 * x + 1.0000\n\n");

        /* Predictions */
        printf("  Predictions:\n");
        for (int i = 0; i < n; i++) {
            double pred = w[0] + w[1] * X_data[i * 2 + 1];
            printf("    x=%.1f: pred=%.4f, actual=%.1f\n",
                   X_data[i * 2 + 1], pred, y[i]);
        }
    }

    mat_free(&A);
    mat_free(&X); mat_free(&Xt); mat_free(&XtX);
    printf("\n");
}

/* =========================================================================
 * BAGIAN 5: Eigenvalue/Eigenvector (Power Iteration)
 * =========================================================================
 * Eigenvalue decomposition penting untuk:
 * - PCA (Principal Component Analysis)
 * - Spectral clustering
 * - PageRank algorithm
 * - SVD (Singular Value Decomposition)
 *
 * Av = λv
 * v = eigenvector (direction)
 * λ = eigenvalue (magnitude)
 *
 * Power iteration: cara paling sederhana untuk cari dominant eigenvalue.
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

        /* Eigenvalue = Rayleigh quotient */
        double new_eigenvalue = vec_dot(eigenvector, new_vec, n);

        /* Normalize */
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
    printf("=== BAGIAN 5: Eigenvalue Decomposition ===\n\n");

    /* Symmetric matrix (covariance-like) */
    double A_data[] = {
        4.0, 2.0,
        2.0, 3.0
    };
    Mat A = mat_from_array(2, 2, A_data);
    mat_print(&A, "A (symmetric)");

    double eigenvector[2];
    srand(42);
    double eigenvalue = power_iteration(&A, eigenvector, 1000, 1e-10);

    printf("\n  Dominant eigenvalue: %.4f\n", eigenvalue);
    printf("  Eigenvector: [%.4f, %.4f]\n", eigenvector[0], eigenvector[1]);

    /* Verify: A*v should equal lambda*v */
    double Av[2];
    for (int i = 0; i < 2; i++) {
        Av[i] = 0;
        for (int j = 0; j < 2; j++) {
            Av[i] += A_data[i * 2 + j] * eigenvector[j];
        }
    }
    double lv[2] = {eigenvalue * eigenvector[0], eigenvalue * eigenvector[1]};
    printf("  Verify: A*v = [%.4f, %.4f]\n", Av[0], Av[1]);
    printf("          λ*v = [%.4f, %.4f]\n", lv[0], lv[1]);

    printf("\nEigenvalues = directions of maximum variance.\n");
    printf("PCA = keep eigenvectors with largest eigenvalues.\n\n");

    mat_free(&A);
}

/* =========================================================================
 * MAIN
 * =========================================================================
 */

int main(void) {
    printf("============================================================\n");
    printf("  FASE 3 - MODUL 1: Linear Algebra untuk ML\n");
    printf("============================================================\n\n");

    srand(42);

    demo_basic_operations();
    demo_vector_operations();
    demo_linear_solve();
    demo_eigenvalue();

    printf("============================================================\n");
    printf("  MODUL 1 SELESAI\n");
    printf("============================================================\n");
    printf("Next: 02_statistics_calculus.c\n");

    return 0;
}

/*
 * =============================================================================
 * EXERCISE
 * =============================================================================
 *
 * Exercise 1: Implement mat_inverse() menggunakan Gauss-Jordan elimination.
 *             Verify: A * A_inv = I
 *
 * Exercise 2: Implement mat_determinant() menggunakan LU decomposition.
 *
 * Exercise 3: Implement PCA dari nol:
 *             a. Hitung covariance matrix dari dataset
 *             b. Cari eigenvalues/eigenvectors
 *             c. Project data ke dimensi lebih rendah
 *             Test dengan dummy 3D data yang punya 2 principal components.
 *
 * Exercise 4: Implement SVD (Singular Value Decomposition) sederhana
 *             menggunakan power iteration berulang.
 *             SVD digunakan di recommendation systems.
 *
 * Exercise 5: Bandingkan numerik precision dari normal equation
 *             vs gradient descent untuk linear regression.
 *             Kapan normal equation gagal? (Hint: multicollinearity)
 *
 * =============================================================================
 * CHALLENGE: Implement matrix operations yang bekerja pada
 *            sparse matrix (matrix dengan banyak nol).
 *            Gunakan format CSR (Compressed Sparse Row).
 *            Ini penting untuk NLP dimana feature matrix sangat sparse.
 * =============================================================================
 */
