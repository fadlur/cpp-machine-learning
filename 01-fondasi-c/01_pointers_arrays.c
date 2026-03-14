/*
 * =============================================================================
 * FASE 1 — MODUL 1: POINTERS & ARRAYS - Fondasi Memory untuk ML
 * =============================================================================
 *
 * Mengapa pointers penting untuk ML?
 * - Matrix dan tensor adalah arrays multidimensi di memory
 * - Pointer arithmetic = navigasi data di memory
 * - Dynamic allocation = dataset yang ukurannya tidak diketahui saat compile
 *
 * Analogi Teknik Elektro:
 * - Pointer = alamat register di microcontroller
 * - Dereferencing = membaca nilai dari alamat register
 * - Pointer arithmetic = incrementing address bus
 *
 * COMPILE:
 * gcc -Wall -Wextra -std=c11 -o pointers 01_pointers_arrays.c -lm
 * ./pointers
 *
 * CHECK MEMORY:
 * valgrind --leak-check=full ./pointers
 *
 * =============================================================================
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

/* =========================================================================
 * BAGIAN 1: Pointer Fundamentals
 * =========================================================================
 * Pointer = variabel yang menyimpan ALAMAT memory.
 *
 * Bayangkan memory sebagai deretan kotak bernomor:
 *
 *  Alamat:  [0x100] [0x104] [0x108] [0x10C] ...
 *  Isi:     [  42 ] [ 3.14] [ 'A' ] [ ... ] ...
 *
 *  int *p = 0x100;  // p menyimpan alamat, bukan nilai
 *  *p == 42;        // dereferencing: baca NILAI di alamat itu
 */

void demo_pointer_basics(void) {
    printf("=== BAGIAN 1: Pointer Basics ===\n\n");

    int x = 42;
    int *p = &x;  /* p menyimpan ALAMAT dari x */

    printf("x       = %d\n", x);
    printf("&x      = %p  (alamat x di memory)\n", (void*)&x);
    printf("p       = %p  (isi pointer = alamat x)\n", (void*)p);
    printf("*p      = %d  (dereferencing = baca nilai)\n", *p);
    printf("sizeof(p) = %zu bytes (ukuran pointer, bukan data)\n\n", sizeof(p));

    /* Modifikasi lewat pointer */
    *p = 100;
    printf("Setelah *p = 100:\n");
    printf("x = %d  (x berubah karena p menunjuk ke x!)\n\n", x);

    /* Double pointer - penting untuk dynamic 2D arrays */
    int **pp = &p;
    printf("Double pointer:\n");
    printf("pp  = %p  (alamat dari pointer p)\n", (void*)pp);
    printf("*pp = %p  (isi pp = alamat yang disimpan p)\n", (void*)*pp);
    printf("**pp = %d  (double dereference = nilai x)\n\n", **pp);
}

/* =========================================================================
 * BAGIAN 2: Pointer Arithmetic & Arrays
 * =========================================================================
 * Pointer arithmetic adalah bagaimana kita navigasi data di memory.
 * Ini SANGAT penting untuk implementasi matrix operations.
 *
 * Key insight: p + 1 bukan +1 byte, tapi + sizeof(*p) bytes!
 *
 * Analogi:
 * - Array 1D = sinyal diskrit: x[0], x[1], x[2], ...
 * - Pointer arithmetic = incrementing sample index
 */

void demo_pointer_arithmetic(void) {
    printf("=== BAGIAN 2: Pointer Arithmetic ===\n\n");

    float data[] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f};
    int n = sizeof(data) / sizeof(data[0]);
    float *p = data;  /* Array name = pointer to first element */

    printf("Navigasi array dengan pointer:\n");
    for (int i = 0; i < n; i++) {
        printf("  p + %d = %p, *(p + %d) = %.1f, p[%d] = %.1f\n",
               i, (void*)(p + i), i, *(p + i), i, p[i]);
    }

    /* p[i] dan *(p + i) IDENTIK di level assembly */
    printf("\nPenting: p[i] == *(p + i) selalu TRUE\n");
    printf("p[2] = %.1f, *(p+2) = %.1f\n\n", p[2], *(p + 2));

    /* Stride - melompat setiap N elemen */
    printf("Stride = 2 (ambil setiap elemen ke-2):\n");
    for (float *q = data; q < data + n; q += 2) {
        printf("  %p -> %.1f\n", (void*)q, *q);
    }
    printf("Stride penting untuk sub-sampling dan matrix column access.\n\n");
}

/* =========================================================================
 * BAGIAN 3: Dynamic Memory Allocation
 * =========================================================================
 * Di ML, ukuran data tidak diketahui saat compile:
 * - Dataset bisa jutaan rows
 * - Dimensi matrix tergantung model architecture
 * - Batch size bisa berubah-ubah
 *
 * Maka kita HARUS pakai dynamic allocation.
 *
 * ATURAN EMAS:
 * 1. Setiap malloc() HARUS punya pasangan free()
 * 2. Selalu cek return value malloc (bisa NULL)
 * 3. Jangan akses memory setelah free (use-after-free)
 * 4. Jangan free dua kali (double-free)
 */

void demo_dynamic_allocation(void) {
    printf("=== BAGIAN 3: Dynamic Memory ===\n\n");

    /* === 1D Array (Vector) === */
    int n = 5;
    float *vector = (float *)malloc(n * sizeof(float));
    if (vector == NULL) {
        fprintf(stderr, "ERROR: malloc gagal!\n");
        return;
    }

    /* Isi vector */
    for (int i = 0; i < n; i++) {
        vector[i] = (float)(i + 1) * 1.5f;
    }

    printf("Vector (dynamic): ");
    for (int i = 0; i < n; i++) printf("%.1f ", vector[i]);
    printf("\n");

    /* === Resize dengan realloc === */
    int new_n = 8;
    float *resized = (float *)realloc(vector, new_n * sizeof(float));
    if (resized == NULL) {
        free(vector);  /* PENTING: free yang lama kalau realloc gagal */
        fprintf(stderr, "ERROR: realloc gagal!\n");
        return;
    }
    vector = resized;

    /* Isi elemen baru */
    for (int i = n; i < new_n; i++) {
        vector[i] = 0.0f;
    }

    printf("Vector (resized): ");
    for (int i = 0; i < new_n; i++) printf("%.1f ", vector[i]);
    printf("\n\n");

    free(vector);
    vector = NULL;  /* Best practice: set to NULL setelah free */

    /* === 2D Array (Matrix) - Cara 1: Array of pointers === */
    printf("--- 2D Matrix (array of pointers) ---\n");
    int rows = 3, cols = 4;
    float **matrix = (float **)malloc(rows * sizeof(float *));
    for (int i = 0; i < rows; i++) {
        matrix[i] = (float *)malloc(cols * sizeof(float));
    }

    /* Matrix ini TIDAK contiguous di memory! */
    /* Setiap row bisa di lokasi berbeda */
    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            matrix[i][j] = (float)(i * cols + j);
        }
    }

    printf("Matrix (non-contiguous):\n");
    for (int i = 0; i < rows; i++) {
        printf("  Row %d at %p: ", i, (void*)matrix[i]);
        for (int j = 0; j < cols; j++) printf("%.0f ", matrix[i][j]);
        printf("\n");
    }

    /* Free 2D - HARUS free setiap row dulu */
    for (int i = 0; i < rows; i++) free(matrix[i]);
    free(matrix);

    /* === 2D Array (Matrix) - Cara 2: Flat array (lebih baik untuk ML!) === */
    printf("\n--- 2D Matrix (flat array - RECOMMENDED) ---\n");
    float *flat_matrix = (float *)malloc(rows * cols * sizeof(float));

    /* Akses: flat_matrix[i * cols + j] */
    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            flat_matrix[i * cols + j] = (float)(i * cols + j);
        }
    }

    printf("Matrix (contiguous):\n");
    for (int i = 0; i < rows; i++) {
        printf("  ");
        for (int j = 0; j < cols; j++) {
            printf("%.0f ", flat_matrix[i * cols + j]);
        }
        printf("\n");
    }
    printf("\nFlat array lebih baik karena:\n");
    printf("  1. Satu kali malloc, satu kali free\n");
    printf("  2. Memory contiguous -> cache friendly\n");
    printf("  3. Bisa dikirim ke BLAS/LAPACK langsung\n");
    printf("  4. Lebih mudah di-serialize\n\n");

    free(flat_matrix);
}

/* =========================================================================
 * BAGIAN 4: Function Pointers
 * =========================================================================
 * Function pointers memungkinkan kita membuat code yang GENERIC.
 * Di ML, ini digunakan untuk:
 * - Activation functions yang bisa diganti-ganti
 * - Loss functions yang pluggable
 * - Callback patterns (mirip interface di OOP)
 *
 * Analogi backend: Seperti dependency injection, tapi di level fungsi.
 */

/* Definisi tipe untuk activation function */
typedef float (*activation_fn)(float);

float relu(float x) {
    return x > 0 ? x : 0;
}

float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

float tanh_activation(float x) {
    return tanhf(x);
}

float leaky_relu(float x) {
    return x > 0 ? x : 0.01f * x;
}

/* Fungsi generic yang apply activation ke semua elemen */
void apply_activation(float *data, int n, activation_fn fn) {
    for (int i = 0; i < n; i++) {
        data[i] = fn(data[i]);
    }
}

void demo_function_pointers(void) {
    printf("=== BAGIAN 4: Function Pointers ===\n\n");

    float data[] = {-2.0f, -1.0f, 0.0f, 1.0f, 2.0f};
    int n = 5;
    float buffer[5];

    /* Daftar activation functions */
    struct {
        const char *name;
        activation_fn fn;
    } activations[] = {
        {"ReLU",       relu},
        {"Sigmoid",    sigmoid},
        {"Tanh",       tanh_activation},
        {"Leaky ReLU", leaky_relu}
    };
    int n_activations = sizeof(activations) / sizeof(activations[0]);

    printf("Input:  ");
    for (int i = 0; i < n; i++) printf("%6.2f ", data[i]);
    printf("\n\n");

    for (int a = 0; a < n_activations; a++) {
        memcpy(buffer, data, n * sizeof(float));
        apply_activation(buffer, n, activations[a].fn);

        printf("%-10s: ", activations[a].name);
        for (int i = 0; i < n; i++) printf("%6.4f ", buffer[i]);
        printf("\n");
    }

    printf("\nFunction pointers = pluggable behavior.\n");
    printf("Nanti kita pakai ini untuk buat neural net layer yang flexible.\n\n");
}

/* =========================================================================
 * BAGIAN 5: Struct sebagai Data Container
 * =========================================================================
 * Struct adalah cara kita organisasi data di C.
 * Di ML, setiap "objek" (model, dataset, layer) direpresentasikan
 * sebagai struct.
 */

typedef struct {
    float *data;     /* pointer ke data (flat array) */
    int rows;
    int cols;
} Matrix;

/* "Constructor" */
Matrix matrix_create(int rows, int cols) {
    Matrix m;
    m.rows = rows;
    m.cols = cols;
    m.data = (float *)calloc(rows * cols, sizeof(float));
    if (m.data == NULL) {
        fprintf(stderr, "ERROR: Gagal alokasi matrix %dx%d\n", rows, cols);
        exit(EXIT_FAILURE);
    }
    return m;
}

/* "Destructor" */
void matrix_free(Matrix *m) {
    free(m->data);
    m->data = NULL;
    m->rows = 0;
    m->cols = 0;
}

/* Akses elemen */
float matrix_get(const Matrix *m, int i, int j) {
    return m->data[i * m->cols + j];
}

void matrix_set(Matrix *m, int i, int j, float val) {
    m->data[i * m->cols + j] = val;
}

/* Print matrix */
void matrix_print(const Matrix *m, const char *name) {
    printf("%s (%dx%d):\n", name, m->rows, m->cols);
    for (int i = 0; i < m->rows; i++) {
        printf("  [");
        for (int j = 0; j < m->cols; j++) {
            printf(" %7.3f", matrix_get(m, i, j));
        }
        printf(" ]\n");
    }
}

/* Matrix multiply - O(n^3), kita optimize nanti di Fase 5 */
Matrix matrix_multiply(const Matrix *a, const Matrix *b) {
    if (a->cols != b->rows) {
        fprintf(stderr, "ERROR: Matrix dimensions mismatch: %dx%d * %dx%d\n",
                a->rows, a->cols, b->rows, b->cols);
        exit(EXIT_FAILURE);
    }

    Matrix c = matrix_create(a->rows, b->cols);
    for (int i = 0; i < a->rows; i++) {
        for (int j = 0; j < b->cols; j++) {
            float sum = 0.0f;
            for (int k = 0; k < a->cols; k++) {
                sum += matrix_get(a, i, k) * matrix_get(b, k, j);
            }
            matrix_set(&c, i, j, sum);
        }
    }
    return c;
}

void demo_matrix_struct(void) {
    printf("=== BAGIAN 5: Matrix Struct ===\n\n");

    /* Buat matrix */
    Matrix a = matrix_create(2, 3);
    Matrix b = matrix_create(3, 2);

    /* Isi matrix A */
    float a_data[] = {1, 2, 3, 4, 5, 6};
    memcpy(a.data, a_data, sizeof(a_data));

    /* Isi matrix B */
    float b_data[] = {7, 8, 9, 10, 11, 12};
    memcpy(b.data, b_data, sizeof(b_data));

    matrix_print(&a, "A");
    printf("\n");
    matrix_print(&b, "B");
    printf("\n");

    /* Multiply */
    Matrix c = matrix_multiply(&a, &b);
    matrix_print(&c, "A * B");
    printf("\n");

    printf("Ini adalah fondasi dari SEMUA operasi ML.\n");
    printf("Neural network = serangkaian matrix multiply + activation.\n\n");

    /* SELALU free */
    matrix_free(&a);
    matrix_free(&b);
    matrix_free(&c);
}

/* =========================================================================
 * MAIN
 * =========================================================================
 */

int main(void) {
    printf("============================================================\n");
    printf("  FASE 1 - MODUL 1: Pointers & Arrays untuk ML\n");
    printf("============================================================\n\n");

    demo_pointer_basics();
    demo_pointer_arithmetic();
    demo_dynamic_allocation();
    demo_function_pointers();
    demo_matrix_struct();

    printf("============================================================\n");
    printf("  MODUL 1 SELESAI\n");
    printf("============================================================\n");
    printf("Next: 02_strings_fileio.c\n");

    return 0;
}

/*
 * =============================================================================
 * EXERCISE
 * =============================================================================
 *
 * Exercise 1: Implement fungsi matrix_transpose() yang mengembalikan
 *             transpose dari sebuah Matrix.
 *
 * Exercise 2: Implement fungsi matrix_add() dan matrix_subtract().
 *             Pastikan cek dimensi match.
 *
 * Exercise 3: Implement fungsi matrix_scalar_multiply() yang mengalikan
 *             setiap elemen matrix dengan sebuah scalar.
 *
 * Exercise 4: Buat fungsi dot_product() untuk dua vector (1D arrays).
 *             Ini adalah operasi paling fundamental di ML.
 *
 * Exercise 5: Implement fungsi matrix_from_array() yang membuat Matrix
 *             dari array biasa, dan matrix_to_array() sebaliknya.
 *
 * =============================================================================
 * CHALLENGE: Implement fungsi matrix_inverse() menggunakan
 *            Gauss-Jordan elimination. Ini penting untuk
 *            linear regression closed-form solution.
 *            Hint: Augment [A | I] lalu row reduce.
 * =============================================================================
 */
