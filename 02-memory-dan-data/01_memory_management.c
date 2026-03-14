/*
 * =============================================================================
 * FASE 2 — MODUL 1: MEMORY MANAGEMENT UNTUK ML
 * =============================================================================
 *
 * Memory management di C adalah skill KRITIS untuk ML karena:
 * - Model ML bisa pakai memory GB-an (weight, gradient, dataset)
 * - Memory leak = server kamu kehabisan RAM setelah beberapa jam
 * - Memory layout = perbedaan 10-100x kecepatan (cache effects)
 *
 * Analogi Backend:
 * - Bayangkan database connection pool - kamu manage koneksi secara manual
 * - Di C, kamu manage SETIAP byte memory secara manual
 * - Memory leak di server = degradasi performa over time
 *
 * COMPILE:
 * gcc -Wall -Wextra -std=c11 -g -o memory 01_memory_management.c -lm
 * valgrind --leak-check=full --show-leak-kinds=all ./memory
 *
 * -g flag = debug info, penting untuk valgrind
 *
 * =============================================================================
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

/* =========================================================================
 * BAGIAN 1: Stack vs Heap Memory
 * =========================================================================
 *
 * STACK:
 * - Otomatis, cepat
 * - Ukuran terbatas (default ~8MB di Linux)
 * - LIFO (Last In, First Out)
 * - Variabel local, function parameters
 *
 * HEAP:
 * - Manual (malloc/free), lebih lambat
 * - Ukuran hanya dibatasi RAM
 * - Bisa diakses dari mana saja lewat pointer
 * - Dataset, model weights, buffer
 *
 *  Memory Layout:
 *  +------------------+  High Address
 *  |     Stack        |  <- local variables, function calls
 *  |   (grows down)   |
 *  +------------------+
 *  |        |         |
 *  |        v         |
 *  |                  |
 *  |        ^         |
 *  |        |         |
 *  +------------------+
 *  |     Heap         |  <- malloc, dynamic data
 *  |   (grows up)     |
 *  +------------------+
 *  |   BSS/Data       |  <- global variables
 *  +------------------+
 *  |     Text         |  <- program code
 *  +------------------+  Low Address
 */

void demo_stack_vs_heap(void) {
    printf("=== BAGIAN 1: Stack vs Heap ===\n\n");

    /* Stack allocation - otomatis, tapi terbatas */
    int stack_array[100];  /* 400 bytes di stack */
    printf("Stack array: %zu bytes at %p\n",
           sizeof(stack_array), (void*)stack_array);

    /* JANGAN coba ini (stack overflow):
     * double huge_stack[1000000];  // 8MB, bisa crash!
     */

    /* Heap allocation - manual, tapi fleksibel */
    int *heap_array = (int *)malloc(100 * sizeof(int));
    printf("Heap array:  %d bytes at %p\n", 100 * (int)sizeof(int), (void*)heap_array);

    /* Heap bisa sangat besar */
    size_t big_size = 10000000;  /* 10 juta int = ~40MB */
    int *big_heap = (int *)malloc(big_size * sizeof(int));
    if (big_heap) {
        printf("Big heap:    %zu MB at %p\n",
               big_size * sizeof(int) / (1024 * 1024), (void*)big_heap);
        free(big_heap);
    }

    free(heap_array);
    printf("\n");
}

/* =========================================================================
 * BAGIAN 2: Common Memory Bugs
 * =========================================================================
 * Bug memory adalah bug TERSULIT di-debug karena:
 * - Bisa crash di tempat yang berbeda setiap run
 * - Bisa "berubah" behavior saat ditambah printf (Heisenbug)
 * - Bisa bekerja di development tapi crash di production
 *
 * Valgrind adalah TEMAN TERBAIK kamu.
 */

void demo_memory_bugs(void) {
    printf("=== BAGIAN 2: Common Memory Bugs ===\n\n");

    /* === Bug 1: Memory Leak (PALING UMUM) === */
    printf("Bug 1: Memory Leak\n");
    {
        /* BAD: alokasi tanpa free */
        /* float *leak = malloc(1000 * sizeof(float));
         * return;  // leak! memory tidak pernah di-free
         */

        /* GOOD: selalu free */
        float *no_leak = (float *)malloc(1000 * sizeof(float));
        /* ... gunakan data ... */
        free(no_leak);
        printf("  [DEMO] Allocated dan freed 1000 floats. No leak.\n");
    }

    /* === Bug 2: Use After Free === */
    printf("Bug 2: Use After Free\n");
    {
        int *data = (int *)malloc(10 * sizeof(int));
        data[0] = 42;
        free(data);

        /* BAD: akses setelah free */
        /* printf("%d\n", data[0]); // UNDEFINED BEHAVIOR! */

        /* GOOD: set to NULL setelah free */
        data = NULL;
        /* if (data != NULL) printf("%d\n", data[0]); */
        printf("  [DEMO] Set pointer to NULL after free.\n");
    }

    /* === Bug 3: Double Free === */
    printf("Bug 3: Double Free\n");
    {
        int *data = (int *)malloc(10 * sizeof(int));
        free(data);

        /* BAD: free kedua kali */
        /* free(data); // CRASH atau memory corruption! */

        data = NULL;
        /* free(NULL) aman dan tidak melakukan apa-apa */
        free(data);
        printf("  [DEMO] free(NULL) is safe.\n");
    }

    /* === Bug 4: Buffer Overflow === */
    printf("Bug 4: Buffer Overflow\n");
    {
        int *data = (int *)malloc(5 * sizeof(int));

        /* BAD: akses di luar bounds */
        /* data[10] = 42; // UNDEFINED BEHAVIOR! */

        /* GOOD: selalu cek bounds */
        int index = 3;
        if (index >= 0 && index < 5) {
            data[index] = 42;
        }
        free(data);
        printf("  [DEMO] Bounds checking before access.\n");
    }

    /* === Bug 5: Uninitialized Memory === */
    printf("Bug 5: Uninitialized Memory\n");
    {
        /* malloc TIDAK inisialisasi memory! */
        /* int *data = malloc(5 * sizeof(int));
         * printf("%d\n", data[0]); // RANDOM VALUE!
         */

        /* Gunakan calloc untuk inisialisasi ke 0 */
        int *data = (int *)calloc(5, sizeof(int));
        printf("  calloc initializes to zero: [%d, %d, %d, %d, %d]\n",
               data[0], data[1], data[2], data[3], data[4]);
        free(data);
    }

    printf("\nJalankan dengan: valgrind --leak-check=full ./program\n");
    printf("Valgrind akan mendeteksi SEMUA bug di atas!\n\n");
}

/* =========================================================================
 * BAGIAN 3: Memory Pool - Custom Allocator untuk ML
 * =========================================================================
 * malloc/free umum terlalu lambat untuk ML karena:
 * - Setiap call memerlukan system call overhead
 * - Fragmentasi memory
 * - Tidak cache-friendly
 *
 * Solusi: Alokasi memory besar sekali, lalu manage sendiri.
 *
 * Ini seperti database connection pool tapi untuk memory.
 */

typedef struct {
    char *buffer;     /* Memory block besar */
    size_t capacity;  /* Total kapasitas */
    size_t used;      /* Berapa yang sudah digunakan */
} MemoryPool;

MemoryPool pool_create(size_t capacity) {
    MemoryPool pool;
    pool.buffer = (char *)malloc(capacity);
    pool.capacity = capacity;
    pool.used = 0;
    if (!pool.buffer) {
        fprintf(stderr, "ERROR: Gagal alokasi memory pool %zu bytes\n", capacity);
        exit(EXIT_FAILURE);
    }
    return pool;
}

/* Alokasi dari pool - sangat cepat, hanya geser pointer */
void *pool_alloc(MemoryPool *pool, size_t size) {
    /* Alignment ke 8 bytes (penting untuk performa) */
    size = (size + 7) & ~7;

    if (pool->used + size > pool->capacity) {
        fprintf(stderr, "ERROR: Pool kehabisan memory! Used: %zu, Requested: %zu, Capacity: %zu\n",
                pool->used, size, pool->capacity);
        return NULL;
    }

    void *ptr = pool->buffer + pool->used;
    pool->used += size;
    return ptr;
}

/* Reset pool - "free" semua sekaligus */
void pool_reset(MemoryPool *pool) {
    pool->used = 0;
}

/* Free pool */
void pool_destroy(MemoryPool *pool) {
    free(pool->buffer);
    pool->buffer = NULL;
    pool->capacity = 0;
    pool->used = 0;
}

void demo_memory_pool(void) {
    printf("=== BAGIAN 3: Memory Pool ===\n\n");

    /* Buat pool 1MB */
    MemoryPool pool = pool_create(1024 * 1024);

    /* Alokasi dari pool - JAUH lebih cepat dari malloc */
    float *weights = (float *)pool_alloc(&pool, 1000 * sizeof(float));
    float *biases = (float *)pool_alloc(&pool, 100 * sizeof(float));
    float *gradients = (float *)pool_alloc(&pool, 1000 * sizeof(float));

    printf("Pool capacity: %zu bytes\n", pool.capacity);
    printf("Pool used:     %zu bytes (%.1f%%)\n",
           pool.used, 100.0 * pool.used / pool.capacity);

    /* Isi data */
    for (int i = 0; i < 1000; i++) weights[i] = (float)i * 0.001f;
    for (int i = 0; i < 100; i++) biases[i] = 0.0f;
    for (int i = 0; i < 1000; i++) gradients[i] = 0.0f;

    printf("Weights[0..4]: %.3f %.3f %.3f %.3f %.3f\n",
           weights[0], weights[1], weights[2], weights[3], weights[4]);

    /* Di training loop, setelah epoch selesai: */
    pool_reset(&pool);
    printf("\nSetelah pool_reset: used = %zu bytes\n", pool.used);
    printf("Semua memory 'freed' tanpa memanggil free berkali-kali!\n");

    /* Alokasi lagi untuk epoch berikutnya */
    float *new_weights = (float *)pool_alloc(&pool, 1000 * sizeof(float));
    printf("Re-allocated after reset: %p\n\n", (void*)new_weights);

    /* Benchmark: pool vs malloc */
    printf("--- Benchmark: Pool vs Malloc ---\n");
    int iterations = 100000;

    /* Pool benchmark */
    pool_reset(&pool);
    clock_t start = clock();
    for (int i = 0; i < iterations; i++) {
        pool_reset(&pool);
        pool_alloc(&pool, 256);
    }
    clock_t pool_time = clock() - start;

    /* malloc benchmark */
    start = clock();
    for (int i = 0; i < iterations; i++) {
        void *p = malloc(256);
        free(p);
    }
    clock_t malloc_time = clock() - start;

    printf("Pool:   %ld clocks\n", (long)pool_time);
    printf("Malloc: %ld clocks\n", (long)malloc_time);
    if (malloc_time > 0) {
        printf("Pool %.1fx faster\n", (double)malloc_time / pool_time);
    }

    pool_destroy(&pool);
    printf("\n");
}

/* =========================================================================
 * BAGIAN 4: RAII Pattern di C (Resource Acquisition Is Initialization)
 * =========================================================================
 * Di C++ ada RAII via constructor/destructor.
 * Di C, kita simulasikan dengan pattern create/destroy.
 *
 * Pattern ini KRITIS untuk menghindari memory leak saat
 * building complex ML objects (model, layer, optimizer).
 */

/* === Tensor: container data utama untuk ML === */
typedef struct {
    float *data;
    int *shape;     /* dimensi, misal [batch, height, width, channels] */
    int ndim;       /* jumlah dimensi */
    int size;       /* total elemen */
} Tensor;

Tensor tensor_create(int ndim, const int *shape) {
    Tensor t;
    t.ndim = ndim;
    t.shape = (int *)malloc(ndim * sizeof(int));
    memcpy(t.shape, shape, ndim * sizeof(int));

    t.size = 1;
    for (int i = 0; i < ndim; i++) {
        t.size *= shape[i];
    }

    t.data = (float *)calloc(t.size, sizeof(float));

    if (!t.shape || !t.data) {
        fprintf(stderr, "ERROR: Gagal alokasi tensor\n");
        exit(EXIT_FAILURE);
    }

    return t;
}

void tensor_free(Tensor *t) {
    free(t->data);
    free(t->shape);
    t->data = NULL;
    t->shape = NULL;
    t->ndim = 0;
    t->size = 0;
}

void tensor_fill(Tensor *t, float value) {
    for (int i = 0; i < t->size; i++) {
        t->data[i] = value;
    }
}

void tensor_random(Tensor *t, float min, float max) {
    for (int i = 0; i < t->size; i++) {
        t->data[i] = min + (float)rand() / RAND_MAX * (max - min);
    }
}

void tensor_print(const Tensor *t, const char *name) {
    printf("%s: shape=[", name);
    for (int i = 0; i < t->ndim; i++) {
        printf("%d", t->shape[i]);
        if (i < t->ndim - 1) printf(", ");
    }
    printf("], size=%d\n", t->size);

    /* Print beberapa elemen pertama */
    int show = t->size < 10 ? t->size : 10;
    printf("  data[0..%d]: ", show - 1);
    for (int i = 0; i < show; i++) {
        printf("%.3f ", t->data[i]);
    }
    if (t->size > show) printf("...");
    printf("\n");
}

void demo_tensor(void) {
    printf("=== BAGIAN 4: Tensor (ML Data Container) ===\n\n");

    /* Vector 1D */
    int shape1[] = {5};
    Tensor v = tensor_create(1, shape1);
    tensor_random(&v, -1.0f, 1.0f);
    tensor_print(&v, "Vector");

    /* Matrix 2D */
    int shape2[] = {3, 4};
    Tensor m = tensor_create(2, shape2);
    tensor_random(&m, 0.0f, 1.0f);
    tensor_print(&m, "Matrix");

    /* Image-like 4D tensor [batch, height, width, channels] */
    int shape4[] = {2, 28, 28, 1};
    Tensor img = tensor_create(4, shape4);
    tensor_fill(&img, 0.5f);
    tensor_print(&img, "Image batch");

    printf("\nMemory usage:\n");
    printf("  Vector: %zu bytes\n", (size_t)v.size * sizeof(float));
    printf("  Matrix: %zu bytes\n", (size_t)m.size * sizeof(float));
    printf("  Images: %zu bytes (%.1f KB)\n",
           (size_t)img.size * sizeof(float),
           (float)img.size * sizeof(float) / 1024.0f);

    /* SELALU free */
    tensor_free(&v);
    tensor_free(&m);
    tensor_free(&img);

    printf("\n");
}

/* =========================================================================
 * MAIN
 * =========================================================================
 */

int main(void) {
    printf("============================================================\n");
    printf("  FASE 2 - MODUL 1: Memory Management untuk ML\n");
    printf("============================================================\n\n");

    demo_stack_vs_heap();
    demo_memory_bugs();
    demo_memory_pool();
    demo_tensor();

    printf("============================================================\n");
    printf("  MODUL 1 SELESAI\n");
    printf("============================================================\n");
    printf("Selalu jalankan: valgrind --leak-check=full ./program\n");
    printf("Next: 02_data_structures.c\n");

    return 0;
}

/*
 * =============================================================================
 * EXERCISE
 * =============================================================================
 *
 * Exercise 1: Implement fungsi tensor_reshape() yang mengubah shape
 *             tanpa mengubah data (hanya valid jika total elemen sama).
 *
 * Exercise 2: Implement tensor_add() dan tensor_multiply() (element-wise)
 *             dengan broadcasting sederhana (scalar + tensor).
 *
 * Exercise 3: Buat "arena allocator" yang lebih sophisticated dari
 *             MemoryPool: support multiple "scopes" yang bisa
 *             di-free secara independen.
 *
 * Exercise 4: Implement tensor_slice() yang mengembalikan sub-tensor
 *             tanpa copy data (gunakan pointer offset).
 *             Hint: Ini mirip konsep "view" di NumPy/PyTorch.
 *
 * =============================================================================
 * CHALLENGE: Implement memory-mapped file I/O (mmap) untuk load
 *            dataset besar tanpa membacanya ke RAM sepenuhnya.
 *            Ini berguna untuk dataset yang lebih besar dari RAM.
 *            Hint: gunakan mmap() dan munmap().
 * =============================================================================
 */
