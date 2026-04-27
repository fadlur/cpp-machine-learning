/*
 * =============================================================================
 * FASE 2 — MODUL 1: MEMORY MANAGEMENT UNTUK ML
 * =============================================================================
 *
 * 🎯 TUJUAN: Menguasai alokasi, de-alokasi, dan layout memory di C —
 *            karena di ML kita manage SETIAP byte secara manual.
 *
 * 📋 DAFTAR ISI:
 *   Bagian 1: Stack vs Heap Memory ..................... [~baris 70]
 *   Bagian 2: Common Memory Bugs ....................... [~baris 180]
 *   Bagian 3: Memory Pool — Custom Allocator ........... [~baris 320]
 *   Bagian 4: RAII Pattern — Tensor Struct ............. [~baris 480]
 *   Exercise & Challenge ............................... [~baris 630]
 *
 * ⏱️  ESTIMASI WAKTU: 60–90 menit
 *
 * 🧠 ANALOGI UTAMA:
 *   - Stack       = meja kerja kecil (cepat, otomatis, terbatas ~8MB)
 *   - Heap        = gudang besar (manual, fleksibel, hanya dibatasi RAM)
 *   - malloc      = sewa gudang
 *   - free        = kembalikan sewa gudang
 *   - Memory pool = sewa gudang BESAR sekali, lalu bagi-bagi sendiri
 *   - RAII        = kontrak: siapa yang sewa, dia yang bersihkan
 *
 *   Analogi Backend:
 *   - malloc/free = database connection open/close — manual, bisa leak
 *   - Memory pool = connection pool — alokasi sekali, reuse berkali-kali
 *   - Valgrind    = monitoring tool yang mendeteksi resource leak
 *
 *   Analogi Teknik Elektro:
 *   - Stack       = register file (cepat, terbatas, hardware-managed)
 *   - Heap        = external RAM (besar, manual, DMA-managed)
 *   - Memory pool = pre-allocated DMA buffer — avoid alloc overhead di ISR
 *
 * COMPILE:
 *   gcc -Wall -Wextra -std=c11 -g -o memory 01_memory_management.c -lm
 *   ./memory
 *
 * CHECK MEMORY (WAJIB!):
 *   valgrind --leak-check=full --show-leak-kinds=all ./memory
 *
 *   Flag -g = debug info, penting untuk valgrind menunjukkan line number.
 *
 * =============================================================================
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

/* =========================================================================
 * [Bagian 1 dari 4] STACK VS HEAP MEMORY
 * =========================================================================
 *
 * 📊 PERBANDINGAN STACK vs HEAP:
 *
 *   ┌─────────────────┬─────────────────┬─────────────────────────────┐
 *   │   Aspek         │     STACK       │         HEAP                │
 *   ├─────────────────┼─────────────────┼─────────────────────────────┤
 *   │ Management      │ Otomatis        │ Manual (malloc/free)        │
 *   │ Kecepatan       │ Sangat cepat    │ Lebih lambat                │
 *   │ Ukuran          │ ~8MB default    │ Hanya dibatasi RAM          │
 *   │ Scope           │ Function local  │ Global (sampai free)        │
 *   │ Fragmentasi     │ Tidak ada       │ Bisa terjadi                │
 *   │ Use case        │ Variabel lokal  │ Dataset, model, buffer      │
 *   └─────────────────┴─────────────────┴─────────────────────────────┘
 *
 * 🏗️ MEMORY LAYOUT PROSES:
 *
 *   High Address
 *   ┌──────────────────┐
 *   │      Stack       │  ← local variables, function calls (grows DOWN)
 *   │   (grows down)   │
 *   ├──────────────────┤
 *   │                  │
 *   │       ·          │  ← Free space (heap bisa expand ke sini)
 *   │       ·          │
 *   │                  │
 *   ├──────────────────┤
 *   │      Heap        │  ← malloc, dynamic data (grows UP)
 *   │   (grows up)     │
 *   ├──────────────────┤
 *   │   BSS Segment    │  ← global uninitialized variables
 *   ├──────────────────┤
 *   │   Data Segment   │  ← global initialized variables
 *   ├──────────────────┤
 *   │   Text Segment   │  ← program code (read-only)
 *   └──────────────────┘
 *   Low Address
 *
 * ⚠️  Kalau stack dan heap bertabrakan → STACK OVERFLOW!
 */

void demo_stack_vs_heap(void) {
    printf("╔════════════════════════════════════════════════════════════╗\n");
    printf("║  BAGIAN 1 dari 4: Stack vs Heap Memory                    ║\n");
    printf("╚════════════════════════════════════════════════════════════╝\n\n");

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 1: Stack allocation — otomatis, cepat, tapi terbatas
     * ═══════════════════════════════════════════════════════════════════════
     *   int arr[100] di stack = compiler mengatur alloc dan free otomatis.
     *   Variabel ini hilang saat fungsi selesai (scope-based lifetime).
     */
    printf("STEP 1 — Stack allocation (otomatis):\n\n");

    int stack_array[100];  /* 400 bytes di stack */
    printf("  int stack_array[100];\n");
    printf("  Ukuran:   %zu bytes\n", sizeof(stack_array));
    printf("  Alamat:   %p (di stack, dekat high address)\n\n",
           (void*)stack_array);

    /* ⚠️ JANGAN coba ini — bisa stack overflow!
     * double huge_stack[1000000];  // 8MB, melebihi batas stack!
     */
    printf("  ⚠️  Stack terbatas (~8MB default). Jangan alokasi besar di sini!\n");
    printf("     Kalau perlu > 1MB, pakai HEAP (malloc).\n\n");

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 2: Heap allocation — manual, fleksibel, bisa sangat besar
     * ═══════════════════════════════════════════════════════════════════════
     *   malloc = minta memory dari OS. OS cari blok kosong di heap.
     *   free   = kembalikan blok ke OS supaya bisa dipakai lagi.
     */
    printf("STEP 2 — Heap allocation (manual):\n\n");

    int *heap_array = (int *)malloc(100 * sizeof(int));
    printf("  int *heap = malloc(100 * sizeof(int));\n");
    printf("  Ukuran:   %zu bytes\n", 100 * sizeof(int));
    printf("  Alamat:   %p (di heap, lebih rendah dari stack)\n\n",
           (void*)heap_array);

    /* Heap bisa sangat besar — hanya dibatasi RAM virtual */
    size_t big_size = 10000000;  /* 10 juta int = ~40MB */
    int *big_heap = (int *)malloc(big_size * sizeof(int));
    if (big_heap) {
        printf("  int *big = malloc(10 juta * sizeof(int));\n");
        printf("  Ukuran:   %.1f MB\n",
               (double)big_size * sizeof(int) / (1024 * 1024));
        printf("  Alamat:   %p\n", (void*)big_heap);
        printf("  ✅ Alokasi besar di heap BERHASIL.\n\n");
        free(big_heap);
    } else {
        printf("  ❌ Alokasi besar GAGAL — memory tidak cukup.\n\n");
    }

    free(heap_array);

    /* ═══════════════════════════════════════════════════════════════════════
     * 📌 SUMMARY BAGIAN 1
     * ═══════════════════════════════════════════════════════════════════════ */
    printf("┌────────────────────────────────────────────────────────────┐\n");
    printf("│  📌 SUMMARY                                                │\n");
    printf("│  • Stack = otomatis, cepat, terbatas (~8MB).               │\n");
    printf("│    Gunakan untuk variabel lokal kecil.                     │\n");
    printf("│  • Heap  = manual, fleksibel, hanya dibatasi RAM.          │\n");
    printf("│    Gunakan untuk dataset, model weights, buffer besar.     │\n");
    printf("│  • Stack grows DOWN, Heap grows UP.                        │\n");
    printf("│    Kalau bertabrakan = stack overflow → CRASH.             │\n");
    printf("└────────────────────────────────────────────────────────────┘\n\n");

    /* ⚠️ COMMON PITFALLS */
    printf("⚠️  COMMON PITFALLS:\n");
    printf("   1. Alokasi array besar di stack → stack overflow (segfault).\n");
    printf("   2. Return pointer ke stack variable (local array) → dangling!\n");
    printf("      Stack variable dihapus saat fungsi return.\n");
    printf("   3. Lupa free heap memory → memory leak.\n\n");

    printf("🐛 DEBUG TIP: Kalau program crash dengan stack overflow,\n");
    printf("   kurangi ukuran array di stack atau pindahkan ke heap.\n\n");

    /* ⏸️ CHECKPOINT */
    printf("⏸️  CHECKPOINT: Perhatikan alamat stack > alamat heap.\n");
    printf("   Kalau tidak, ada yang aneh dengan memory layout!\n\n");
}

/* =========================================================================
 * [Bagian 2 dari 4] COMMON MEMORY BUGS
 * =========================================================================
 * Bug memory adalah bug TERSULIT di-debug karena:
 *   - Bisa crash di tempat yang berbeda setiap run (non-deterministic)
 *   - Bisa "berubah" behavior saat ditambah printf (Heisenbug)
 *   - Bisa bekerja di development tapi crash di production
 *
 * 🛡️ VALGRIND = TEMAN TERBAIK:
 *   Valgrind adalah virtual machine yang memonitor SETIAP akses memory.
 *   Ia mendeteksi: leak, use-after-free, double-free, uninitialized read.
 *
 *   Analogi Backend: Seperti application performance monitoring (APM)
 *   yang trace SETIAP request — tapi untuk memory.
 */

void demo_memory_bugs(void) {
    printf("╔════════════════════════════════════════════════════════════╗\n");
    printf("║  BAGIAN 2 dari 4: Common Memory Bugs                      ║\n");
    printf("╚════════════════════════════════════════════════════════════╝\n\n");

    /* ═══════════════════════════════════════════════════════════════════════
     * BUG 1: Memory Leak (PALING UMUM DI PRODUCTION)
     * ═══════════════════════════════════════════════════════════════════════
     * Terjadi kalau malloc() tanpa free().
     *
     * 🚨 KENAPA BERBAHAYA DI ML?
     *    Training loop berjalan ribuan epoch. Tiap epoch alokasi buffer
     *    baru tanpa free = memory naik terus sampai OOM (Out of Memory).
     */
    printf("BUG 1 — Memory Leak:\n\n");

    printf("  ❌ BAD:  float *buf = malloc(1000 * sizeof(float));\n");
    printf("           return;  // buf tidak pernah di-free!\n\n");

    {
        float *no_leak = (float *)malloc(1000 * sizeof(float));
        /* ... gunakan data ... */
        free(no_leak);
        printf("  ✅ GOOD: float *buf = malloc(1000 * sizeof(float));\n");
        printf("           // ... gunakan ...\n");
        printf("           free(buf);  // selalu free!\n\n");
    }

    /* ═══════════════════════════════════════════════════════════════════════
     * BUG 2: Use After Free
     * ═══════════════════════════════════════════════════════════════════════
     * Akses memory setelah di-free. Behavior: UNDEFINED.
     * Bisa crash, bisa corrupt data lain, bisa tampak normal.
     */
    printf("BUG 2 — Use After Free:\n\n");

    printf("  ❌ BAD:  free(ptr);\n");
    printf("           printf(\"%%f\\n\", ptr[0]);  // UNDEFINED!\n\n");

    {
        int *data = (int *)malloc(10 * sizeof(int));
        data[0] = 42;
        free(data);
        data = NULL;  /* BEST PRACTICE: set ke NULL */
        /* if (data != NULL) printf("%d\n", data[0]); */
        printf("  ✅ GOOD: free(ptr);\n");
        printf("           ptr = NULL;  // set ke NULL setelah free\n");
        printf("           // akses ptr[0] sekarang akan crash (lebih baik!)\n\n");
    }

    /* ═══════════════════════════════════════════════════════════════════════
     * BUG 3: Double Free
     * ═══════════════════════════════════════════════════════════════════════
     * Memanggil free() dua kali untuk pointer yang sama.
     * Bisa corrupt memory allocator → crash di malloc berikutnya.
     */
    printf("BUG 3 — Double Free:\n\n");

    printf("  ❌ BAD:  free(ptr);\n");
    printf("           free(ptr);  // CRASH atau corruption!\n\n");

    {
        int *data = (int *)malloc(10 * sizeof(int));
        free(data);
        data = NULL;
        free(data);  /* free(NULL) = SAFE, tidak melakukan apa-apa */
        printf("  ✅ GOOD: free(ptr);\n");
        printf("           ptr = NULL;\n");
        printf("           free(ptr);  // free(NULL) = safe no-op\n\n");
    }

    /* ═══════════════════════════════════════════════════════════════════════
     * BUG 4: Buffer Overflow
     * ═══════════════════════════════════════════════════════════════════════
     * Menulis di luar batas alokasi. Bisa corrupt metadata allocator
     * atau data milik variabel lain.
     */
    printf("BUG 4 — Buffer Overflow:\n\n");

    printf("  ❌ BAD:  int *arr = malloc(5 * sizeof(int));\n");
    printf("           arr[10] = 42;  // UNDEFINED! corrupt memory lain.\n\n");

    {
        int *data = (int *)malloc(5 * sizeof(int));
        int index = 3;
        if (index >= 0 && index < 5) {
            data[index] = 42;
            printf("  ✅ GOOD: if (index >= 0 && index < size)\n");
            printf("               data[index] = 42;  // safe!\n");
        }
        free(data);
        printf("\n");
    }

    /* ═══════════════════════════════════════════════════════════════════════
     * BUG 5: Uninitialized Memory
     * ═══════════════════════════════════════════════════════════════════════
     * malloc TIDAK menginisialisasi memory! Isinya garbage (random).
     * calloc MENGINISIALISASI ke 0.
     */
    printf("BUG 5 — Uninitialized Memory:\n\n");

    printf("  ❌ BAD:  int *arr = malloc(5 * sizeof(int));\n");
    printf("           printf(\"%%d\", arr[0]);  // RANDOM VALUE!\n\n");

    {
        int *data = (int *)calloc(5, sizeof(int));
        printf("  ✅ GOOD: int *arr = calloc(5, sizeof(int));\n");
        printf("           // calloc inisialisasi ke 0\n");
        printf("           arr = [%d, %d, %d, %d, %d]\n",
               data[0], data[1], data[2], data[3], data[4]);
        free(data);
    }

    /* ═══════════════════════════════════════════════════════════════════════
     * 📌 SUMMARY BAGIAN 2
     * ═══════════════════════════════════════════════════════════════════════ */
    printf("\n┌────────────────────────────────────────────────────────────┐\n");
    printf("│  📌 SUMMARY — 5 BUG MEMORY PALING UMUM                   │\n");
    printf("├────────────────────────────────────────────────────────────┤\n");
    printf("│  1. Memory Leak      → malloc tanpa free.                  │\n");
    printf("│  2. Use After Free   → akses setelah free.                 │\n");
    printf("│  3. Double Free      → free pointer yang sama 2x.          │\n");
    printf("│  4. Buffer Overflow  → write di luar batas alokasi.        │\n");
    printf("│  5. Uninitialized    → baca hasil malloc sebelum set.      │\n");
    printf("└────────────────────────────────────────────────────────────┘\n\n");

    printf("🛡️  PERTAHANAN: Setelah setiap malloc, SELALU: free → NULL → cek.\n");
    printf("   Jalankan: valgrind --leak-check=full ./program\n\n");

    /* ⏸️ CHECKPOINT */
    printf("⏸️  CHECKPOINT: Cek dengan valgrind — harus 0 leak, 0 error!\n");
    printf("   Kalau ada error, perbaiki sebelum lanjut ke Bagian 3.\n\n");
}

/* =========================================================================
 * [Bagian 3 dari 4] MEMORY POOL — CUSTOM ALLOCATOR UNTUK ML
 * =========================================================================
 * malloc/free umum terlalu lambat untuk ML karena:
 *   1. Setiap call memerlukan system call / lock overhead
 *   2. Fragmentasi memory → allocator harus cari blok yang cocok
 *   3. Tidak cache-friendly (blok tersebar di heap)
 *
 * 💡 SOLUSI: Alokasi memory BESAR sekali, lalu manage sendiri.
 *            Ini seperti database connection pool tapi untuk memory.
 *
 * 🔄 ANALOGI:
 *   - malloc biasa = sewa ruangan per jam (overhead tinggi)
 *   - Memory pool  = sewa gedung 1 tahun, lalu bagi ruangan sendiri
 *                    (overhead rendah, predictable)
 *
 *   Analogi Teknik Elektro:
 *   - malloc = dynamic memory allocation di RTOS (bisa fail, unpredictable)
 *   - Pool   = pre-allocated circular buffer (deterministic, real-time safe)
 */

typedef struct {
    char *buffer;     /* Memory block besar (single contiguous chunk) */
    size_t capacity;  /* Total kapasitas dalam bytes */
    size_t used;      /* Berapa bytes yang sudah digunakan */
} MemoryPool;

/* "Constructor" untuk Memory Pool */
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

/* Alokasi dari pool — sangat cepat, hanya geser pointer!
 *
 *   Before alloc:
 *   ┌────────────────────────────────────────┐
 *   │  USED      │        FREE               │
 *   │            │                           │
 *   └────────────┴───────────────────────────┘
 *   ↑buffer      ↑used
 *
 *   After alloc(size):
 *   ┌────────────────────────────────────────┐
 *   │  USED          │     FREE              │
 *   │                │                       │
 *   └────────────────┴───────────────────────┘
 *   ↑buffer          ↑used
 */
void *pool_alloc(MemoryPool *pool, size_t size) {
    /* Alignment ke 8 bytes — penting untuk performa CPU!
     * Alamat yang aligned ke 8 bytes = 1 cycle access.
     * Alamat tidak aligned = bisa 2-20 cycles (penting untuk SIMD di Fase 5).
     */
    size = (size + 7) & ~7;

    if (pool->used + size > pool->capacity) {
        fprintf(stderr, "ERROR: Pool kehabisan memory!\n");
        fprintf(stderr, "  Used: %zu, Requested: %zu, Capacity: %zu\n",
                pool->used, size, pool->capacity);
        return NULL;
    }

    void *ptr = pool->buffer + pool->used;
    pool->used += size;
    return ptr;
}

/* Reset pool — "free" SEMUA sekaligus tanpa memanggil free berkali-kali */
void pool_reset(MemoryPool *pool) {
    pool->used = 0;
}

/* "Destructor" untuk Memory Pool */
void pool_destroy(MemoryPool *pool) {
    free(pool->buffer);
    pool->buffer = NULL;
    pool->capacity = 0;
    pool->used = 0;
}

void demo_memory_pool(void) {
    printf("╔════════════════════════════════════════════════════════════╗\n");
    printf("║  BAGIAN 3 dari 4: Memory Pool — Custom Allocator          ║\n");
    printf("╚════════════════════════════════════════════════════════════╝\n\n");

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 1: Buat pool 1MB
     * ═══════════════════════════════════════════════════════════════════════ */
    printf("STEP 1 — Buat memory pool (1 MB):\n\n");
    MemoryPool pool = pool_create(1024 * 1024);
    printf("  Pool created: %zu bytes capacity\n", pool.capacity);
    printf("  Pool used:    %zu bytes\n\n", pool.used);

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 2: Alokasi dari pool — JAUH lebih cepat dari malloc
     * ═══════════════════════════════════════════════════════════════════════
     *   pool_alloc = hanya tambahkan "used" pointer. Tidak ada system call,
     *   tidak ada pencarian blok kosong, tidak ada fragmentasi.
     */
    printf("STEP 2 — Alokasi dari pool:\n\n");

    float *weights = (float *)pool_alloc(&pool, 1000 * sizeof(float));
    float *biases = (float *)pool_alloc(&pool, 100 * sizeof(float));
    float *gradients = (float *)pool_alloc(&pool, 1000 * sizeof(float));

    printf("  weights   = %p  (1000 floats = %.1f KB)\n",
           (void*)weights, 1000 * sizeof(float) / 1024.0f);
    printf("  biases    = %p  (100 floats = %.1f KB)\n",
           (void*)biases, 100 * sizeof(float) / 1024.0f);
    printf("  gradients = %p  (1000 floats = %.1f KB)\n",
           (void*)gradients, 1000 * sizeof(float) / 1024.0f);
    printf("  Pool used: %zu bytes (%.2f%%)\n\n",
           pool.used, 100.0 * pool.used / pool.capacity);

    /* Isi data */
    for (int i = 0; i < 1000; i++) weights[i] = (float)i * 0.001f;
    for (int i = 0; i < 100; i++) biases[i] = 0.0f;
    for (int i = 0; i < 1000; i++) gradients[i] = 0.0f;

    printf("  weights[0..4]: %.3f %.3f %.3f %.3f %.3f\n\n",
           weights[0], weights[1], weights[2], weights[3], weights[4]);

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 3: Reset pool — semua memory "dikembalikan" sekaligus
     * ═══════════════════════════════════════════════════════════════════════
     *   Di training loop: setelah setiap epoch, reset pool lalu alokasi ulang.
     *   Tidak perlu free per-array — JAUH lebih cepat.
     */
    printf("STEP 3 — Reset pool (seperti free semua sekaligus):\n\n");

    pool_reset(&pool);
    printf("  Setelah pool_reset: used = %zu bytes\n", pool.used);
    printf("  ✅ Semua memory 'freed' dalam O(1)!\n\n");

    float *new_weights = (float *)pool_alloc(&pool, 1000 * sizeof(float));
    printf("  Re-allocated after reset: %p\n\n", (void*)new_weights);

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 4: Benchmark — Pool vs Malloc
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("STEP 4 — Benchmark: Pool vs Malloc (%d iterasi):\n\n", 100000);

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

    printf("  Pool:   %ld clocks\n", (long)pool_time);
    printf("  Malloc: %ld clocks\n", (long)malloc_time);
    if (malloc_time > 0 && pool_time > 0) {
        printf("  Pool %.1fx lebih cepat daripada malloc/free!\n",
               (double)malloc_time / pool_time);
    }

    pool_destroy(&pool);

    /* ═══════════════════════════════════════════════════════════════════════
     * 📌 SUMMARY BAGIAN 3
     * ═══════════════════════════════════════════════════════════════════════ */
    printf("\n┌────────────────────────────────────────────────────────────┐\n");
    printf("│  📌 SUMMARY                                                │\n");
    printf("│  • Memory pool = alokasi besar sekali, manage sendiri.     │\n");
    printf("│  • pool_alloc = hanya geser pointer (O(1), sangat cepat).  │\n");
    printf("│  • pool_reset = \"free\" semua sekaligus (O(1)).            │\n");
    printf("│  • Alignment 8 bytes = wajib untuk performa SIMD (Fase 5). │\n");
    printf("│  • Gunakan pool untuk buffer training loop (epoch loop).   │\n");
    printf("└────────────────────────────────────────────────────────────┘\n\n");

    /* ⚠️ COMMON PITFALLS */
    printf("⚠️  COMMON PITFALLS:\n");
    printf("   1. Pool kehabisan memory → pool_alloc return NULL.\n");
    printf("      SELALU cek return value!\n");
    printf("   2. Pointer ke pool masih digunakan setelah pool_reset →\n");
    printf("      use-after-free (karena pool_reset = free semua).\n");
    printf("   3. Lupa pool_destroy → memory leak (1x, tapi tetap leak).\n\n");

    printf("🐛 DEBUG TIP: Kalau pool_alloc return NULL, cek pool->used.\n");
    printf("   Mungkin ada memory yang tidak di-reset sebelumnya.\n\n");

    /* ⏸️ CHECKPOINT */
    printf("⏸️  CHECKPOINT: Benchmark harus menunjukkan pool > 5x lebih cepat.\n");
    printf("   Kalau tidak, mungkin compiler mengoptimasi malloc loop.\n\n");
}

/* =========================================================================
 * [Bagian 4 dari 4] RAII PATTERN — TENSOR STRUCT
 * =========================================================================
 * RAII = Resource Acquisition Is Initialization.
 *   Di C++: constructor alokasi, destructor free — otomatis.
 *   Di C:   kita simulasikan dengan pasangan create/destroy.
 *
 * 🔄 ANALOGI:
 *   - tensor_create  = buka koneksi database + siapkan query
 *   - tensor_free    = tutup koneksi + bersihkan resource
 *   - tensor_fill    = execute query dengan parameter
 *   - tensor_random  = generate mock data untuk testing
 *
 *   Ini adalah pattern KRITIS untuk ML objects:
 *   - Tensor, Layer, Model, Optimizer, Dataset — SEMUA pakai RAII.
 */

/* === Tensor: container data utama untuk ML === */
typedef struct {
    float *data;    /* flat array: data[i] untuk elemen ke-i */
    int *shape;     /* dimensi, misal [batch, height, width, channels] */
    int ndim;       /* jumlah dimensi */
    int size;       /* total elemen (product of shape) */
} Tensor;

/* Constructor: alokasi + inisialisasi */
Tensor tensor_create(int ndim, const int *shape) {
    Tensor t;
    t.ndim = ndim;
    t.shape = (int *)malloc(ndim * sizeof(int));
    memcpy(t.shape, shape, ndim * sizeof(int));

    /* Hitung total elemen: size = shape[0] * shape[1] * ... * shape[ndim-1] */
    t.size = 1;
    for (int i = 0; i < ndim; i++) {
        t.size *= shape[i];
    }

    t.data = (float *)calloc(t.size, sizeof(float));  /* calloc = zero-init */

    if (!t.shape || !t.data) {
        fprintf(stderr, "ERROR: Gagal alokasi tensor\n");
        exit(EXIT_FAILURE);
    }

    return t;
}

/* Destructor: bebaskan semua resource */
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
    printf("╔════════════════════════════════════════════════════════════╗\n");
    printf("║  BAGIAN 4 dari 4: RAII Pattern — Tensor Struct            ║\n");
    printf("╚════════════════════════════════════════════════════════════╝\n\n");

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 1: Vector 1D — neural network bias/weights
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("STEP 1 — Vector 1D (bias vector):\n\n");

    int shape1[] = {5};
    Tensor v = tensor_create(1, shape1);
    tensor_random(&v, -1.0f, 1.0f);
    tensor_print(&v, "Vector");
    printf("\n");

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 2: Matrix 2D — weight matrix
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("STEP 2 — Matrix 2D (weight matrix):\n\n");

    int shape2[] = {3, 4};
    Tensor m = tensor_create(2, shape2);
    tensor_random(&m, 0.0f, 1.0f);
    tensor_print(&m, "Matrix");
    printf("\n");

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 3: Tensor 4D — image batch (batch, H, W, channels)
     * ═══════════════════════════════════════════════════════════════════════
     *   Di CNN, input adalah batch of images:
     *   shape = [batch_size, height, width, channels]
     *   Contoh: [2, 28, 28, 1] = 2 gambar grayscale 28x28
     */
    printf("STEP 3 — Tensor 4D (image batch untuk CNN):\n\n");

    int shape4[] = {2, 28, 28, 1};
    Tensor img = tensor_create(4, shape4);
    tensor_fill(&img, 0.5f);
    tensor_print(&img, "Image batch");
    printf("\n");

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 4: Memory usage summary
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("STEP 4 — Memory usage summary:\n\n");

    printf("  %-15s %10s %12s\n", "Tensor", "Elements", "Memory");
    printf("  %-15s %10s %12s\n", "------", "--------", "------");
    printf("  %-15s %10d %10zu bytes\n",
           "Vector", v.size, (size_t)v.size * sizeof(float));
    printf("  %-15s %10d %10zu bytes\n",
           "Matrix", m.size, (size_t)m.size * sizeof(float));
    printf("  %-15s %10d %10.1f KB\n",
           "Image batch", img.size,
           (float)img.size * sizeof(float) / 1024.0f);
    printf("\n");

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 5: Bersihkan memory — WAJIB!
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("STEP 5 — Bersihkan memory (RAII — destroy pairs):\n\n");

    tensor_free(&v);
    tensor_free(&m);
    tensor_free(&img);
    printf("  tensor_free(&v); ✅\n");
    printf("  tensor_free(&m); ✅\n");
    printf("  tensor_free(&img); ✅\n\n");

    /* ═══════════════════════════════════════════════════════════════════════
     * 📌 SUMMARY BAGIAN 4
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("┌────────────────────────────────────────────────────────────┐\n");
    printf("│  📌 SUMMARY                                                │\n");
    printf("│  • RAII = Resource Acquisition Is Initialization.          │\n");
    printf("│  • Setiap struct yang alloc HARUS punya pasangan free.     │\n");
    printf("│  • Tensor = container N-dimensional dengan flat array.     │\n");
    printf("│  • Flat array: data[i] untuk semua dimensi.                │\n");
    printf("│  • shape[] = metadata untuk interpretasi dimensi.          │\n");
    printf("│  • size = product(shape[0..ndim-1]) = total elemen.        │\n");
    printf("└────────────────────────────────────────────────────────────┘\n\n");

    /* ⚠️ COMMON PITFALLS */
    printf("⚠️  COMMON PITFALLS:\n");
    printf("   1. Lupa tensor_free → memory leak (bisa GB-an di training!).\n");
    printf("   2. Shallow copy: Tensor b = a; → b.data dan a.data SAMA.\n");
    printf("      Free(a) menyebabkan b menjadi dangling pointer.\n");
    printf("   3. tensor_create tanpa cek NULL → crash kalau memory habis.\n");
    printf("   4. Akses data[i] dengan i >= size → buffer overflow.\n\n");

    printf("🐛 DEBUG TIP: Gunakan valgrind dengan --track-origins=yes\n");
    printf("   untuk melacak dari mana uninitialized value berasal.\n\n");

    /* ⏸️ CHECKPOINT */
    printf("⏸️  CHECKPOINT: Cek valgrind — 0 leak, 0 error.\n");
    printf("   Tensor punya 2 pointer (data + shape) = 2x free per tensor.\n\n");
}

/* =========================================================================
 * MAIN
 * =========================================================================
 */

int main(void) {
    printf("╔════════════════════════════════════════════════════════════╗\n");
    printf("║                                                            ║\n");
    printf("║     FASE 2 — MODUL 1: Memory Management untuk ML          ║\n");
    printf("║                                                            ║\n");
    printf("╚════════════════════════════════════════════════════════════╝\n\n");

    demo_stack_vs_heap();
    demo_memory_bugs();
    demo_memory_pool();
    demo_tensor();

    printf("╔════════════════════════════════════════════════════════════╗\n");
    printf("║  🎉 MODUL 1 SELESAI                                        ║\n");
    printf("╠════════════════════════════════════════════════════════════╣\n");
    printf("║  WAJIB: valgrind --leak-check=full ./memory               ║\n");
    printf("║  Next: 02_data_structures.c                                ║\n");
    printf("╚════════════════════════════════════════════════════════════╝\n");

    return 0;
}

/*
 * =============================================================================
 * 📝 EXERCISE
 * =============================================================================
 *
 * ⭐ Exercise 1 — MEDIUM:
 *     Implement fungsi tensor_reshape() yang mengubah shape tensor
 *     tanpa mengubah data (hanya valid jika total elemen sama).
 *
 *     💡 HINT:
 *       - Hitung new_size = product(new_shape).
 *       - Kalau new_size != t->size → error (reshape tidak valid).
 *       - Bisa in-place: free(t->shape), malloc new_shape, copy.
 *       - Atau return Tensor baru (deep copy data).
 *
 * ⭐⭐ Exercise 2 — MEDIUM:
 *     Implement tensor_add() dan tensor_multiply() (element-wise)
 *     dengan broadcasting sederhana (scalar + tensor).
 *
 *     💡 HINT:
 *       - Element-wise: c[i] = a[i] + b[i] untuk i = 0..size-1.
 *       - Broadcasting scalar: c[i] = a[i] + scalar.
 *       - Pastikan size kedua tensor sama (kecuali broadcast).
 *
 * ⭐⭐⭐ Exercise 3 — HARD:
 *     Buat "arena allocator" yang lebih sophisticated dari MemoryPool:
 *     support multiple "scopes" yang bisa di-free secara independen.
 *
 *     💡 HINT:
 *       - Arena punya array of "blocks" (chunk-chunk memory).
 *       - arena_alloc() = cari block yang masih punya space.
 *       - arena_free_scope(scope_id) = free semua block dengan scope_id.
 *       - Berguna untuk: forward pass (scope 1), backward pass (scope 2).
 *
 * ⭐⭐⭐ Exercise 4 — HARD:
 *     Implement tensor_slice() yang mengembalikan sub-tensor
 *     tanpa copy data (gunakan pointer offset).
 *     Ini mirip konsep "view" di NumPy/PyTorch.
 *
 *     💡 HINT:
 *       - Slice hanya mengubah data pointer (data += offset).
 *       - shape baru = subset dari shape lama.
 *       - strides = jarak antar elemen per dimensi.
 *       - Tensor slice TIDAK punya data sendiri — borrow dari parent!
 *
 * =============================================================================
 * 🏆 CHALLENGE (EXPERT):
 *     Implement memory-mapped file I/O (mmap) untuk load dataset besar
 *     tanpa membacanya ke RAM sepenuhnya.
 *     Ini berguna untuk dataset yang lebih besar dari RAM (out-of-core).
 *
 *     💡 HINT:
 *       - mmap(file, size) → map file ke virtual memory address space.
 *       - Akses data seperti array biasa — OS akan load page on-demand.
 *       - munmap(ptr, size) → unmap saat selesai.
 *       - Di Windows: gunakan CreateFileMapping + MapViewOfFile.
 *
 *     📚 REFERENSI:
 *       Periksa apakah sistem kamu support mmap dengan:
 *         #ifdef _WIN32 ... #else ... #endif
 * =============================================================================
 */
