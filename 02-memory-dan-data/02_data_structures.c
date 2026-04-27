/*
 * =============================================================================
 * FASE 2 — MODUL 2: DATA STRUCTURES UNTUK ML
 * =============================================================================
 *
 * 🎯 TUJUAN: Memahami dan implement data structures fundamental untuk ML
 *            dari nol — karena di C tidak ada std::vector, std::map, dll.
 *
 * 📋 DAFTAR ISI:
 *   Bagian 1: Dynamic Array (Vector) ................... [~baris 70]
 *   Bagian 2: Hash Table (Vocabulary) .................. [~baris 220]
 *   Bagian 3: Priority Queue (Min-Heap) ................ [~baris 380]
 *   Exercise & Challenge ............................... [~baris 530]
 *
 * ⏱️  ESTIMASI WAKTU: 60–90 menit
 *
 * 🧠 ANALOGI UTAMA:
 *   - Dynamic Array = rak buku yang bisa dipanjangkan kalau penuh
 *   - Hash Table    = indeks buku (kata kunci → nomor halaman)
 *   - Min-Heap      = antrian prioritas (yang jaraknya paling dekat dilayani dulu)
 *
 *   Analogi Backend:
 *   - Dynamic Array = auto-scaling server group (scale up when needed)
 *   - Hash Table    = Redis/Memcached key-value store
 *   - Priority Queue = task queue dengan priority (Redis Sorted Set)
 *
 *   Analogi Teknik Elektro:
 *   - Dynamic Array = circular buffer dengan dynamic resize
 *   - Hash Table    = content-addressable memory (CAM)
 *   - Min-Heap      = priority encoder / comparator tree
 *
 * 🎯 KENAPA PENTING UNTUK ML?
 *   - Dynamic Array: training loss history, batch buffer, metrics
 *   - Hash Table:    vocabulary mapping, token counting, embeddings lookup
 *   - Priority Queue: beam search (NLP), KNN top-k, sampling priority
 *
 * COMPILE:
 *   gcc -Wall -Wextra -std=c11 -g -o data_struct 02_data_structures.c -lm
 *   ./data_struct
 *
 * CHECK MEMORY:
 *   valgrind --leak-check=full ./data_struct
 *
 * =============================================================================
 */

#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdbool.h>

/* =========================================================================
 * [Bagian 1 dari 3] DYNAMIC ARRAY (VECTOR)
 * =========================================================================
 * Seperti std::vector di C++ atau list di Python — tapi dari nol.
 *
 * 🔄 CARA KERJA:
 *   - Alokasi awal: capacity = N (misal 4 atau 8)
 *   - Kalau penuh: realloc dengan capacity * 2
 *   - Amortized O(1) untuk push (seperti menabung di bank)
 *
 * 💡 KENAPA CAPACITY * 2?
 *   Analisis matematis:
 *     Total cost = n (copy elemen) + n/2 + n/4 + n/8 + ... < 2n
 *     Amortized per operasi = O(1)
 *
 *   Analogi: Kamu sewa ruangan. Kalau penuh, pindah ke ruangan 2x lebih besar.
 *   Biaya pindah = mahal, tapi jarang terjadi. Rata-rata tetap murah.
 *
 * 🎯 DI ML:
 *   - Menyimpan training losses per epoch (jumlah epoch tidak diketahui awal)
 *   - Buffer untuk batch processing
 *   - Accumulator untuk metrics (accuracy, precision, dll)
 */

typedef struct {
    float *data;
    int size;       /* Jumlah elemen yang terisi */
    int capacity;   /* Kapasitas yang dialokasi */
} FloatVector;

FloatVector vec_create(int initial_capacity) {
    FloatVector v;
    v.size = 0;
    v.capacity = initial_capacity > 0 ? initial_capacity : 8;
    v.data = (float *)malloc(v.capacity * sizeof(float));
    if (!v.data) {
        fprintf(stderr, "ERROR: vec_create malloc gagal\n");
        exit(EXIT_FAILURE);
    }
    return v;
}

void vec_push(FloatVector *v, float value) {
    if (v->size >= v->capacity) {
        v->capacity *= 2;  /* Double capacity */
        float *new_data = (float *)realloc(v->data, v->capacity * sizeof(float));
        if (!new_data) {
            fprintf(stderr, "ERROR: vec_push realloc gagal\n");
            free(v->data);
            exit(EXIT_FAILURE);
        }
        v->data = new_data;
    }
    v->data[v->size++] = value;
}

float vec_pop(FloatVector *v) {
    if (v->size == 0) {
        fprintf(stderr, "ERROR: vec_pop dari vector kosong\n");
        exit(EXIT_FAILURE);
    }
    return v->data[--v->size];
}

float vec_get(const FloatVector *v, int index) {
    if (index < 0 || index >= v->size) {
        fprintf(stderr, "ERROR: vec_get index %d out of bounds (size=%d)\n",
                index, v->size);
        exit(EXIT_FAILURE);
    }
    return v->data[index];
}

void vec_free(FloatVector *v) {
    free(v->data);
    v->data = NULL;
    v->size = 0;
    v->capacity = 0;
}

void demo_dynamic_array(void) {
    printf("╔════════════════════════════════════════════════════════════╗\n");
    printf("║  BAGIAN 1 dari 3: Dynamic Array (Vector)                  ║\n");
    printf("╚════════════════════════════════════════════════════════════╝\n\n");

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 1: Buat vector dengan capacity awal kecil
     * ═══════════════════════════════════════════════════════════════════════ */
    printf("STEP 1 — Buat vector (capacity awal = 4):\n\n");

    FloatVector losses = vec_create(4);
    printf("  FloatVector losses = vec_create(4);\n");
    printf("  Initial capacity: %d\n\n", losses.capacity);

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 2: Simulasi training loop — collect loss setiap epoch
     * ═══════════════════════════════════════════════════════════════════════
     *   Setiap kali size == capacity, vector auto-resize (capacity *= 2).
     *   Perhatikan capacity naik: 4 → 8 → 16 → 32.
     */
    printf("STEP 2 — Simulasi training loop (20 epochs):\n\n");

    float loss = 2.5f;
    printf("  %-8s %-12s %-8s %-10s\n", "Epoch", "Loss", "Size", "Capacity");
    printf("  %-8s %-12s %-8s %-10s\n", "-----", "----", "----", "--------");

    for (int epoch = 0; epoch < 20; epoch++) {
        loss *= 0.85f;  /* Loss decreasing */
        loss += ((float)rand() / RAND_MAX - 0.5f) * 0.1f;  /* Noise */
        vec_push(&losses, loss);

        printf("  %-8d %-12.4f %-8d %-10d", epoch, loss, losses.size, losses.capacity);

        /* Tandai saat resize terjadi */
        if (losses.size == losses.capacity / 2 + 1 && losses.capacity > 4) {
            printf("  ← resize!");
        }
        printf("\n");
    }

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 3: Analisis — hitung rata-rata loss 5 epoch terakhir
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("\nSTEP 3 — Analisis metric dari vector:\n\n");

    float sum = 0.0f;
    int last_n = 5;
    for (int i = losses.size - last_n; i < losses.size; i++) {
        sum += vec_get(&losses, i);
    }
    printf("  Average loss (last %d epochs): %.4f\n", last_n, sum / last_n);
    printf("  Total epochs recorded: %d\n", losses.size);
    printf("  Final capacity: %d (%.1f%% utilized)\n\n",
           losses.capacity, 100.0f * losses.size / losses.capacity);

    vec_free(&losses);

    /* ═══════════════════════════════════════════════════════════════════════
     * 📌 SUMMARY BAGIAN 1
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("┌────────────────────────────────────────────────────────────┐\n");
    printf("│  📌 SUMMARY                                                │\n");
    printf("│  • Dynamic array = array yang bisa tumbuh secara otomatis. │\n");
    printf("│  • Capacity doubles saat penuh → amortized O(1) append.    │\n");
    printf("│  • Size = elemen terisi; Capacity = ruang tersedia.        │\n");
    printf("│  • realloc() = pindahkan data ke lokasi baru yang lebih    │\n");
    printf("│    besar. Pointer lama menjadi INVALID setelah realloc!    │\n");
    printf("└────────────────────────────────────────────────────────────┘\n\n");

    /* ⚠️ COMMON PITFALLS */
    printf("⚠️  COMMON PITFALLS:\n");
    printf("   1. Simpan pointer ke v->data sebelum push, lalu push →\n");
    printf("      pointer lama mungkin invalid karena realloc!\n");
    printf("   2. vec_get dengan index negatif atau >= size → crash.\n");
    printf("   3. Lupa vec_free → memory leak (terutama vector besar).\n");
    printf("   4. Capacity terlalu kecil → resize terlalu sering (overhead).\n");
    printf("   5. Capacity terlalu besar → memory terbuang.\n\n");

    printf("🐛 DEBUG TIP: Kalau data di vector tiba-tiba berubah setelah push,\n");
    printf("   cek apakah ada pointer lama ke v->data yang tidak di-update.\n\n");

    /* ⏸️ CHECKPOINT */
    printf("⏸️  CHECKPOINT: Pastikan capacity naik 4 → 8 → 16 → 32.\n");
    printf("   Kalau tidak, ada yang salah dengan vec_push!\n\n");
}

/* =========================================================================
 * [Bagian 2 dari 3] HASH TABLE (VOCABULARY)
 * =========================================================================
 * Hash table adalah KRUSIAL untuk ML, terutama NLP:
 *   - Vocabulary mapping: "hello" → 42 (word to index)
 *   - Token counting: hitung frekuensi setiap kata
 *   - Feature hashing: convert categorical features ke numerik
 *   - Embedding lookup: index → vector embedding
 *
 * 🔄 CARA KERJA OPEN ADDRESSING:
 *   1. Hitung hash dari key → index awal
 *   2. Kalau slot sudah terisi (collision), cek slot berikutnya (probe)
 *   3. Ulangi sampai ketemu slot kosong atau key yang sama
 *
 *   Visualisasi Hash Table (capacity = 8):
 *   ┌─────┬─────┬─────┬─────┬─────┬─────┬─────┬─────┐
 *   │ PAD │ UNK │ BOS │ EOS │ the │ cat │ sat │ on  │
 *   │  0  │  1  │  2  │  3  │  4  │  5  │  6  │  7  │
 *   └─────┴─────┴─────┴─────┴─────┴─────┴─────┴─────┘
 *
 *   Kalau "mat" hash ke index 5 (collision dengan "cat"):
 *   → cek index 6, 7, 0, ... sampai ketemu slot kosong.
 *
 * 💡 KENAPA OPEN ADDRESSING?
 *   Lebih cache-friendly dari chaining (linked list) karena
 *   semua data contiguous di array — penting untuk speed di ML.
 */

#define HASH_EMPTY    0
#define HASH_OCCUPIED 1
#define HASH_DELETED  2

typedef struct {
    char *key;
    int value;
    int state;
} HashEntry;

typedef struct {
    HashEntry *entries;
    int capacity;
    int size;
} HashMap;

/* FNV-1a hash function — cepat dan distribusi bagus */
unsigned int hash_string(const char *str, int capacity) {
    unsigned int hash = 2166136261u;
    while (*str) {
        hash ^= (unsigned char)*str++;
        hash *= 16777619u;
    }
    return hash % capacity;
}

HashMap hashmap_create(int capacity) {
    HashMap hm;
    hm.capacity = capacity;
    hm.size = 0;
    hm.entries = (HashEntry *)calloc(capacity, sizeof(HashEntry));
    return hm;
}

void hashmap_put(HashMap *hm, const char *key, int value) {
    /* Resize jika load factor > 0.7 (mencegah terlalu banyak collision) */
    if ((float)hm->size / hm->capacity > 0.7f) {
        int new_cap = hm->capacity * 2;
        HashEntry *new_entries = (HashEntry *)calloc(new_cap, sizeof(HashEntry));

        /* Rehash semua entries ke array baru */
        for (int i = 0; i < hm->capacity; i++) {
            if (hm->entries[i].state == HASH_OCCUPIED) {
                unsigned int idx = hash_string(hm->entries[i].key, new_cap);
                while (new_entries[idx].state == HASH_OCCUPIED) {
                    idx = (idx + 1) % new_cap;
                }
                new_entries[idx] = hm->entries[i];
            }
        }
        free(hm->entries);
        hm->entries = new_entries;
        hm->capacity = new_cap;
    }

    unsigned int idx = hash_string(key, hm->capacity);
    while (hm->entries[idx].state == HASH_OCCUPIED) {
        if (strcmp(hm->entries[idx].key, key) == 0) {
            /* Key sudah ada, update value */
            hm->entries[idx].value = value;
            return;
        }
        idx = (idx + 1) % hm->capacity;
    }

    /* Insert new entry */
    hm->entries[idx].key = strdup(key);  /* strdup = malloc + strcpy */
    hm->entries[idx].value = value;
    hm->entries[idx].state = HASH_OCCUPIED;
    hm->size++;
}

int hashmap_get(const HashMap *hm, const char *key, int default_val) {
    unsigned int idx = hash_string(key, hm->capacity);
    int probes = 0;

    while (hm->entries[idx].state != HASH_EMPTY && probes < hm->capacity) {
        if (hm->entries[idx].state == HASH_OCCUPIED &&
            strcmp(hm->entries[idx].key, key) == 0) {
            return hm->entries[idx].value;
        }
        idx = (idx + 1) % hm->capacity;
        probes++;
    }

    return default_val;  /* Not found */
}

void hashmap_free(HashMap *hm) {
    for (int i = 0; i < hm->capacity; i++) {
        if (hm->entries[i].state == HASH_OCCUPIED) {
            free(hm->entries[i].key);
        }
    }
    free(hm->entries);
    hm->entries = NULL;
    hm->capacity = 0;
    hm->size = 0;
}

void demo_hash_table(void) {
    printf("╔════════════════════════════════════════════════════════════╗\n");
    printf("║  BAGIAN 2 dari 3: Hash Table (Vocabulary Mapping)         ║\n");
    printf("╚════════════════════════════════════════════════════════════╝\n\n");

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 1: Buat hash table dan isi dengan vocabulary
     * ═══════════════════════════════════════════════════════════════════════ */
    printf("STEP 1 — Build vocabulary (token → index):\n\n");

    HashMap vocab = hashmap_create(16);

    const char *words[] = {
        "<PAD>", "<UNK>", "<BOS>", "<EOS>",
        "the", "cat", "sat", "on", "mat",
        "dog", "ran", "in", "park", "neural",
        "network", "machine", "learning"
    };
    int n_words = sizeof(words) / sizeof(words[0]);

    for (int i = 0; i < n_words; i++) {
        hashmap_put(&vocab, words[i], i);
    }

    printf("  Vocabulary size: %d\n", vocab.size);
    printf("  Hash table capacity: %d\n", vocab.capacity);
    printf("  Load factor: %.2f (resize kalau > 0.7)\n\n",
           (float)vocab.size / vocab.capacity);

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 2: Tokenize sebuah kalimat
     * ═══════════════════════════════════════════════════════════════════════
     *   "the cat sat on the mat" → [4, 5, 6, 7, 4, 8]
     */
    printf("STEP 2 — Tokenize kalimat:\n\n");

    const char *sentence[] = {"the", "cat", "sat", "on", "the", "mat"};
    int tokens[6];

    printf("  Input:  \"the cat sat on the mat\"\n");
    printf("  Output: [");
    for (int i = 0; i < 6; i++) {
        tokens[i] = hashmap_get(&vocab, sentence[i], 1);  /* 1 = <UNK> */
        printf("%d", tokens[i]);
        if (i < 5) printf(", ");
    }
    printf("]\n\n");

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 3: Handle unknown word
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("STEP 3 — Handle unknown word:\n\n");

    int unk_token = hashmap_get(&vocab, "elephant", 1);
    printf("  Input:  \"elephant\"\n");
    printf("  Output: %d → <UNK> (unknown word)\n\n", unk_token);

    hashmap_free(&vocab);

    /* ═══════════════════════════════════════════════════════════════════════
     * 📌 SUMMARY BAGIAN 2
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("┌────────────────────────────────────────────────────────────┐\n");
    printf("│  📌 SUMMARY                                                │\n");
    printf("│  • Hash table = mapping key → value dengan O(1) average.   │\n");
    printf("│  • Collision = dua key hash ke index sama.                 │\n");
    printf("│  • Open addressing = cek slot berikutnya saat collision.   │\n");
    printf("│  • Load factor = size / capacity. Resize kalau > 0.7.      │\n");
    printf("│  • strdup() = malloc + strcpy. Jangan lupa free key-nya!   │\n");
    printf("└────────────────────────────────────────────────────────────┘\n\n");

    /* ⚠️ COMMON PITFALLS */
    printf("⚠️  COMMON PITFALLS:\n");
    printf("   1. Lupa free key (strdup) → memory leak per entry.\n");
    printf("   2. Load factor terlalu tinggi → banyak collision → O(n).\n");
    printf("   3. Hash function buruk → semua key ke index sama → O(n).\n");
    printf("   4. Resize tanpa rehash → data tidak ditemukan setelah resize.\n\n");

    printf("🐛 DEBUG TIP: Kalau hash table lambat (bukan O(1)),\n");
    printf("   cek load factor dan distribusi hash.\n\n");

    /* ⏸️ CHECKPOINT */
    printf("⏸️  CHECKPOINT: Pastikan capacity melebihi size (resize terjadi).\n");
    printf("   Kalau capacity == size, load factor = 1.0 → banyak collision!\n\n");
}

/* =========================================================================
 * [Bagian 3 dari 3] PRIORITY QUEUE (MIN-HEAP)
 * =========================================================================
 * Priority queue = struktur data yang selalu mengeluarkan elemen
 * dengan prioritas TERTINGGI (atau TERENDAH) terlebih dahulu.
 *
 * 🔄 CARA KERJA MIN-HEAP:
 *   - Representasi: array yang disusun sebagai binary tree
 *   - Parent(i) = (i - 1) / 2
 *   - Left(i)   = 2 * i + 1
 *   - Right(i)  = 2 * i + 2
 *   - Property: parent lebih kecil dari children (min-heap)
 *
 *   Visualisasi Min-Heap (array representation):
 *
 *   Index:    0     1     2     3     4     5     6
 *   Value:   0.5   1.3   1.9   3.7   2.1   4.5   5.2
 *
 *   Tree view:
 *              0.5           ← root (minimum)
 *            /     \
 *          1.3      1.9
 *         /   \    /   \
 *       3.7   2.1 4.5  5.2
 *
 *   Operasi:
 *   - push: tambahkan di akhir, lalu "bubble up"
 *   - pop:  ambil root, pindahkan last ke root, lalu "bubble down"
 *
 * 🎯 DI ML:
 *   - KNN: cari k neighbors terdekat
 *   - Beam search: keep top-k candidates di NLP
 *   - Priority sampling: process high-loss samples first
 */

typedef struct {
    float priority;  /* Key untuk ordering (misal: distance, loss, probability) */
    int data;        /* Payload (misal: label, index, token) */
} HeapItem;

typedef struct {
    HeapItem *items;
    int size;
    int capacity;
} MinHeap;

MinHeap heap_create(int capacity) {
    MinHeap h;
    h.capacity = capacity;
    h.size = 0;
    h.items = (HeapItem *)malloc(capacity * sizeof(HeapItem));
    return h;
}

void heap_swap(HeapItem *a, HeapItem *b) {
    HeapItem temp = *a;
    *a = *b;
    *b = temp;
}

/* Push: tambahkan item, lalu bubble up ke posisi yang benar */
void heap_push(MinHeap *h, float priority, int data) {
    if (h->size >= h->capacity) {
        h->capacity *= 2;
        h->items = (HeapItem *)realloc(h->items, h->capacity * sizeof(HeapItem));
    }

    /* Insert di akhir array */
    int i = h->size++;
    h->items[i].priority = priority;
    h->items[i].data = data;

    /* Bubble up: tukar dengan parent selama lebih kecil */
    while (i > 0) {
        int parent = (i - 1) / 2;
        if (h->items[i].priority < h->items[parent].priority) {
            heap_swap(&h->items[i], &h->items[parent]);
            i = parent;
        } else {
            break;
        }
    }
}

/* Pop: ambil minimum, lalu bubble down untuk restore property */
HeapItem heap_pop(MinHeap *h) {
    if (h->size == 0) {
        fprintf(stderr, "ERROR: heap_pop dari heap kosong\n");
        exit(EXIT_FAILURE);
    }

    HeapItem min = h->items[0];  /* Root = minimum */

    /* Pindahkan elemen terakhir ke root */
    h->items[0] = h->items[--h->size];

    /* Bubble down: tukar dengan child terkecil */
    int i = 0;
    while (1) {
        int left = 2 * i + 1;
        int right = 2 * i + 2;
        int smallest = i;

        if (left < h->size && h->items[left].priority < h->items[smallest].priority)
            smallest = left;
        if (right < h->size && h->items[right].priority < h->items[smallest].priority)
            smallest = right;

        if (smallest != i) {
            heap_swap(&h->items[i], &h->items[smallest]);
            i = smallest;
        } else {
            break;
        }
    }

    return min;
}

void heap_free(MinHeap *h) {
    free(h->items);
    h->items = NULL;
    h->size = 0;
    h->capacity = 0;
}

void demo_priority_queue(void) {
    printf("╔════════════════════════════════════════════════════════════╗\n");
    printf("║  BAGIAN 3 dari 3: Priority Queue (Min-Heap)               ║\n");
    printf("╚════════════════════════════════════════════════════════════╝\n\n");

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 1: Simulasi KNN — cari 3 neighbors terdekat
     * ═══════════════════════════════════════════════════════════════════════
     *   Query point vs 10 data points. Distance lebih kecil = lebih dekat.
     */
    printf("STEP 1 — Simulasi K-Nearest Neighbors (K=3):\n\n");

    /* Dummy distances dari query point ke semua data points */
    float distances[] = {5.2f, 1.3f, 3.7f, 0.8f, 2.1f, 4.5f, 1.9f, 6.0f, 0.5f, 3.2f};
    int labels[]      = {  0,    1,    0,    1,    1,    0,    1,    0,    1,    0};
    int n = 10;

    printf("  Data points (distance → label):\n");
    printf("  ");
    for (int i = 0; i < n; i++) {
        printf("[%.1f→%d] ", distances[i], labels[i]);
    }
    printf("\n\n");

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 2: Push semua distances ke min-heap
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("STEP 2 — Build min-heap dari distances:\n\n");

    MinHeap heap = heap_create(n);
    for (int i = 0; i < n; i++) {
        heap_push(&heap, distances[i], labels[i]);
    }
    printf("  Heap built: %d elements\n\n", heap.size);

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 3: Pop k=3 nearest neighbors dan vote
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("STEP 3 — Pop K=3 nearest neighbors:\n\n");

    int k = 3;
    int votes[2] = {0, 0};
    printf("  %-15s %-10s %-10s\n", "Rank", "Distance", "Label");
    printf("  %-15s %-10s %-10s\n", "----", "--------", "-----");
    for (int i = 0; i < k; i++) {
        HeapItem item = heap_pop(&heap);
        printf("  %-15d %-10.1f %-10d\n", i + 1, item.priority, item.data);
        votes[item.data]++;
    }

    printf("\n");

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 4: Voting — prediksi kelas mayoritas
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("STEP 4 — Voting (majority vote):\n\n");

    printf("  Votes: class 0 = %d, class 1 = %d\n", votes[0], votes[1]);
    int prediction = votes[0] > votes[1] ? 0 : 1;
    printf("  Prediction: class %d\n\n", prediction);

    heap_free(&heap);

    /* ═══════════════════════════════════════════════════════════════════════
     * 📌 SUMMARY BAGIAN 3
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("┌────────────────────────────────────────────────────────────┐\n");
    printf("│  📌 SUMMARY                                                │\n");
    printf("│  • Min-Heap = binary tree di mana parent < children.       │\n");
    printf("│  • Representasi array: parent(i)=(i-1)/2, left=2i+1.      │\n");
    printf("│  • push = O(log n): insert di akhir, bubble up.            │\n");
    printf("│  • pop  = O(log n): ambil root, bubble down.               │\n");
    printf("│  • peek = O(1): lihat root tanpa menghapus.                │\n");
    printf("│  • Di ML: KNN top-k, beam search, priority sampling.       │\n");
    printf("└────────────────────────────────────────────────────────────┘\n\n");

    /* ⚠️ COMMON PITFALLS */
    printf("⚠️  COMMON PITFALLS:\n");
    printf("   1. heap_pop dari heap kosong → crash.\n");
    printf("   2. Lupa heap_free → memory leak.\n");
    printf("   3. Salah implement bubble up/down → heap property rusak.\n");
    printf("   4. Menggunakan array yang tidak contiguous (harus flat array).\n\n");

    printf("🐛 DEBUG TIP: Verifikasi heap property setelah push/pop:\n");
    printf("   for (i=1; i<size; i++) assert(heap[i] >= heap[(i-1)/2]);\n\n");

    /* ⏸️ CHECKPOINT */
    printf("⏸️  CHECKPOINT: Pastikan 3 neighbors terdekat adalah:\n");
    printf("   distance 0.5, 0.8, 1.3 (terurut dari terkecil).\n\n");
}

/* =========================================================================
 * MAIN
 * =========================================================================
 */

int main(void) {
    printf("╔════════════════════════════════════════════════════════════╗\n");
    printf("║                                                            ║\n");
    printf("║     FASE 2 — MODUL 2: Data Structures untuk ML            ║\n");
    printf("║                                                            ║\n");
    printf("╚════════════════════════════════════════════════════════════╝\n\n");

    srand(42);

    demo_dynamic_array();
    demo_hash_table();
    demo_priority_queue();

    printf("╔════════════════════════════════════════════════════════════╗\n");
    printf("║  🎉 MODUL 2 SELESAI                                        ║\n");
    printf("╠════════════════════════════════════════════════════════════╣\n");
    printf("║  Next: ../03-matematika-ml/01_linear_algebra.c             ║\n");
    printf("╚════════════════════════════════════════════════════════════╝\n");

    return 0;
}

/*
 * =============================================================================
 * 📝 EXERCISE
 * =============================================================================
 *
 * ⭐ Exercise 1 — MEDIUM:
 *     Implement fungsi vec_sort() menggunakan quicksort.
 *     Gunakan function pointer untuk custom comparator.
 *
 *     💡 HINT:
 *       - qsort() dari <stdlib.h> bisa dipakai langsung.
 *       - Atau tulis quicksort sendiri: pivot, partition, recurse.
 *       - Comparator: int cmp(const void *a, const void *b).
 *
 * ⭐⭐ Exercise 2 — MEDIUM:
 *     Implement MaxHeap (bukan MinHeap).
 *     Gunakan MaxHeap untuk implement "top-K" yang efisien:
 *     dari 1 juta elemen, cari 10 terbesar dengan O(n log k).
 *
 *     💡 HINT:
 *       - MaxHeap: parent > children (reverse comparator).
 *       - Top-K: maintain heap berukuran K. Kalau elemen baru > root,
 *         replace root dan heapify.
 *       - Lebih efisien dari sort seluruh array (O(n log n)).
 *
 * ⭐⭐ Exercise 3 — HARD:
 *     Tambahkan hashmap_delete() dan hashmap_iterate() ke hash table.
 *
 *     💡 HINT:
 *       - Delete: tandai entry sebagai HASH_DELETED (bukan HASH_EMPTY).
 *       - Kenapa DELETED bukan EMPTY? Karena probe chain bisa putus
 *         kalau slot di-tandai EMPTY.
 *       - Iterate: loop semua slot, print yang OCCUPIED.
 *
 * ⭐⭐⭐ Exercise 4 — HARD:
 *     Implement Trie data structure untuk prefix matching.
 *     Di NLP, ini berguna untuk autocomplete dan subword tokenization.
 *
 *     💡 HINT:
 *       - TrieNode punya array of 26 pointers (a-z) + flag is_end_of_word.
 *       - Insert: traverse/create nodes per karakter.
 *       - Search: traverse nodes, return true kalau is_end_of_word.
 *       - Prefix: traverse nodes, return true kalau path ada (meski bukan word).
 *
 * =============================================================================
 * 🏆 CHALLENGE (EXPERT):
 *     Implement Byte-Pair Encoding (BPE) tokenizer menggunakan hash table
 *     dan priority queue. BPE adalah tokenizer yang digunakan oleh GPT.
 *
 *     Steps:
 *       1. Mulai dari karakter individual
 *       2. Hitung frekuensi setiap pair yang berdekatan
 *       3. Merge pair paling frequent
 *       4. Ulangi sampai vocabulary size tercapai
 *
 *     💡 HINT:
 *       - Hash table: count frekuensi pair (string pair → count).
 *       - Max-Heap: cari pair dengan frekuensi tertinggi.
 *       - Replace pair dengan token baru di seluruh corpus.
 *       - Update hash table dan heap setelah setiap merge.
 *
 *     📚 REFERENSI:
 *       Baca paper "Neural Machine Translation of Rare Words with Subword
 *       Units" (Sennrich et al., 2016) untuk detail algoritma BPE.
 * =============================================================================
 */
