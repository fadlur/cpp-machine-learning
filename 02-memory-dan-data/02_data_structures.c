/*
 * =============================================================================
 * FASE 2 — MODUL 2: DATA STRUCTURES UNTUK ML
 * =============================================================================
 *
 * Data structures yang paling sering digunakan di ML implementations:
 * - Dynamic Array (vector) - untuk dataset yang grow
 * - Hash Table - untuk vocabulary/tokenizer
 * - Linked List - untuk memory pool free list
 * - Priority Queue - untuk beam search, top-k
 *
 * Kita implement semua dari nol karena pemahaman ini krusial
 * untuk optimize ML systems.
 *
 * COMPILE:
 * gcc -Wall -Wextra -std=c11 -g -o data_struct 02_data_structures.c -lm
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
 * BAGIAN 1: Dynamic Array (Vector)
 * =========================================================================
 * Seperti std::vector di C++ atau slice di Go.
 * Capacity doubles saat penuh (amortized O(1) append).
 *
 * Di ML digunakan untuk:
 * - Menyimpan training samples yang jumlahnya belum diketahui
 * - Buffer untuk batch processing
 * - Accumulator untuk metrics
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
    printf("=== BAGIAN 1: Dynamic Array ===\n\n");

    FloatVector losses = vec_create(4);

    /* Simulasi training loop - collect loss setiap epoch */
    printf("Simulating training losses:\n");
    float loss = 2.5f;
    for (int epoch = 0; epoch < 20; epoch++) {
        loss *= 0.85f;  /* Loss decreasing */
        loss += ((float)rand() / RAND_MAX - 0.5f) * 0.1f;  /* Noise */
        vec_push(&losses, loss);
        printf("  Epoch %2d: loss=%.4f (size=%d, capacity=%d)\n",
               epoch, loss, losses.size, losses.capacity);
    }

    /* Hitung average dari 5 terakhir */
    float sum = 0.0f;
    int last_n = 5;
    for (int i = losses.size - last_n; i < losses.size; i++) {
        sum += vec_get(&losses, i);
    }
    printf("\nAverage last %d losses: %.4f\n", last_n, sum / last_n);

    vec_free(&losses);
    printf("\n");
}

/* =========================================================================
 * BAGIAN 2: Hash Table
 * =========================================================================
 * Hash table adalah KRUSIAL untuk ML, terutama NLP:
 * - Vocabulary mapping: "hello" -> 42 (word to index)
 * - Token counting: hitung frekuensi setiap kata
 * - Feature hashing: convert categorical features
 * - Lookup table: embeddings
 *
 * Implementasi: Open addressing dengan linear probing.
 * (Lebih cache-friendly dari chaining untuk dataset ML)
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

/* Simple hash function (FNV-1a) */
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
    /* Resize jika load factor > 0.7 */
    if ((float)hm->size / hm->capacity > 0.7f) {
        int new_cap = hm->capacity * 2;
        HashEntry *new_entries = (HashEntry *)calloc(new_cap, sizeof(HashEntry));

        /* Rehash semua entries */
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

    /* Insert new */
    hm->entries[idx].key = strdup(key);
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
    printf("=== BAGIAN 2: Hash Table (Vocabulary) ===\n\n");

    /* Simulasi tokenizer vocabulary */
    HashMap vocab = hashmap_create(16);

    /* Build vocabulary */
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

    printf("Vocabulary size: %d\n", vocab.size);
    printf("Hash table capacity: %d\n", vocab.capacity);
    printf("Load factor: %.2f\n\n", (float)vocab.size / vocab.capacity);

    /* Tokenize sebuah kalimat */
    const char *sentence[] = {"the", "cat", "sat", "on", "the", "mat"};
    int tokens[6];

    printf("Tokenizing: \"the cat sat on the mat\"\n");
    printf("Tokens: [");
    for (int i = 0; i < 6; i++) {
        tokens[i] = hashmap_get(&vocab, sentence[i], 1);  /* 1 = <UNK> */
        printf("%d", tokens[i]);
        if (i < 5) printf(", ");
    }
    printf("]\n");

    /* Cek unknown word */
    int unk_token = hashmap_get(&vocab, "elephant", 1);
    printf("\"elephant\" -> %d (UNK)\n\n", unk_token);

    hashmap_free(&vocab);
}

/* =========================================================================
 * BAGIAN 3: Priority Queue (Min-Heap)
 * =========================================================================
 * Di ML digunakan untuk:
 * - Beam search (NLP/seq2seq) - keep top-k candidates
 * - KNN - find k nearest neighbors
 * - Training scheduler - process samples by priority
 */

typedef struct {
    float priority;
    int data;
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

void heap_push(MinHeap *h, float priority, int data) {
    if (h->size >= h->capacity) {
        h->capacity *= 2;
        h->items = (HeapItem *)realloc(h->items, h->capacity * sizeof(HeapItem));
    }

    /* Insert di akhir */
    int i = h->size++;
    h->items[i].priority = priority;
    h->items[i].data = data;

    /* Bubble up */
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

HeapItem heap_pop(MinHeap *h) {
    if (h->size == 0) {
        fprintf(stderr, "ERROR: heap_pop dari heap kosong\n");
        exit(EXIT_FAILURE);
    }

    HeapItem min = h->items[0];
    h->items[0] = h->items[--h->size];

    /* Bubble down */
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
    printf("=== BAGIAN 3: Priority Queue (KNN demo) ===\n\n");

    /* Simulasi KNN: cari 3 neighbors terdekat */
    printf("Simulating K-Nearest Neighbors (K=3)\n\n");

    /* Dummy distances dari query point ke semua data points */
    float distances[] = {5.2f, 1.3f, 3.7f, 0.8f, 2.1f, 4.5f, 1.9f, 6.0f, 0.5f, 3.2f};
    int labels[]      = {  0,    1,    0,    1,    1,    0,    1,    0,    1,    0};
    int n = 10;

    MinHeap heap = heap_create(n);

    /* Push semua distances */
    for (int i = 0; i < n; i++) {
        heap_push(&heap, distances[i], labels[i]);
    }

    /* Pop k nearest */
    int k = 3;
    int votes[2] = {0, 0};
    printf("K=%d Nearest Neighbors:\n", k);
    for (int i = 0; i < k; i++) {
        HeapItem item = heap_pop(&heap);
        printf("  Distance=%.1f, Label=%d\n", item.priority, item.data);
        votes[item.data]++;
    }

    int prediction = votes[0] > votes[1] ? 0 : 1;
    printf("\nVotes: class 0 = %d, class 1 = %d\n", votes[0], votes[1]);
    printf("Prediction: class %d\n\n", prediction);

    heap_free(&heap);
}

/* =========================================================================
 * MAIN
 * =========================================================================
 */

int main(void) {
    printf("============================================================\n");
    printf("  FASE 2 - MODUL 2: Data Structures untuk ML\n");
    printf("============================================================\n\n");

    srand(42);

    demo_dynamic_array();
    demo_hash_table();
    demo_priority_queue();

    printf("============================================================\n");
    printf("  MODUL 2 SELESAI\n");
    printf("============================================================\n");
    printf("Next: ../03-matematika-ml/01_linear_algebra.c\n");

    return 0;
}

/*
 * =============================================================================
 * EXERCISE
 * =============================================================================
 *
 * Exercise 1: Implement fungsi vec_sort() menggunakan quicksort.
 *             Gunakan function pointer untuk custom comparator.
 *
 * Exercise 2: Implement MaxHeap (bukan MinHeap).
 *             Gunakan MaxHeap untuk implement "top-K" yang efisien:
 *             dari 1 juta elemen, cari 10 terbesar dengan O(n log k).
 *
 * Exercise 3: Tambahkan hashmap_delete() dan hashmap_iterate()
 *             ke hash table implementation.
 *
 * Exercise 4: Implement Trie data structure untuk prefix matching.
 *             Di NLP, ini berguna untuk autocomplete dan subword tokenization.
 *
 * =============================================================================
 * CHALLENGE: Implement sebuah Byte-Pair Encoding (BPE) tokenizer
 *            menggunakan hash table dan priority queue.
 *            BPE adalah tokenizer yang digunakan oleh GPT.
 *            Steps:
 *            1. Mulai dari karakter individual
 *            2. Hitung frekuensi setiap pair yang berdekatan
 *            3. Merge pair paling frequent
 *            4. Ulangi sampai vocabulary size tercapai
 * =============================================================================
 */
