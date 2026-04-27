/*
 * =============================================================================
 * FASE 4 — MODUL 3: KNN & DECISION TREE
 * =============================================================================
 *
 * 🎯 TUJUAN: Memahami dua algoritma klasik ML yang NON-PARAMETRIK.
 *
 * 📋 DAFTAR ISI:
 *   Bagian 1: K-Nearest Neighbors (KNN) ............... [~baris 70]
 *   Bagian 2: Decision Tree ........................... [~baris 200]
 *   Exercise & Challenge .............................. [~baris 380]
 *
 * ⏱️  ESTIMASI WAKTU: 60–90 menit
 *
 * 🧠 ANALOGI UTAMA:
 *   - KNN = "tanya tetangga terdekat"
 *   - Decision tree = "rangkaian pertanyaan yes/no"
 *   - Gini impurity = "seberapa campur kelas di satu node"
 *   - Information gain = "seberapa banyak informasi yang didapat dari split"
 *
 * 💡 KENAPA PENTING?
 *   - Mudah dimengerti dan di-debug
 *   - Tidak butuh gradient descent
 *   - Bekerja baik untuk banyak kasus
 *   - Fondasi untuk ensemble methods (Random Forest, XGBoost)
 *
 * COMPILE:
 *   gcc -Wall -Wextra -std=c11 -O2 -o knn_tree 03_knn_decision_tree.c -lm
 *   ./knn_tree
 *
 * CHECK MEMORY:
 *   valgrind --leak-check=full ./knn_tree
 *
 * =============================================================================
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>
#include <time.h>

/* =========================================================================
 * [Bagian 1 dari 2] K-NEAREST NEIGHBORS (KNN)
 * =========================================================================
 *
 * 🔄 ALGORITMA:
 *   1. Hitung jarak dari query point ke SEMUA training points
 *   2. Ambil K tetangga terdekat
 *   3. Vote: kelas mayoritas = prediksi
 *
 *   Analogi: Kamu pindah ke kota baru dan ingin tahu restoran terbaik.
 *   KNN = tanya 5 tetangga terdekat, pilih rekomendasi mayoritas.
 *   Tidak perlu "belajar" — cukup kenali tetangga!
 *
 * 💡 TIDAK ADA "TRAINING" — hanya memorize data!
 *   Complexity: O(n*d) per prediction (n=samples, d=features)
 */

typedef struct {
    double *features;
    int label;
} DataPoint;

typedef struct {
    DataPoint *points;
    int n_points;
    int n_features;
} KNNModel;

/* Distance functions */
double euclidean_distance(const double *a, const double *b, int n) {
    double sum = 0.0;
    for (int i = 0; i < n; i++) {
        double diff = a[i] - b[i];
        sum += diff * diff;
    }
    return sqrt(sum);
}

double manhattan_distance(const double *a, const double *b, int n) {
    double sum = 0.0;
    for (int i = 0; i < n; i++) {
        sum += fabs(a[i] - b[i]);
    }
    return sum;
}

/* KNN prediction */
int knn_predict(const KNNModel *model, const double *query, int k) {
    typedef struct { double dist; int label; } Neighbor;
    Neighbor *neighbors = (Neighbor *)malloc(model->n_points * sizeof(Neighbor));

    for (int i = 0; i < model->n_points; i++) {
        neighbors[i].dist = euclidean_distance(
            query, model->points[i].features, model->n_features);
        neighbors[i].label = model->points[i].label;
    }

    /* Partial sort: cari k terkecil (selection) */
    for (int i = 0; i < k; i++) {
        int min_idx = i;
        for (int j = i + 1; j < model->n_points; j++) {
            if (neighbors[j].dist < neighbors[min_idx].dist) {
                min_idx = j;
            }
        }
        if (min_idx != i) {
            Neighbor tmp = neighbors[i];
            neighbors[i] = neighbors[min_idx];
            neighbors[min_idx] = tmp;
        }
    }

    /* Vote */
    int max_classes = 10;
    int *votes = (int *)calloc(max_classes, sizeof(int));
    for (int i = 0; i < k; i++) {
        if (neighbors[i].label >= 0 && neighbors[i].label < max_classes) {
            votes[neighbors[i].label]++;
        }
    }

    int best_class = 0;
    for (int c = 1; c < max_classes; c++) {
        if (votes[c] > votes[best_class]) best_class = c;
    }

    free(votes);
    free(neighbors);
    return best_class;
}

void demo_knn(void) {
    printf("╔════════════════════════════════════════════════════════════╗\n");
    printf("║  BAGIAN 1: K-Nearest Neighbors (KNN)                     ║\n");
    printf("╚════════════════════════════════════════════════════════════╝\n\n");

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 1: Generate simple 2D dataset
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("STEP 1 — Generate 2D dataset (2 clusters):\n\n");

    srand(42);
    int n = 100;
    int n_features = 2;
    KNNModel model;
    model.n_points = n;
    model.n_features = n_features;
    model.points = (DataPoint *)malloc(n * sizeof(DataPoint));

    for (int i = 0; i < n; i++) {
        model.points[i].features = (double *)malloc(n_features * sizeof(double));
        if (i < n / 2) {
            /* Class 0: cluster around (2, 2) */
            model.points[i].features[0] = 2.0 + ((double)rand()/RAND_MAX - 0.5) * 2.0;
            model.points[i].features[1] = 2.0 + ((double)rand()/RAND_MAX - 0.5) * 2.0;
            model.points[i].label = 0;
        } else {
            /* Class 1: cluster around (5, 5) */
            model.points[i].features[0] = 5.0 + ((double)rand()/RAND_MAX - 0.5) * 2.0;
            model.points[i].features[1] = 5.0 + ((double)rand()/RAND_MAX - 0.5) * 2.0;
            model.points[i].label = 1;
        }
    }

    printf("  Class 0: cluster around (2, 2)\n");
    printf("  Class 1: cluster around (5, 5)\n\n");

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 2: Test predictions dengan berbagai K
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("STEP 2 — KNN predictions untuk berbagai K:\n\n");

    double test_points[][2] = {{2.0, 2.0}, {5.0, 5.0}, {3.5, 3.5}, {1.0, 1.0}};
    int n_test = 4;
    int k_values[] = {1, 3, 5, 7};

    printf("  %-18s", "Query");
    for (int ki = 0; ki < 4; ki++) printf("K=%d  ", k_values[ki]);
    printf("\n  %-18s", "-----");
    for (int ki = 0; ki < 4; ki++) printf("----  ");
    printf("\n");

    for (int t = 0; t < n_test; t++) {
        printf("  (%.1f, %.1f)        ", test_points[t][0], test_points[t][1]);
        for (int ki = 0; ki < 4; ki++) {
            int pred = knn_predict(&model, test_points[t], k_values[ki]);
            printf("->%d  ", pred);
        }
        printf("\n");
    }

    printf("\n  💡 Observations:\n");
    printf("     - (2,2) dan (5,5) jelas → semua K benar.\n");
    printf("     - (3.5,3.5) di tengah → bisa salah tergantung K.\n");
    printf("     - K kecil = sensitive to noise.\n");
    printf("     - K besar = smoother boundary, tapi bisa miss local patterns.\n\n");

    /* Cleanup */
    for (int i = 0; i < n; i++) free(model.points[i].features);
    free(model.points);

    /* ═══════════════════════════════════════════════════════════════════════
     * 📌 SUMMARY BAGIAN 1
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("┌────────────────────────────────────────────────────────────┐\n");
    printf("│  📌 SUMMARY                                                │\n");
    printf("│  • KNN = lazy learning, tidak ada training phase.          │\n");
    printf("│  • Complexity prediction = O(n*d).                         │\n");
    printf("│  • K = hyperparameter (biasanya ganjil untuk voting).      │\n");
    printf("│  • Euclidean distance paling umum.                         │\n");
    printf("└────────────────────────────────────────────────────────────┘\n\n");

    /* ⚠️ COMMON PITFALLS */
    printf("⚠️  COMMON PITFALLS:\n");
    printf("   1. Lupa normalize → distance didominasi feature besar.\n");
    printf("   2. K terlalu kecil → overfit (sensitive to noise).\n");
    printf("   3. K terlalu besar → underfit (ignore local patterns).\n\n");

    /* ⏸️ CHECKPOINT */
    printf("⏸️  CHECKPOINT: (2,2) harus class 0, (5,5) harus class 1.\n\n");
}

/* =========================================================================
 * [Bagian 2 dari 2] DECISION TREE
 * =========================================================================
 *
 * 🔄 ALGORITMA (CART - Classification And Regression Trees):
 *   1. Cari split terbaik: feature dan threshold yang memaksimalkan
 *      information gain (atau meminimalkan Gini impurity)
 *   2. Bagi data menjadi left dan right berdasarkan split
 *   3. Rekursi sampai stopping criteria (max depth, min samples)
 *
 *   Gini Impurity:
 *     G = 1 - Σ(p_k^2) untuk setiap kelas k
 *     G = 0 → pure (semua satu kelas)
 *     G = 0.5 → maximally impure (binary, 50/50 split)
 *
 *   Analogi: Decision tree = "rangkaian pertanyaan yes/no".
 *   Seperti dokter mendiagnosis: "Apakah demam? Ya → Apakah batuk? ..."
 *   Setiap pertanyaan memisahkan pasien ke kelompok yang lebih spesifik.
 */

#define MAX_DEPTH 10
#define MIN_SAMPLES 2

typedef struct TreeNode {
    int feature_idx;
    double threshold;
    int prediction;
    int n_samples;
    int is_leaf;
    struct TreeNode *left;
    struct TreeNode *right;
} TreeNode;

/* Hitung Gini impurity */
double gini_impurity(const int *labels, int n) {
    if (n == 0) return 0.0;

    int max_classes = 10;
    int *counts = (int *)calloc(max_classes, sizeof(int));
    for (int i = 0; i < n; i++) {
        if (labels[i] >= 0 && labels[i] < max_classes)
            counts[labels[i]]++;
    }

    double impurity = 1.0;
    for (int c = 0; c < max_classes; c++) {
        double p = (double)counts[c] / n;
        impurity -= p * p;
    }

    free(counts);
    return impurity;
}

/* Cari kelas majoritas */
int majority_class(const int *labels, int n) {
    int max_classes = 10;
    int *counts = (int *)calloc(max_classes, sizeof(int));
    for (int i = 0; i < n; i++) {
        if (labels[i] >= 0 && labels[i] < max_classes)
            counts[labels[i]]++;
    }
    int best = 0;
    for (int c = 1; c < max_classes; c++) {
        if (counts[c] > counts[best]) best = c;
    }
    free(counts);
    return best;
}

/* Build decision tree recursively */
TreeNode *build_tree(const double *X, const int *y, int n_samples,
                     int n_features, int depth) {
    TreeNode *node = (TreeNode *)calloc(1, sizeof(TreeNode));
    node->n_samples = n_samples;
    node->prediction = majority_class(y, n_samples);

    /* Stopping criteria */
    double current_gini = gini_impurity(y, n_samples);
    if (depth >= MAX_DEPTH || n_samples < MIN_SAMPLES || current_gini < 1e-10) {
        node->is_leaf = 1;
        return node;
    }

    /* Cari split terbaik */
    double best_gain = 0.0;
    int best_feature = -1;
    double best_threshold = 0.0;

    int *left_labels = (int *)malloc(n_samples * sizeof(int));
    int *right_labels = (int *)malloc(n_samples * sizeof(int));
    int *best_left_idx = (int *)malloc(n_samples * sizeof(int));
    int *best_right_idx = (int *)malloc(n_samples * sizeof(int));
    int best_left_n = 0, best_right_n = 0;

    for (int f = 0; f < n_features; f++) {
        for (int i = 0; i < n_samples; i++) {
            double threshold = X[i * n_features + f];

            int left_n = 0, right_n = 0;
            int left_idx[n_samples], right_idx[n_samples];

            for (int j = 0; j < n_samples; j++) {
                if (X[j * n_features + f] <= threshold) {
                    left_labels[left_n] = y[j];
                    left_idx[left_n] = j;
                    left_n++;
                } else {
                    right_labels[right_n] = y[j];
                    right_idx[right_n] = j;
                    right_n++;
                }
            }

            if (left_n == 0 || right_n == 0) continue;

            double left_gini = gini_impurity(left_labels, left_n);
            double right_gini = gini_impurity(right_labels, right_n);
            double weighted_gini = ((double)left_n / n_samples) * left_gini +
                                    ((double)right_n / n_samples) * right_gini;
            double gain = current_gini - weighted_gini;

            if (gain > best_gain) {
                best_gain = gain;
                best_feature = f;
                best_threshold = threshold;
                best_left_n = left_n;
                best_right_n = right_n;
                memcpy(best_left_idx, left_idx, left_n * sizeof(int));
                memcpy(best_right_idx, right_idx, right_n * sizeof(int));
            }
        }
    }

    if (best_feature == -1 || best_gain < 1e-10) {
        node->is_leaf = 1;
        free(left_labels); free(right_labels);
        free(best_left_idx); free(best_right_idx);
        return node;
    }

    /* Split */
    node->feature_idx = best_feature;
    node->threshold = best_threshold;
    node->is_leaf = 0;

    /* Build subtrees */
    double *left_X = (double *)malloc(best_left_n * n_features * sizeof(double));
    int *left_y = (int *)malloc(best_left_n * sizeof(int));
    double *right_X = (double *)malloc(best_right_n * n_features * sizeof(double));
    int *right_y = (int *)malloc(best_right_n * sizeof(int));

    for (int i = 0; i < best_left_n; i++) {
        memcpy(&left_X[i * n_features], &X[best_left_idx[i] * n_features],
               n_features * sizeof(double));
        left_y[i] = y[best_left_idx[i]];
    }
    for (int i = 0; i < best_right_n; i++) {
        memcpy(&right_X[i * n_features], &X[best_right_idx[i] * n_features],
               n_features * sizeof(double));
        right_y[i] = y[best_right_idx[i]];
    }

    node->left = build_tree(left_X, left_y, best_left_n, n_features, depth + 1);
    node->right = build_tree(right_X, right_y, best_right_n, n_features, depth + 1);

    free(left_X); free(left_y); free(right_X); free(right_y);
    free(left_labels); free(right_labels);
    free(best_left_idx); free(best_right_idx);

    return node;
}

/* Predict with tree */
int tree_predict(const TreeNode *node, const double *x, int n_features) {
    if (node->is_leaf) return node->prediction;

    if (x[node->feature_idx] <= node->threshold) {
        return tree_predict(node->left, x, n_features);
    } else {
        return tree_predict(node->right, x, n_features);
    }
}

/* Print tree */
void tree_print(const TreeNode *node, int depth, const char **feature_names) {
    for (int i = 0; i < depth; i++) printf("  ");

    if (node->is_leaf) {
        printf("LEAF: predict=%d (n=%d)\n", node->prediction, node->n_samples);
    } else {
        printf("if %s <= %.2f (n=%d)\n",
               feature_names ? feature_names[node->feature_idx] : "feature",
               node->threshold, node->n_samples);
        tree_print(node->left, depth + 1, feature_names);
        for (int i = 0; i < depth; i++) printf("  ");
        printf("else\n");
        tree_print(node->right, depth + 1, feature_names);
    }
}

/* Free tree */
void tree_free(TreeNode *node) {
    if (!node) return;
    tree_free(node->left);
    tree_free(node->right);
    free(node);
}

void demo_decision_tree(void) {
    printf("╔════════════════════════════════════════════════════════════╗\n");
    printf("║  BAGIAN 2: Decision Tree                                 ║\n");
    printf("╚════════════════════════════════════════════════════════════╝\n\n");

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 1: Generate data
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("STEP 1 — Generate 2D dataset:\n\n");

    srand(42);
    int n = 100, n_features = 2;
    double *X = (double *)malloc(n * n_features * sizeof(double));
    int *y = (int *)malloc(n * sizeof(int));

    for (int i = 0; i < n; i++) {
        if (i < n / 2) {
            X[i * 2 + 0] = 2.0 + ((double)rand()/RAND_MAX - 0.5) * 3.0;
            X[i * 2 + 1] = 2.0 + ((double)rand()/RAND_MAX - 0.5) * 3.0;
            y[i] = 0;
        } else {
            X[i * 2 + 0] = 5.0 + ((double)rand()/RAND_MAX - 0.5) * 3.0;
            X[i * 2 + 1] = 5.0 + ((double)rand()/RAND_MAX - 0.5) * 3.0;
            y[i] = 1;
        }
    }
    printf("  Class 0: cluster around (2, 2)\n");
    printf("  Class 1: cluster around (5, 5)\n\n");

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 2: Build tree
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("STEP 2 — Build Decision Tree (max_depth=%d):\n\n", MAX_DEPTH);

    TreeNode *root = build_tree(X, y, n, n_features, 0);

    const char *features[] = {"x1", "x2"};
    printf("  Decision Tree Structure:\n");
    tree_print(root, 0, features);

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 3: Test predictions
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("\nSTEP 3 — Predictions:\n\n");

    double tests[][2] = {{2.0, 2.0}, {5.0, 5.0}, {3.5, 3.5}};
    for (int i = 0; i < 3; i++) {
        int pred = tree_predict(root, tests[i], n_features);
        printf("  (%.1f, %.1f) -> class %d\n", tests[i][0], tests[i][1], pred);
    }

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 4: Accuracy
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("\nSTEP 4 — Accuracy on training data:\n\n");

    int correct = 0;
    for (int i = 0; i < n; i++) {
        int pred = tree_predict(root, &X[i * n_features], n_features);
        if (pred == y[i]) correct++;
    }
    printf("  Training accuracy: %.2f%%\n\n", 100.0 * correct / n);

    tree_free(root);
    free(X);
    free(y);

    /* ═══════════════════════════════════════════════════════════════════════
     * 📌 SUMMARY BAGIAN 2
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("┌────────────────────────────────────────────────────────────┐\n");
    printf("│  📌 SUMMARY                                                │\n");
    printf("│  • Decision tree = rangkaian if-else dari data.            │\n");
    printf("│  • Gini = 0 → pure node; Gini = 0.5 → perfectly mixed.     │\n");
    printf("│  • Split terbaik = maximize information gain.              │\n");
    printf("│  • Stopping criteria: max_depth, min_samples, pure node.   │\n");
    printf("│  • Prone to overfit → gunakan Random Forest!               │\n");
    printf("└────────────────────────────────────────────────────────────┘\n\n");

    /* ⚠️ COMMON PITFALLS */
    printf("⚠️  COMMON PITFALLS:\n");
    printf("   1. Depth terlalu besar → overfit (memorize data).\n");
    printf("   2. Depth terlalu kecil → underfit (too simple).\n");
    printf("   3. Continuous features → perlu threshold tuning.\n\n");

    /* ⏸️ CHECKPOINT */
    printf("⏸️  CHECKPOINT: Training accuracy harus tinggi (>90%%).\n\n");
}

/* =========================================================================
 * MAIN
 * =========================================================================
 */

int main(void) {
    printf("╔════════════════════════════════════════════════════════════╗\n");
    printf("║                                                            ║\n");
    printf("║     FASE 4 — MODUL 3: KNN & Decision Tree                 ║\n");
    printf("║                                                            ║\n");
    printf("╚════════════════════════════════════════════════════════════╝\n\n");

    demo_knn();
    demo_decision_tree();

    printf("╔════════════════════════════════════════════════════════════╗\n");
    printf("║  🎉 MODUL 3 SELESAI                                        ║\n");
    printf("╠════════════════════════════════════════════════════════════╣\n");
    printf("║  Next: 05_optimization_performa.c                          ║\n");
    printf("╚════════════════════════════════════════════════════════════╝\n");

    return 0;
}

/*
 * =============================================================================
 * 📝 EXERCISE
 * =============================================================================
 *
 * ⭐ Exercise 1 — MEDIUM:
 *     Implement weighted KNN: tetangga yang lebih dekat punya
 *     vote yang lebih besar (weight = 1/distance).
 *
 *     💡 HINT:
 *       - Jangan hitung votes sederhana.
 *       - Weighted vote = Σ(weight) per class.
 *       - weight_i = 1 / (distance_i + epsilon).
 *       - Lebih robust terhadap outlier.
 *
 * ⭐⭐ Exercise 2 — HARD:
 *     Implement KD-Tree untuk mempercepat KNN dari O(n*d)
 *     menjadi O(log n * d). Ini krusial untuk dataset besar.
 *
 *     💡 HINT:
 *       - Node menyimpan point dan split axis.
 *       - Left = points[axis] <= point[axis].
 *       - Right = points[axis] > point[axis].
 *       - Axis = depth % n_features.
 *       - Search: traverse tree, backtrack kalau perlu.
 *
 * ⭐⭐⭐ Exercise 3 — EXPERT:
 *     Implement Random Forest:
 *       - Train N decision trees, masing-masing pada random subset
 *         data (bagging) dan random subset features
 *       - Prediksi = majority vote dari semua trees
 *
 *     💡 HINT:
 *       - N = 100 trees.
 *       - Bagging = sample with replacement (bootstrap).
 *       - Feature subset = sqrt(n_features) per split.
 *       - Aggregasi = majority vote.
 *       - Biasanya jauh lebih akurat dari single tree.
 *
 * ⭐⭐⭐ Exercise 4 — EXPERT:
 *     Implement tree pruning (reduced error pruning):
 *       Train full tree, lalu prune node yang tidak improve
 *       accuracy pada validation set.
 *
 *     💡 HINT:
 *       - Bottom-up pruning.
 *       - Kalau pruning node tidak menurunkan validation accuracy,
 *         convert ke leaf.
 *       - Ini membuat tree lebih sederhana dan generalize lebih baik.
 *
 * =============================================================================
 * 🏆 CHALLENGE (EXPERT):
 *     Implement Gradient Boosted Trees dari nol:
 *       1. Start dengan prediksi rata-rata
 *       2. Hitung residual
 *       3. Fit regression tree pada residual
 *       4. Add tree ke ensemble (dengan learning rate)
 *       5. Ulangi
 *       Ini adalah dasar dari XGBoost/LightGBM!
 *
 *     💡 HINT:
 *       - Initial prediction = mean(y).
 *       - Residual = y - prediction.
 *       - Fit regression tree (predict residual).
 *       - Update: prediction += lr * tree_prediction.
 *       - N_trees = 100, lr = 0.1.
 * =============================================================================
 */
