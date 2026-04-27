/*
 * =============================================================================
 * FASE 3 — MODUL 3: TEORI PROBABILITAS UNTUK ML
 * =============================================================================
 *
 * 🎯 TUJUAN: Memahami probabilitas sebagai fondasi ML —
 *            semua model ML pada dasarnya memodelkan distribusi probabilitas.
 *
 * 📋 DAFTAR ISI:
 *   Bagian 1: Aturan Dasar Probabilitas ............... [~baris 70]
 *   Bagian 2: MLE vs MAP Estimation ................... [~baris 180]
 *   Bagian 3: Naive Bayes Classifier .................. [~baris 320]
 *   Bagian 4: Independence & Mutual Information ....... [~baris 460]
 *   Bagian 5: Sampling & Monte Carlo .................. [~baris 540]
 *   Bagian 6: MLE = Loss Functions .................... [~baris 640]
 *   Exercise & Challenge .............................. [~baris 750]
 *
 * ⏱️  ESTIMASI WAKTU: 90–120 menit
 *
 * 🧠 ANALOGI UTAMA:
 *   - Probabilitas      = "tingkat kepercayaan" (0 = mustahil, 1 = pasti)
 *   - Prior             = asumsi awal sebelum melihat bukti
 *   - Likelihood        = seberapa cocok bukti dengan hipotesis
 *   - Posterior         = kepercayaan setelah melihat bukti
 *   - Bayes theorem     = update kepercayaan secara rasional
 *   - Monte Carlo       = "coba-coba" random untuk estimasi
 *
 *   Analogi Teknik Elektro:
 *   - Noise analysis    = distribusi probabilitas
 *   - Signal detection  = hypothesis testing
 *   - Kalman filter     = Bayesian estimation
 *   - BER               = conditional probability
 *
 *   Analogi Backend:
 *   - A/B testing       = hypothesis testing dengan p-value
 *   - Fraud detection   = P(fraud|transaction) via Bayes
 *   - Recommendation    = P(click|user, item)
 *
 * 🎯 KENAPA PENTING UNTUK ML?
 *   - Linear Regression:    P(y|x,w) = N(y; wx+b, σ²)
 *   - Logistic Regression:  P(y=1|x) = sigmoid(wx+b)
 *   - Naive Bayes:          P(y|x) ∝ P(x|y) * P(y)
 *   - GAN:                  Generate samples dari P(data)
 *   - VAE:                  Belajar distribusi latent P(z|x)
 *
 * COMPILE:
 *   gcc -Wall -Wextra -std=c11 -O2 -o probability 03_probability_theory.c -lm
 *   ./probability
 *
 * CHECK MEMORY:
 *   valgrind --leak-check=full ./probability
 *
 * =============================================================================
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>
#include <time.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* =========================================================================
 * [Bagian 1 dari 6] ATURAN DASAR PROBABILITAS
 * =========================================================================
 *
 * 🔄 ATURAN FUNDAMENTAL:
 *   Product Rule:  P(A, B) = P(A|B) * P(B) = P(B|A) * P(A)
 *   Sum Rule:      P(A) = Σ_B P(A, B) = Σ_B P(A|B) * P(B)
 *   Bayes:         P(A|B) = P(B|A) * P(A) / P(B)
 *
 *   Analogi: Kamu adalah detektif.
 *   - Prior P(A)       = "seberapa curiga kamu terhadap tersangka A sebelum bukti"
 *   - Likelihood P(B|A)= "seberapa mungkin bukti B muncul kalau A bersalah"
 *   - Posterior P(A|B) = "seberapa curiga kamu setelah melihat bukti B"
 *
 * 💡 CONTOH KLASIK (Medical Diagnosis):
 *   Penyakit langka: P(disease) = 0.001
 *   Test sensitivity: P(positive|disease) = 0.99
 *   Test specificity: P(negative|healthy) = 0.95
 *   Pertanyaan: P(disease|positive) = ?
 *
 *   Kebanyakan orang tebak ~95%. Jawaban sebenarnya: ~1.9%!
 *   Kenapa? Karena prior (penyakit langka) sangat mempengaruhi posterior.
 */

void demo_probability_basics(void) {
    printf("╔════════════════════════════════════════════════════════════╗\n");
    printf("║  BAGIAN 1 dari 6: Aturan Dasar Probabilitas              ║\n");
    printf("╚════════════════════════════════════════════════════════════╝\n\n");

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 1: Definisikan probabilitas
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("STEP 1 — Medical Diagnosis (Bayes Theorem in action):\n\n");

    double p_disease = 0.001;
    double p_healthy = 1.0 - p_disease;
    double p_pos_given_disease = 0.99;   /* sensitivity */
    double p_neg_given_healthy = 0.95;   /* specificity */
    double p_pos_given_healthy = 1.0 - p_neg_given_healthy;  /* false positive */

    printf("  P(disease)              = %.4f  (prior)\n", p_disease);
    printf("  P(positive|disease)     = %.4f  (sensitivity / true positive)\n", p_pos_given_disease);
    printf("  P(negative|healthy)     = %.4f  (specificity / true negative)\n", p_neg_given_healthy);
    printf("  P(positive|healthy)     = %.4f  (false positive rate)\n\n", p_pos_given_healthy);

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 2: Apply Bayes theorem
     * ═══════════════════════════════════════════════════════════════════════
     *   P(disease|pos) = P(pos|disease) * P(disease) / P(pos)
     *   P(pos) = P(pos|disease)*P(disease) + P(pos|healthy)*P(healthy)
     */
    printf("STEP 2 — Apply Bayes Theorem:\n\n");

    double p_pos = p_pos_given_disease * p_disease +
                   p_pos_given_healthy * p_healthy;

    double p_disease_given_pos = p_pos_given_disease * p_disease / p_pos;

    printf("  P(positive) = P(pos|disease)*P(disease) + P(pos|healthy)*P(healthy)\n");
    printf("              = %.4f * %.4f + %.4f * %.4f\n",
           p_pos_given_disease, p_disease, p_pos_given_healthy, p_healthy);
    printf("              = %.4f\n\n", p_pos);

    printf("  P(disease|positive) = %.4f / %.4f\n",
           p_pos_given_disease * p_disease, p_pos);
    printf("                      = %.4f (= %.1f%%)\n\n",
           p_disease_given_pos, p_disease_given_pos * 100);

    printf("  ⚠️  Hanya ~%.0f%% orang yang test positif benar-benar sakit!\n",
           p_disease_given_pos * 100);
    printf("     Ini karena penyakit langka → banyak false positive.\n\n");

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 3: Breakdown per 100,000 orang
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("STEP 3 — Breakdown (per 100,000 orang):\n\n");

    int population = 100000;
    int sick = (int)(population * p_disease);
    int healthy = population - sick;
    int true_pos = (int)(sick * p_pos_given_disease);
    int false_pos = (int)(healthy * p_pos_given_healthy);

    printf("    Sakit:       %6d orang\n", sick);
    printf("    Sehat:       %6d orang\n", healthy);
    printf("    True +  :    %6d (sakit & test positif)\n", true_pos);
    printf("    False + :    %6d (sehat tapi test positif!)\n", false_pos);
    printf("    Total + :    %6d\n", true_pos + false_pos);
    printf("    P(sakit|+) = %d / %d = %.4f\n\n",
           true_pos, true_pos + false_pos,
           (double)true_pos / (true_pos + false_pos));

    /* ═══════════════════════════════════════════════════════════════════════
     * 📌 SUMMARY BAGIAN 1
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("┌────────────────────────────────────────────────────────────┐\n");
    printf("│  📌 SUMMARY                                                │\n");
    printf("│  • Bayes: P(A|B) = P(B|A) * P(A) / P(B).                   │\n");
    printf("│  • Prior MATTERS! Jangan ignore base rate.                 │\n");
    printf("│  • P(pos) = marginalization: sum over hidden variables.    │\n");
    printf("│  • Di ML: prior = asumsi awal tentang model/weights.       │\n");
    printf("└────────────────────────────────────────────────────────────┘\n\n");

    /* ⚠️ COMMON PITFALLS */
    printf("⚠️  COMMON PITFALLS:\n");
    printf("   1. Ignore prior (base rate fallacy).\n");
    printf("   2. Confuse P(A|B) dengan P(B|A).\n");
    printf("   3. Lupa normalize dengan P(B) di denominator.\n\n");

    /* ⏸️ CHECKPOINT */
    printf("⏸️  CHECKPOINT: P(disease|positive) harus ≈ 0.02 (bukan 0.95!).\n\n");
}

/* =========================================================================
 * [Bagian 2 dari 6] MLE VS MAP ESTIMATION
 * =========================================================================
 * BAYES THEOREM (versi ML):
 *   P(model|data) = P(data|model) * P(model) / P(data)
 *   posterior     = likelihood    * prior     / evidence
 *
 * 🔄 PERBEDAAN MLE DAN MAP:
 *   MLE: argmax P(data|model)  — hanya lihat data
 *   MAP: argmax P(model|data)  — data + prior belief
 *
 *   Analogi: MLE = detektif yang hanya percaya bukti.
 *            MAP = detektif yang juga punya intuisi/pengalaman.
 *
 * 💡 FUN FACT:
 *   L2 regularization = Gaussian prior pada weights!
 *   L1 regularization = Laplace prior pada weights!
 */

/* Gaussian likelihood: P(data|mean, std) */
double gaussian_log_likelihood(const double *data, int n,
                               double mean, double std) {
    double ll = 0.0;
    for (int i = 0; i < n; i++) {
        double z = (data[i] - mean) / std;
        ll += -0.5 * z * z - log(std) - 0.5 * log(2.0 * M_PI);
    }
    return ll;
}

/* Generate normal random (Box-Muller) */
static double randn(void) {
    double u1 = (double)(rand() + 1) / (RAND_MAX + 1.0);
    double u2 = (double)rand() / RAND_MAX;
    return sqrt(-2.0 * log(u1)) * cos(2.0 * M_PI * u2);
}

void demo_mle_map(void) {
    printf("╔════════════════════════════════════════════════════════════╗\n");
    printf("║  BAGIAN 2 dari 6: MLE vs MAP Estimation                  ║\n");
    printf("╚════════════════════════════════════════════════════════════╝\n\n");

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 1: Generate data (hanya 3 sampel!)
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("STEP 1 — Generate data (hanya 3 sampel):\n\n");

    srand(42);
    double true_mean = 5.0;
    double true_std = 1.0;

    int n_data = 3;
    double data[3];
    for (int i = 0; i < n_data; i++) {
        data[i] = true_mean + true_std * randn();
    }

    printf("  True mean: %.2f, True std: %.2f\n", true_mean, true_std);
    printf("  Data (%d samples): [", n_data);
    for (int i = 0; i < n_data; i++) {
        printf("%.2f%s", data[i], i < n_data - 1 ? ", " : "");
    }
    printf("]\n\n");

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 2: MLE = sample mean
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("STEP 2 — MLE (Maximum Likelihood Estimation):\n\n");

    double mle_mean = 0.0;
    for (int i = 0; i < n_data; i++) mle_mean += data[i];
    mle_mean /= n_data;

    printf("  MLE mean = sample mean = %.4f\n", mle_mean);
    printf("  ⚠️  Dengan data sedikit, MLE bisa jauh dari truth.\n\n");

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 3: MAP = compromise antara prior dan data
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("STEP 3 — MAP (Maximum A Posteriori):\n\n");

    double prior_mean = 4.0;
    double prior_std = 2.0;
    double prior_precision = 1.0 / (prior_std * prior_std);
    double data_precision = 1.0 / (true_std * true_std);

    double map_mean = (prior_precision * prior_mean +
                       n_data * data_precision * mle_mean) /
                      (prior_precision + n_data * data_precision);

    printf("  Prior: N(mean; %.1f, %.1f)  (belief: mean sekitar %.1f)\n",
           prior_mean, prior_std, prior_mean);
    printf("  MAP mean = %.4f\n", map_mean);
    printf("  ✅ MAP = compromise antara prior (%.1f) dan data (%.4f).\n\n",
           prior_mean, mle_mean);

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 4: Grid search untuk visualisasi posterior landscape
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("STEP 4 — Log-posterior landscape (grid search):\n\n");

    printf("  %-8s %-12s %-12s %-12s\n",
           "mean", "log_lik", "log_prior", "log_post");
    printf("  %-8s %-12s %-12s %-12s\n",
           "----", "-------", "---------", "--------");

    double best_mean = 0, best_post = -1e20;
    for (double m = 2.0; m <= 8.0; m += 0.5) {
        double log_lik = gaussian_log_likelihood(data, n_data, m, true_std);
        double z = (m - prior_mean) / prior_std;
        double log_prior = -0.5 * z * z;
        double log_post = log_lik + log_prior;

        /* ASCII bar */
        int bar_len = (int)((log_post + 20) * 2);
        if (bar_len < 0) bar_len = 0;
        if (bar_len > 40) bar_len = 40;

        printf("  %-8.1f %-12.2f %-12.2f %-12.2f ", m, log_lik, log_prior, log_post);
        for (int b = 0; b < bar_len; b++) printf("#");
        printf("\n");

        if (log_post > best_post) {
            best_post = log_post;
            best_mean = m;
        }
    }

    printf("\n  Grid search MAP mean = %.1f (analytical = %.4f)\n\n",
           best_mean, map_mean);

    /* ═══════════════════════════════════════════════════════════════════════
     * 📌 SUMMARY BAGIAN 2
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("┌────────────────────────────────────────────────────────────┐\n");
    printf("│  📌 SUMMARY                                                │\n");
    printf("│  • MLE = maximize P(data|model) — hanya lihat data.        │\n");
    printf("│  • MAP = maximize P(model|data) — data + prior.            │\n");
    printf("│  • L2 regularization = Gaussian prior (weights kecil).     │\n");
    printf("│  • L1 regularization = Laplace prior (weights sparse).     │\n");
    printf("│  • Data sedikit → MAP lebih baik dari MLE.                 │\n");
    printf("└────────────────────────────────────────────────────────────┘\n\n");

    /* ⚠️ COMMON PITFALLS */
    printf("⚠️  COMMON PITFALLS:\n");
    printf("   1. MLE dengan data sedikit → overfit.\n");
    printf("   2. Prior terlalu kuat → ignore data.\n");
    printf("   3. Lupa log-likelihood untuk numerical stability.\n\n");

    /* ⏸️ CHECKPOINT */
    printf("⏸️  CHECKPOINT: MAP mean harus di antara prior_mean dan mle_mean.\n\n");
}

/* =========================================================================
 * [Bagian 3 dari 6] NAIVE BAYES CLASSIFIER
 * =========================================================================
 * Naive Bayes = classifier berbasis Bayes theorem dengan asumsi independence.
 *
 * 🔄 RUMUS:
 *   P(class|features) = P(features|class) * P(class) / P(features)
 *
 *   "Naive" assumption: features independent given class.
 *   P(x1,x2,...,xn|class) = P(x1|class) * P(x2|class) * ... * P(xn|class)
 *
 *   Meskipun asumsi ini hampir tidak pernah benar,
 *   Naive Bayes bekerja surprisingly well dalam praktek
 *   (terutama untuk text classification/spam filtering).
 *
 *   Analogi: Kamu menebak bunga dari warna dan bentuk.
 *   Naive Bayes asumsikan warna dan bentuk independent —
 *   padahal mungkin bunga merah biasanya berbentuk tertentu.
 *   Tapi tetap works karena cukup discriminative.
 */

#define NB_MAX_CLASSES   3
#define NB_MAX_FEATURES  4

typedef struct {
    int n_classes;
    int n_features;
    double means[NB_MAX_CLASSES][NB_MAX_FEATURES];
    double stds[NB_MAX_CLASSES][NB_MAX_FEATURES];
    double class_prior[NB_MAX_CLASSES];
    int class_counts[NB_MAX_CLASSES];
} NaiveBayes;

void nb_fit(NaiveBayes *nb, const double *X, const int *y,
            int n_samples, int n_features, int n_classes) {
    nb->n_classes = n_classes;
    nb->n_features = n_features;

    memset(nb->class_counts, 0, sizeof(nb->class_counts));
    memset(nb->means, 0, sizeof(nb->means));
    memset(nb->stds, 0, sizeof(nb->stds));

    /* Hitung mean per class per feature */
    for (int i = 0; i < n_samples; i++) {
        int c = y[i];
        nb->class_counts[c]++;
        for (int f = 0; f < n_features; f++) {
            nb->means[c][f] += X[i * n_features + f];
        }
    }
    for (int c = 0; c < n_classes; c++) {
        nb->class_prior[c] = (double)nb->class_counts[c] / n_samples;
        for (int f = 0; f < n_features; f++) {
            if (nb->class_counts[c] > 0) {
                nb->means[c][f] /= nb->class_counts[c];
            }
        }
    }

    /* Hitung std per class per feature */
    for (int i = 0; i < n_samples; i++) {
        int c = y[i];
        for (int f = 0; f < n_features; f++) {
            double diff = X[i * n_features + f] - nb->means[c][f];
            nb->stds[c][f] += diff * diff;
        }
    }
    for (int c = 0; c < n_classes; c++) {
        for (int f = 0; f < n_features; f++) {
            if (nb->class_counts[c] > 1) {
                nb->stds[c][f] = sqrt(nb->stds[c][f] / nb->class_counts[c]);
            }
            /* Prevent division by zero */
            if (nb->stds[c][f] < 1e-6) nb->stds[c][f] = 1e-6;
        }
    }
}

int nb_predict(const NaiveBayes *nb, const double *x, double *log_probs) {
    int best_class = 0;
    double best_log_prob = -1e20;

    for (int c = 0; c < nb->n_classes; c++) {
        /* log P(class) */
        double log_prob = log(nb->class_prior[c]);

        /* + sum_f log P(x_f|class) -- Gaussian assumption */
        for (int f = 0; f < nb->n_features; f++) {
            double z = (x[f] - nb->means[c][f]) / nb->stds[c][f];
            log_prob += -0.5 * z * z - log(nb->stds[c][f]) - 0.5 * log(2.0 * M_PI);
        }

        if (log_probs) log_probs[c] = log_prob;

        if (log_prob > best_log_prob) {
            best_log_prob = log_prob;
            best_class = c;
        }
    }

    return best_class;
}

void demo_naive_bayes(void) {
    printf("╔════════════════════════════════════════════════════════════╗\n");
    printf("║  BAGIAN 3 dari 6: Naive Bayes Classifier                  ║\n");
    printf("╚════════════════════════════════════════════════════════════╝\n\n");

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 1: Generate synthetic dataset (Iris-like)
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("STEP 1 — Generate synthetic dataset (Iris-like):\n\n");

    srand(42);
    int n_samples = 60;
    int n_features = 2;
    int n_classes = 3;
    double X[120];  /* 60 * 2 */
    int y[60];

    /* Generate data per class */
    double class_means[][2] = {{5.0, 1.5}, {6.0, 4.0}, {6.5, 5.5}};
    double class_stds[][2]  = {{0.4, 0.3}, {0.5, 0.5}, {0.5, 0.4}};

    for (int c = 0; c < n_classes; c++) {
        for (int i = 0; i < 20; i++) {
            int idx = c * 20 + i;
            y[idx] = c;
            for (int f = 0; f < n_features; f++) {
                X[idx * n_features + f] = class_means[c][f] +
                                           class_stds[c][f] * randn();
            }
        }
    }

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 2: Train Naive Bayes
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("STEP 2 — Train Naive Bayes (fit mean & std per class):\n\n");

    NaiveBayes nb;
    nb_fit(&nb, X, y, n_samples, n_features, n_classes);

    const char *class_names[] = {"setosa", "versicolor", "virginica"};
    const char *feat_names[] = {"sepal_len", "petal_len"};

    printf("  Model parameters:\n");
    for (int c = 0; c < n_classes; c++) {
        printf("  %s (prior=%.2f): ", class_names[c], nb.class_prior[c]);
        for (int f = 0; f < n_features; f++) {
            printf("%s=N(%.2f, %.2f)  ", feat_names[f],
                   nb.means[c][f], nb.stds[c][f]);
        }
        printf("\n");
    }

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 3: Evaluate accuracy
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("\nSTEP 3 — Evaluate accuracy on training data:\n\n");

    int correct = 0;
    for (int i = 0; i < n_samples; i++) {
        int pred = nb_predict(&nb, &X[i * n_features], NULL);
        if (pred == y[i]) correct++;
    }
    printf("  Training accuracy: %.1f%% (%d/%d)\n\n",
           100.0 * correct / n_samples, correct, n_samples);

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 4: Test predictions
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("STEP 4 — Test predictions:\n\n");

    double test_cases[][2] = {{5.0, 1.5}, {6.0, 4.0}, {6.5, 5.5}, {5.5, 3.0}};
    int n_tests = 4;

    printf("  %-15s %-15s %-12s\n", "Input", "Predicted", "Probabilities");
    printf("  %-15s %-15s %-12s\n", "-----", "---------", "-------------");

    for (int t = 0; t < n_tests; t++) {
        double log_probs[3];
        int pred = nb_predict(&nb, test_cases[t], log_probs);

        /* Convert log-probs to probs via softmax for display */
        double max_lp = log_probs[0];
        for (int c = 1; c < 3; c++) {
            if (log_probs[c] > max_lp) max_lp = log_probs[c];
        }
        double sum_exp = 0;
        double probs[3];
        for (int c = 0; c < 3; c++) {
            probs[c] = exp(log_probs[c] - max_lp);
            sum_exp += probs[c];
        }
        for (int c = 0; c < 3; c++) probs[c] /= sum_exp;

        printf("  (%.1f, %.1f)     %-15s %.0f%% | %.0f%% | %.0f%%\n",
               test_cases[t][0], test_cases[t][1],
               class_names[pred],
               probs[0]*100, probs[1]*100, probs[2]*100);
    }

    printf("\n  💡 Naive Bayes strengths:\n");
    printf("     - Sangat cepat (training = hitung mean/std per class)\n");
    printf("     - Bekerja baik dengan data sedikit\n");
    printf("     - Baseline yang bagus untuk text classification\n");
    printf("     - Probabilistic output (bukan cuma label)\n\n");

    /* ═══════════════════════════════════════════════════════════════════════
     * 📌 SUMMARY BAGIAN 3
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("┌────────────────────────────────────────────────────────────┐\n");
    printf("│  📌 SUMMARY                                                │\n");
    printf("│  • Naive Bayes = Bayes theorem + independence assumption.  │\n");
    printf("│  • Training = hitung mean, std, dan prior per class.       │\n");
    printf("│  • Prediction = pilih class dengan posterior tertinggi.    │\n");
    printf("│  • Work in log-space untuk numerical stability.            │\n");
    printf("│  • Meski 'naive', sering bekerja surprisingly well.        │\n");
    printf("└────────────────────────────────────────────────────────────┘\n\n");

    /* ⚠️ COMMON PITFALLS */
    printf("⚠️  COMMON PITFALLS:\n");
    printf("   1. std = 0 → division by zero → add smoothing.\n");
    printf("   2. Ignore prior → bias ke class dengan lebih banyak data.\n");
    printf("   3. Lupa log-space → underflow saat multiply banyak prob.\n\n");

    /* ⏸️ CHECKPOINT */
    printf("⏸️  CHECKPOINT: Accuracy harus > 90%%.\n\n");
}

/* =========================================================================
 * [Bagian 4 dari 6] INDEPENDENCE & MUTUAL INFORMATION
 * =========================================================================
 * Memahami independence dan conditional independence penting karena:
 *   - Menentukan arsitektur model (fitur mana independent?)
 *   - Menentukan apakah Naive Bayes valid
 *   - Graphical models (Bayesian Networks)
 *
 * 🔄 MUTUAL INFORMATION:
 *   I(X;Y) = Σ P(x,y) * log(P(x,y) / P(x)*P(y))
 *   I(X;Y) = 0 jika X dan Y independent.
 *   Semakin besar, semakin dependent.
 *
 *   Analogi: Mutual Information = "berapa banyak informasi X tentang Y".
 *   Kalau I(X;Y) tinggi, mengetahui X membantu menebak Y.
 */

/* Hitung mutual information */
double mutual_information(const double *joint, const double *marginal_x,
                          const double *marginal_y, int nx, int ny) {
    double mi = 0.0;
    for (int i = 0; i < nx; i++) {
        for (int j = 0; j < ny; j++) {
            double pxy = joint[i * ny + j];
            double px = marginal_x[i];
            double py = marginal_y[j];
            if (pxy > 1e-12 && px > 1e-12 && py > 1e-12) {
                mi += pxy * log(pxy / (px * py));
            }
        }
    }
    return mi;
}

void demo_independence(void) {
    printf("╔════════════════════════════════════════════════════════════╗\n");
    printf("║  BAGIAN 4: Independence & Mutual Information             ║\n");
    printf("╚════════════════════════════════════════════════════════════╝\n\n");

    /* ═══════════════════════════════════════════════════════════════════════
     * Contoh 1: Independent features (dice roll)
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("Contoh 1: Dua dadu (independent)\n\n");

    double joint_indep[4] = {0.25, 0.25, 0.25, 0.25};
    double marginal[2] = {0.5, 0.5};
    double mi_indep = mutual_information(joint_indep, marginal, marginal, 2, 2);
    printf("  Joint:  [0.25, 0.25, 0.25, 0.25]\n");
    printf("  I(X;Y) = %.6f (= 0 → independent)\n\n", mi_indep);

    /* ═══════════════════════════════════════════════════════════════════════
     * Contoh 2: Dependent features
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("Contoh 2: Height & weight (dependent)\n\n");

    double joint_dep[4] = {0.40, 0.10, 0.10, 0.40};
    double mi_dep = mutual_information(joint_dep, marginal, marginal, 2, 2);
    printf("  Joint:  [0.40, 0.10, 0.10, 0.40]\n");
    printf("  I(X;Y) = %.6f (> 0 → dependent)\n\n", mi_dep);

    /* ═══════════════════════════════════════════════════════════════════════
     * Contoh 3: Perfectly dependent
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("Contoh 3: X = Y (perfectly dependent)\n\n");

    double joint_perf[4] = {0.50, 0.00, 0.00, 0.50};
    double mi_perf = mutual_information(joint_perf, marginal, marginal, 2, 2);
    printf("  Joint:  [0.50, 0.00, 0.00, 0.50]\n");
    printf("  I(X;Y) = %.6f (= H(X) = maximum)\n\n", mi_perf);

    /* ═══════════════════════════════════════════════════════════════════════
     * 📌 SUMMARY BAGIAN 4
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("┌────────────────────────────────────────────────────────────┐\n");
    printf("│  📌 SUMMARY                                                │\n");
    printf("│  • MI = 0 → independent.                                   │\n");
    printf("│  • MI tinggi → redundant features.                         │\n");
    printf("│  • MI tinggi feature-target → feature informatif.          │\n");
    printf("│  • Feature selection: rank features by MI dengan target.   │\n");
    printf("└────────────────────────────────────────────────────────────┘\n\n");

    /* ⚠️ COMMON PITFALLS */
    printf("⚠️  COMMON PITFALLS:\n");
    printf("   1. Confuse correlation dengan MI — MI lebih general.\n");
    printf("   2. MI tinggi antar features → multicollinearity.\n\n");

    /* ⏸️ CHECKPOINT */
    printf("⏸️  CHECKPOINT: MI_indep = 0, MI_dep > 0, MI_perf = max.\n\n");
}

/* =========================================================================
 * [Bagian 5 dari 6] SAMPLING & MONTE CARLO
 * =========================================================================
 * Banyak masalah ML yang integral-nya tidak bisa dihitung secara analitik.
 * Solusi: SAMPLING (Monte Carlo methods).
 *
 * 🎯 DI ML:
 *   - Dropout = Monte Carlo approximation
 *   - Bayesian Neural Network = sampling dari weight posterior
 *   - MCMC = sampling dari distribusi yang complex
 *   - Importance sampling = estimasi expected value
 *
 *   Analogi: Kamu ingin tahu rata-rata tinggi orang Indonesia.
 *   Cara analitik: mustahil (tidak ada data semua orang).
 *   Cara Monte Carlo: ukur sampel random → rata-rata sample ≈ rata-rata populasi.
 */

/* Estimasi Pi menggunakan Monte Carlo */
double monte_carlo_pi(int n_samples) {
    int inside = 0;
    for (int i = 0; i < n_samples; i++) {
        double x = (double)rand() / RAND_MAX;
        double y = (double)rand() / RAND_MAX;
        if (x * x + y * y <= 1.0) inside++;
    }
    return 4.0 * inside / n_samples;
}

/* Estimasi integral menggunakan Monte Carlo */
double monte_carlo_integrate(double (*f)(double), double a, double b, int n) {
    double sum = 0.0;
    for (int i = 0; i < n; i++) {
        double x = a + (b - a) * ((double)rand() / RAND_MAX);
        sum += f(x);
    }
    return (b - a) * sum / n;
}

/* Expected value: E[f(X)] dimana X ~ P(X) */
double monte_carlo_expected_value(double (*f)(double),
                                   double (*sample)(void), int n) {
    double sum = 0.0;
    for (int i = 0; i < n; i++) {
        double x = sample();
        sum += f(x);
    }
    return sum / n;
}

static double standard_normal_sample(void) {
    return randn();
}

static double f_square(double x) { return x * x; }
static double f_abs(double x) { return fabs(x); }
static double gaussian_integral(double x) {
    return exp(-x * x / 2.0) / sqrt(2.0 * M_PI);
}

void demo_monte_carlo(void) {
    printf("╔════════════════════════════════════════════════════════════╗\n");
    printf("║  BAGIAN 5: Sampling & Monte Carlo                         ║\n");
    printf("╚════════════════════════════════════════════════════════════╝\n\n");

    srand(42);

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 1: Estimasi Pi
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("STEP 1 — Estimasi Pi dengan Monte Carlo:\n\n");

    int sample_sizes[] = {100, 1000, 10000, 100000, 1000000};
    printf("  %-10s %-12s %-12s\n", "N", "Pi_est", "Error");
    printf("  %-10s %-12s %-12s\n", "-", "------", "-----");
    for (int s = 0; s < 5; s++) {
        double pi_est = monte_carlo_pi(sample_sizes[s]);
        printf("  %-10d %-12.6f %-12.6f\n",
               sample_sizes[s], pi_est, fabs(pi_est - M_PI));
    }

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 2: Monte Carlo Integration
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("\nSTEP 2 — Monte Carlo Integration:\n\n");

    printf("  Integral of N(0,1) from -3 to 3 (exact ≈ 0.9973):\n");
    printf("  %-10s %-12s\n", "N", "Result");
    printf("  %-10s %-12s\n", "-", "------");
    for (int s = 0; s < 5; s++) {
        double result = monte_carlo_integrate(gaussian_integral, -3.0, 3.0,
                                               sample_sizes[s]);
        printf("  %-10d %-12.6f\n", sample_sizes[s], result);
    }

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 3: Expected values dari N(0,1)
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("\nSTEP 3 — Expected Values E[f(X)], X ~ N(0,1):\n\n");

    int n_mc = 100000;
    double e_x2 = monte_carlo_expected_value(f_square, standard_normal_sample, n_mc);
    double e_abs = monte_carlo_expected_value(f_abs, standard_normal_sample, n_mc);

    printf("  E[X²]  = %.4f (exact = 1.0000, = variance)\n", e_x2);
    printf("  E[|X|]  = %.4f (exact = %.4f = sqrt(2/pi))\n",
           e_abs, sqrt(2.0 / M_PI));

    printf("\n  💡 Monte Carlo di ML:\n");
    printf("     - Dropout: sample random subset neurons → MC expectation\n");
    printf("     - Batch training: random batch = MC estimate of full gradient\n");
    printf("     - Data augmentation: sample transformations dari input\n");
    printf("     - More samples = less variance, but more compute\n\n");

    /* ═══════════════════════════════════════════════════════════════════════
     * 📌 SUMMARY BAGIAN 5
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("┌────────────────────────────────────────────────────────────┐\n");
    printf("│  📌 SUMMARY                                                │\n");
    printf("│  • Monte Carlo = estimasi dengan random sampling.          │\n");
    printf("│  • Error berkurang dengan 1/√N (butuh 4x samples untuk    │\n");
    printf("│    2x lebih akurat).                                       │\n");
    printf("│  • Di ML: dropout, batch training, data augmentation.      │\n");
    printf("└────────────────────────────────────────────────────────────┘\n\n");

    /* ⚠️ COMMON PITFALLS */
    printf("⚠️  COMMON PITFALLS:\n");
    printf("   1. Sample terlalu sedikit → variance tinggi.\n");
    printf("   2. Pseudo-random generator buruk → bias.\n");
    printf("   3. Lupa seed → hasil tidak reproducible.\n\n");

    /* ⏸️ CHECKPOINT */
    printf("⏸️  CHECKPOINT: Pi_est harus mendekati %.6f saat N besar.\n\n", M_PI);
}

/* =========================================================================
 * [Bagian 6 dari 6] MLE = LOSS FUNCTIONS YANG KAMU KENAL
 * =========================================================================
 * MLE = cara paling standar untuk fit model ke data.
 *
 * 🔄 RUMUS:
 *   w* = argmax_w P(data | w)
 *      = argmax_w Σ_i log P(x_i | w)    (log-likelihood)
 *      = argmin_w -Σ_i log P(x_i | w)   (negative log-likelihood = LOSS!)
 *
 * 💡 KONEKSI KE LOSS FUNCTION:
 *   MSE loss     = Gaussian MLE (regression)
 *   Cross-entropy = Bernoulli/Categorical MLE (classification)
 *   MSE + L2 reg  = Gaussian MLE + Gaussian MAP
 *
 *   Analogi: Loss function = "seberapa malu model kamu" terhadap data.
 *   MLE = minimize embarrassment.
 */

void demo_mle_connections(void) {
    printf("╔════════════════════════════════════════════════════════════╗\n");
    printf("║  BAGIAN 6: MLE = Loss Functions yang Kamu Kenal          ║\n");
    printf("╚════════════════════════════════════════════════════════════╝\n\n");

    int n = 10;
    double x[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    double y[] = {2.1, 4.3, 5.8, 8.2, 9.9, 12.1, 14.3, 15.9, 18.2, 20.1};

    /* ═══════════════════════════════════════════════════════════════════════
     * Koneksi 1: MSE = Gaussian MLE
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("STEP 1 — MSE Loss = Gaussian MLE:\n\n");

    printf("  Asumsi: y = wx + b + noise, noise ~ N(0, sigma²)\n");
    printf("  Maka: P(y|x,w,b) = N(y; wx+b, sigma²)\n\n");
    printf("  log P(data|w,b) = sum_i [-0.5*(y_i - wx_i - b)²/sigma² + const]\n");
    printf("  Maximize ini = minimize sum_i (y_i - wx_i - b)² = MSE!\n\n");

    /* Cari w,b via gradient descent (MLE) */
    double w = 0.0, b = 0.0, lr = 0.001;
    for (int iter = 0; iter < 1000; iter++) {
        double dw = 0, db = 0;
        for (int i = 0; i < n; i++) {
            double error = w * x[i] + b - y[i];
            dw += 2.0 * error * x[i] / n;
            db += 2.0 * error / n;
        }
        w -= lr * dw;
        b -= lr * db;
    }

    /* Estimate sigma via residuals */
    double sigma_sq = 0;
    for (int i = 0; i < n; i++) {
        double residual = y[i] - (w * x[i] + b);
        sigma_sq += residual * residual;
    }
    sigma_sq /= n;

    printf("  MLE result: y = %.4f*x + %.4f,  sigma=%.4f\n", w, b, sqrt(sigma_sq));
    printf("  Dengan sigma, kamu bisa hitung P(y_new|x_new):\n");
    double x_new = 11.0;
    double pred = w * x_new + b;
    printf("  x=%.0f: pred=%.2f, 95%% CI=[%.2f, %.2f]\n\n",
           x_new, pred, pred - 1.96 * sqrt(sigma_sq),
           pred + 1.96 * sqrt(sigma_sq));

    /* ═══════════════════════════════════════════════════════════════════════
     * Koneksi 2: Cross-entropy = Bernoulli MLE
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("STEP 2 — Cross-entropy Loss = Bernoulli MLE:\n\n");

    printf("  Asumsi: y ~ Bernoulli(p), dimana p = sigmoid(wx+b)\n");
    printf("  P(y=1|x) = sigmoid(wx+b) = p\n");
    printf("  P(y=0|x) = 1 - p\n\n");
    printf("  log P(y|x) = y*log(p) + (1-y)*log(1-p)\n");
    printf("  Maximize ini = minimize [-y*log(p) - (1-y)*log(1-p)]\n");
    printf("               = minimize BINARY CROSS-ENTROPY!\n\n");

    /* ═══════════════════════════════════════════════════════════════════════
     * 📌 SUMMARY BAGIAN 6
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("┌────────────────────────────────────────────────────────────┐\n");
    printf("│  📌 SUMMARY                                                │\n");
    printf("│  • MSE          = Gaussian MLE (regression).               │\n");
    printf("│  • Binary CE    = Bernoulli MLE (binary classification).   │\n");
    printf("│  • Categorical CE = Categorical MLE (multi-class).         │\n");
    printf("│  • MSE + L2 reg = Gaussian MLE + Gaussian MAP.             │\n");
    printf("│  • Loss function = negative log-likelihood.                │\n");
    printf("└────────────────────────────────────────────────────────────┘\n\n");

    /* ⚠️ COMMON PITFALLS */
    printf("⚠️  COMMON PITFALLS:\n");
    printf("   1. Salah pilih likelihood → model mismatch.\n");
    printf("   2. Ignore uncertainty → hanya predict point estimate.\n\n");

    /* ⏸️ CHECKPOINT */
    printf("⏸️  CHECKPOINT: w harus mendekati 2.0, b mendekati 0.0.\n\n");
}

/* =========================================================================
 * MAIN
 * =========================================================================
 */

int main(void) {
    printf("╔════════════════════════════════════════════════════════════╗\n");
    printf("║                                                            ║\n");
    printf("║     FASE 3 — MODUL 3: Teori Probabilitas untuk ML         ║\n");
    printf("║                                                            ║\n");
    printf("╚════════════════════════════════════════════════════════════╝\n\n");

    demo_probability_basics();
    demo_mle_map();
    demo_naive_bayes();
    demo_independence();
    demo_monte_carlo();
    demo_mle_connections();

    printf("╔════════════════════════════════════════════════════════════╗\n");
    printf("║  🎉 MODUL 3 SELESAI                                        ║\n");
    printf("╠════════════════════════════════════════════════════════════╣\n");
    printf("║  Next: 04_optimization_theory.c                            ║\n");
    printf("╚════════════════════════════════════════════════════════════╝\n");

    return 0;
}

/*
 * =============================================================================
 * 📝 EXERCISE
 * =============================================================================
 *
 * ⭐ Exercise 1 — HARD:
 *     Implement Bayesian Linear Regression:
 *     Bukan cuma satu prediksi, tapi distribusi prediksi.
 *     P(y*|x*, X, y) = N(y*; mu*, sigma*^2)
 *     Plot confidence interval yang menyempit saat data bertambah.
 *
 *     💡 HINT:
 *       - Prior: P(w) = N(0, alpha*I).
 *       - Posterior: P(w|X,y) = N(mu_n, Sigma_n).
 *       - mu_n = Sigma_n * (X^T y / sigma^2).
 *       - Sigma_n = (X^T X / sigma^2 + alpha*I)^(-1).
 *       - Predictive variance = sigma^2 + x*^T Sigma_n x*.
 *
 * ⭐⭐ Exercise 2 — MEDIUM:
 *     Implement Naive Bayes untuk text classification (spam filter):
 *       - Tokenize text menjadi kata-kata
 *       - Hitung P(kata|spam) dan P(kata|ham) (Multinomial NB)
 *       - Tambahkan Laplace smoothing untuk kata yang belum pernah dilihat
 *
 *     💡 HINT:
 *       - Count vectorizer: hitung frekuensi setiap kata.
 *       - P(kata|class) = (count(kata, class) + 1) / (total_kata_class + V).
 *       - V = ukuran vocabulary.
 *       - Laplace smoothing = tambah 1 ke semua count.
 *
 * ⭐⭐⭐ Exercise 3 — HARD:
 *     Implement Rejection Sampling:
 *       - Generate samples dari distribusi target yang sulit
 *       - Gunakan proposal distribution yang mudah di-sample
 *       - Sample dari Beta(2,5) menggunakan uniform proposal
 *
 *     💡 HINT:
 *       - Proposal q(x) harus menutupi target p(x): M * q(x) >= p(x).
 *       - Sample x dari q, sample u dari Uniform(0, 1).
 *       - Accept kalau u < p(x) / (M * q(x)).
 *       - Efficiency = 1/M.
 *
 * ⭐⭐⭐ Exercise 4 — EXPERT:
 *     Implement Metropolis-Hastings MCMC:
 *       - Sample dari distribusi multimodal (mixture of Gaussians)
 *       - Track acceptance rate
 *       - Tune proposal distribution width
 *       Ini fondasi untuk Bayesian deep learning.
 *
 *     💡 HINT:
 *       - Proposal: q(x'|x) = N(x; x', sigma²).
 *       - Accept probability: min(1, p(x')*q(x|x') / (p(x)*q(x'|x))).
 *       - Symmetric proposal: q(x|x') = q(x'|x) → accept = min(1, p(x')/p(x)).
 *
 * =============================================================================
 * 🏆 CHALLENGE (EXPERT):
 *     Implement Gaussian Process Regression dari nol:
 *       - Kernel function (RBF/squared exponential)
 *       - Prior: P(f) = N(0, K)
 *       - Posterior: P(f*|X, y, x*)
 *       - Bisa berikan prediction + uncertainty bands
 *       Ini "ML paling Bayesian" yang bisa kamu implement.
 *
 *     💡 HINT:
 *       - K(x, x') = sigma_f² * exp(-||x - x'||² / (2 * l²)).
 *       - l = lengthscale, sigma_f = signal variance.
 *       - Posterior mean: k*^T (K + sigma_n² I)^(-1) y.
 *       - Posterior variance: k(x*,x*) - k*^T (K + sigma_n² I)^(-1) k*.
 * =============================================================================
 */
