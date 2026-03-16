/*
 * =============================================================================
 * FASE 3 — MODUL 5: INFORMATION THEORY UNTUK ML
 * =============================================================================
 *
 * Information theory (Shannon, 1948) = bahasa matematis untuk uncertainty.
 * Ternyata ini FONDASI dari banyak konsep ML:
 *
 * - Entropy -> Mengukur unpredictability dari distribusi
 *   -> Decision tree splitting criterion
 *   -> Maximum entropy models
 *
 * - Cross-entropy -> Loss function untuk classification
 *   -> Mengukur seberapa baik model P menangkap distribusi Q
 *
 * - KL Divergence -> Mengukur perbedaan antara dua distribusi
 *   -> VAE loss (ELBO)
 *   -> Policy gradient (PPO clipping)
 *   -> Knowledge distillation
 *
 * - Mutual Information -> Mengukur dependensi antar variabel
 *   -> Feature selection
 *   -> Representation learning (InfoNCE, contrastive learning)
 *
 * Analogi Teknik Elektro:
 * - Entropy = bandwidth minimum untuk transmisi tanpa loss
 * - Cross-entropy = bits yang dibutuhkan jika coding scheme salah
 * - KL divergence = overhead bits karena pakai distribusi yang salah
 * - Channel capacity = max mutual information (Shannon theorem)
 *
 * COMPILE:
 * gcc -Wall -Wextra -std=c11 -O2 -o inftheory 05_information_theory.c -lm
 *
 * =============================================================================
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* =========================================================================
 * BAGIAN 1: Entropy — Mengukur Uncertainty
 * =========================================================================
 *
 * Shannon Entropy:
 *   H(X) = -sum_i P(x_i) * log2(P(x_i))
 *
 * Interpretasi:
 * - Rata-rata jumlah bits yang dibutuhkan untuk encode outcome dari X
 * - Semakin tinggi entropy = semakin unpredictable = semakin banyak info
 *
 * H = 0     -> deterministic (pasti tahu hasilnya)
 * H = log(n) -> maximum uncertainty (uniform distribution)
 *
 * Contoh:
 * - Koin fair: H = -0.5*log(0.5) - 0.5*log(0.5) = 1 bit
 * - Koin biased (99% head): H ≈ 0.08 bits (hampir pasti, low entropy)
 * - Dadu fair: H = log2(6) ≈ 2.58 bits
 */

/* Hitung entropy (base 2, dalam bits) */
double entropy_bits(const double *probs, int n) {
    double h = 0.0;
    for (int i = 0; i < n; i++) {
        if (probs[i] > 1e-15) {
            h -= probs[i] * log2(probs[i]);
        }
    }
    return h;
}

/* Hitung entropy (base e, dalam nats) - ini yang dipakai di ML */
double entropy_nats(const double *probs, int n) {
    double h = 0.0;
    for (int i = 0; i < n; i++) {
        if (probs[i] > 1e-15) {
            h -= probs[i] * log(probs[i]);
        }
    }
    return h;
}

void demo_entropy(void) {
    printf("=== BAGIAN 1: Entropy ===\n\n");

    /* Fair coin */
    double coin_fair[] = {0.5, 0.5};
    printf("Fair coin {0.50, 0.50}:  H = %.4f bits\n", entropy_bits(coin_fair, 2));

    /* Biased coins */
    double biases[] = {0.01, 0.1, 0.2, 0.3, 0.4, 0.5};
    printf("\nBiased coin entropy:\n");
    for (int i = 0; i < 6; i++) {
        double p = biases[i];
        double coin[] = {p, 1 - p};
        double h = entropy_bits(coin, 2);

        printf("  P(H)=%4.2f: H=%.4f bits  ", p, h);
        int bar = (int)(h * 40);
        for (int b = 0; b < bar; b++) printf("#");
        printf("\n");
    }

    /* Fair die */
    double die_fair[] = {1.0/6, 1.0/6, 1.0/6, 1.0/6, 1.0/6, 1.0/6};
    printf("\nFair die (6 sides):    H = %.4f bits (max = log2(6) = %.4f)\n",
           entropy_bits(die_fair, 6), log2(6));

    /* Loaded die */
    double die_loaded[] = {0.4, 0.2, 0.15, 0.1, 0.1, 0.05};
    printf("Loaded die:            H = %.4f bits (less uncertain)\n",
           entropy_bits(die_loaded, 6));

    /* Deterministic */
    double deterministic[] = {1.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    printf("Deterministic:         H = %.4f bits (no uncertainty)\n\n",
           entropy_bits(deterministic, 6));

    /* Koneksi ke Decision Tree */
    printf("--- Entropy di Decision Tree ---\n");
    printf("Dataset: 5 cat, 5 dog (50/50)\n");
    double before_split[] = {0.5, 0.5};
    printf("  Before split: H = %.4f bits (maximum uncertainty)\n",
           entropy_bits(before_split, 2));

    printf("\nSplit by 'has_fur':\n");
    double left_node[] = {0.9, 0.1};   /* 'yes': 9 cat, 1 dog */
    double right_node[] = {0.1, 0.9};  /* 'no':  1 cat, 9 dog */
    printf("  Left  (has_fur=yes): H = %.4f bits (mostly cat)\n",
           entropy_bits(left_node, 2));
    printf("  Right (has_fur=no):  H = %.4f bits (mostly dog)\n",
           entropy_bits(right_node, 2));

    /* Information gain */
    double h_before = entropy_bits(before_split, 2);
    double h_after = 0.5 * entropy_bits(left_node, 2) +
                     0.5 * entropy_bits(right_node, 2);
    double info_gain = h_before - h_after;
    printf("\n  Information Gain = %.4f - %.4f = %.4f bits\n",
           h_before, h_after, info_gain);
    printf("  Split yang baik = information gain TINGGI\n\n");
}

/* =========================================================================
 * BAGIAN 2: Cross-Entropy — Loss Function Favorit ML
 * =========================================================================
 *
 * Cross-Entropy antara distribusi P (true) dan Q (predicted):
 *   H(P, Q) = -sum_i P(x_i) * log(Q(x_i))
 *
 * Interpretasi:
 * - Rata-rata bits jika kita encode distribusi P menggunakan code dari Q
 * - Kalau Q = P, cross-entropy = entropy (optimal)
 * - Kalau Q != P, cross-entropy > entropy (ada waste)
 *
 * Di ML:
 * - P = true distribution (label one-hot)
 * - Q = model prediction (softmax output)
 * - Minimize cross-entropy = membuat Q mendekati P
 *
 * H(P, Q) = H(P) + D_KL(P || Q)
 * Karena H(P) konstan, minimize H(P,Q) = minimize KL divergence!
 */

double cross_entropy_dist(const double *p, const double *q, int n) {
    double ce = 0.0;
    for (int i = 0; i < n; i++) {
        if (p[i] > 1e-15) {
            double q_clipped = q[i] > 1e-15 ? q[i] : 1e-15;
            ce -= p[i] * log(q_clipped);
        }
    }
    return ce;
}

void demo_cross_entropy(void) {
    printf("=== BAGIAN 2: Cross-Entropy ===\n\n");

    /* True distribution: one-hot [cat] */
    double true_dist[] = {1.0, 0.0, 0.0};
    /* Various model predictions */
    struct {
        const char *desc;
        double pred[3];
    } cases[] = {
        {"Perfect",     {1.00, 0.00, 0.00}},
        {"Confident",   {0.90, 0.05, 0.05}},
        {"Uncertain",   {0.50, 0.30, 0.20}},
        {"Wrong",       {0.10, 0.80, 0.10}},
        {"Very wrong",  {0.01, 0.98, 0.01}},
        {"Uniform",     {0.33, 0.34, 0.33}},
    };

    printf("True label: cat [1.0, 0.0, 0.0]\n\n");
    printf("%-15s  %-25s  %-10s  %-10s\n",
           "Prediction", "Probabilities", "CE Loss", "Quality");
    printf("%-15s  %-25s  %-10s  %-10s\n",
           "----------", "-------------", "-------", "-------");

    for (int i = 0; i < 6; i++) {
        double ce = cross_entropy_dist(true_dist, cases[i].pred, 3);
        char probs_str[50];
        snprintf(probs_str, sizeof(probs_str), "[%.2f, %.2f, %.2f]",
                cases[i].pred[0], cases[i].pred[1], cases[i].pred[2]);

        const char *quality;
        if (ce < 0.2) quality = "Excellent";
        else if (ce < 0.7) quality = "OK";
        else if (ce < 2.0) quality = "Poor";
        else quality = "Terrible";

        printf("%-15s  %-25s  %-10.4f  %-10s\n",
               cases[i].desc, probs_str, ce, quality);
    }

    printf("\nKey insight:\n");
    printf("  CE = -log(P(true class))  (untuk one-hot labels)\n");
    printf("  Confident & correct -> low loss\n");
    printf("  Confident & WRONG -> very high loss (punishes overconfidence)\n\n");

    /* Binary cross-entropy curve */
    printf("--- Binary Cross-Entropy curve ---\n");
    printf("True label = 1, Loss = -log(p)\n");
    for (int i = 1; i <= 10; i++) {
        double p = i * 0.1;
        double bce = -log(p);
        int bar = (int)(bce * 10);
        if (bar > 40) bar = 40;
        printf("  p=%.1f: loss=%5.2f  ", p, bce);
        for (int b = 0; b < bar; b++) printf("#");
        printf("\n");
    }
    printf("\n");
}

/* =========================================================================
 * BAGIAN 3: KL Divergence — Mengukur Perbedaan Distribusi
 * =========================================================================
 *
 * KL Divergence (Kullback-Leibler):
 *   D_KL(P || Q) = sum_i P(x_i) * log(P(x_i) / Q(x_i))
 *
 * Properti:
 * - D_KL >= 0 (Gibbs' inequality)
 * - D_KL = 0 iff P = Q
 * - NOT symmetric: D_KL(P||Q) != D_KL(Q||P)
 * - Bukan jarak yang sebenarnya (no triangle inequality)
 *
 * Di ML:
 * - VAE: ELBO = E[log P(x|z)] - D_KL(Q(z|x) || P(z))
 * - Knowledge distillation: D_KL(teacher || student)
 * - PPO (RL): KL penalty agar policy tidak berubah terlalu jauh
 * - Regularization: D_KL(posterior || prior) = complexity penalty
 */

double kl_divergence(const double *p, const double *q, int n) {
    double kl = 0.0;
    for (int i = 0; i < n; i++) {
        if (p[i] > 1e-15) {
            double q_clipped = q[i] > 1e-15 ? q[i] : 1e-15;
            kl += p[i] * log(p[i] / q_clipped);
        }
    }
    return kl;
}

/* Jensen-Shannon divergence: symmetric version of KL */
double js_divergence(const double *p, const double *q, int n) {
    double *m = (double *)malloc(n * sizeof(double));
    for (int i = 0; i < n; i++) m[i] = 0.5 * (p[i] + q[i]);
    double js = 0.5 * kl_divergence(p, m, n) + 0.5 * kl_divergence(q, m, n);
    free(m);
    return js;
}

void demo_kl_divergence(void) {
    printf("=== BAGIAN 3: KL Divergence ===\n\n");

    double p[] = {0.4, 0.3, 0.2, 0.1};  /* True distribution */

    struct {
        const char *name;
        double q[4];
    } cases[] = {
        {"Same as P",  {0.40, 0.30, 0.20, 0.10}},
        {"Similar",    {0.35, 0.30, 0.25, 0.10}},
        {"Different",  {0.25, 0.25, 0.25, 0.25}},
        {"Very diff",  {0.10, 0.10, 0.10, 0.70}},
        {"Opposite",   {0.10, 0.20, 0.30, 0.40}},
    };

    printf("P = [0.40, 0.30, 0.20, 0.10]\n\n");
    printf("%-12s %-25s  %-10s  %-10s  %-10s\n",
           "Q", "Distribution", "KL(P||Q)", "KL(Q||P)", "JS(P,Q)");
    printf("%-12s %-25s  %-10s  %-10s  %-10s\n",
           "---", "------------", "--------", "--------", "-------");

    for (int i = 0; i < 5; i++) {
        char dist_str[50];
        snprintf(dist_str, sizeof(dist_str), "[%.2f, %.2f, %.2f, %.2f]",
                cases[i].q[0], cases[i].q[1], cases[i].q[2], cases[i].q[3]);

        double kl_pq = kl_divergence(p, cases[i].q, 4);
        double kl_qp = kl_divergence(cases[i].q, p, 4);
        double js = js_divergence(p, cases[i].q, 4);

        printf("%-12s %-25s  %-10.4f  %-10.4f  %-10.4f\n",
               cases[i].name, dist_str, kl_pq, kl_qp, js);
    }

    printf("\nPerhatikan:\n");
    printf("  KL(P||Q) != KL(Q||P) -> KL is NOT symmetric!\n");
    printf("  JS divergence is symmetric (better distance metric)\n\n");

    printf("--- KL Divergence di ML ---\n\n");

    printf("1. VAE (Variational Autoencoder):\n");
    printf("   Loss = Reconstruction + KL(Q(z|x) || P(z))\n");
    printf("   P(z) = N(0,1), Q(z|x) = encoder output\n");
    printf("   KL term = 'regularizer' agar latent space teratur\n\n");

    /* Demo: KL antara dua Gaussian */
    printf("2. KL between two Gaussians (closed form):\n");
    printf("   KL(N(mu1,s1) || N(mu2,s2)) = log(s2/s1) + (s1^2+(mu1-mu2)^2)/(2*s2^2) - 0.5\n\n");

    double mu1 = 0, s1 = 1;   /* Q: encoder output */
    double mu2 = 0, s2 = 1;   /* P: standard normal prior */

    double kl_gauss = log(s2 / s1) +
                      (s1 * s1 + (mu1 - mu2) * (mu1 - mu2)) / (2 * s2 * s2) - 0.5;
    printf("   N(0,1) vs N(0,1): KL = %.4f (identical)\n", kl_gauss);

    mu1 = 1; s1 = 0.5;
    kl_gauss = log(s2 / s1) +
               (s1 * s1 + (mu1 - mu2) * (mu1 - mu2)) / (2 * s2 * s2) - 0.5;
    printf("   N(1,0.5) vs N(0,1): KL = %.4f\n", kl_gauss);

    mu1 = 3; s1 = 2;
    kl_gauss = log(s2 / s1) +
               (s1 * s1 + (mu1 - mu2) * (mu1 - mu2)) / (2 * s2 * s2) - 0.5;
    printf("   N(3,2) vs N(0,1): KL = %.4f\n\n", kl_gauss);
}

/* =========================================================================
 * BAGIAN 4: Mutual Information — Feature Selection
 * =========================================================================
 *
 * Mutual Information:
 *   I(X;Y) = H(X) + H(Y) - H(X,Y)
 *          = D_KL(P(X,Y) || P(X)*P(Y))
 *          = sum_{x,y} P(x,y) * log(P(x,y) / (P(x)*P(y)))
 *
 * Interpretasi:
 * - Seberapa banyak info tentang Y yang kamu dapatkan dari tahu X
 * - I(X;Y) = 0 -> X dan Y independent
 * - I(X;Y) = H(X) -> X completely determines Y
 *
 * Di ML: Feature selection - pilih feature dengan MI tertinggi terhadap target.
 * Ini lebih powerful dari correlation karena menangkap NON-LINEAR dependencies.
 */

/* Hitung MI dari contingency table (discretized features) */
double mutual_information_table(const int *table, int n_rows, int n_cols, int total) {
    double mi = 0.0;

    /* Marginals */
    double *row_sums = (double *)calloc(n_rows, sizeof(double));
    double *col_sums = (double *)calloc(n_cols, sizeof(double));

    for (int i = 0; i < n_rows; i++) {
        for (int j = 0; j < n_cols; j++) {
            row_sums[i] += table[i * n_cols + j];
            col_sums[j] += table[i * n_cols + j];
        }
    }

    for (int i = 0; i < n_rows; i++) {
        for (int j = 0; j < n_cols; j++) {
            double pxy = (double)table[i * n_cols + j] / total;
            double px = row_sums[i] / total;
            double py = col_sums[j] / total;

            if (pxy > 1e-15 && px > 1e-15 && py > 1e-15) {
                mi += pxy * log(pxy / (px * py));
            }
        }
    }

    free(row_sums);
    free(col_sums);
    return mi;
}

/* Discretize continuous feature into bins */
void discretize(const double *data, int *bins, int n, int n_bins) {
    double min = data[0], max = data[0];
    for (int i = 1; i < n; i++) {
        if (data[i] < min) min = data[i];
        if (data[i] > max) max = data[i];
    }
    double range = max - min;
    if (range < 1e-10) range = 1.0;

    for (int i = 0; i < n; i++) {
        bins[i] = (int)((data[i] - min) / range * (n_bins - 1));
        if (bins[i] >= n_bins) bins[i] = n_bins - 1;
        if (bins[i] < 0) bins[i] = 0;
    }
}

static double randn_local(void) {
    double u1 = (double)(rand() + 1) / (RAND_MAX + 1.0);
    double u2 = (double)rand() / RAND_MAX;
    return sqrt(-2.0 * log(u1)) * cos(2.0 * M_PI * u2);
}

void demo_mutual_information(void) {
    printf("=== BAGIAN 4: Mutual Information ===\n\n");

    srand(42);
    int n = 500;
    int n_bins = 10;

    /* Generate features with different relationships to target */
    double *target = (double *)malloc(n * sizeof(double));
    double *feat_linear = (double *)malloc(n * sizeof(double));     /* y = 2x + noise */
    double *feat_quadratic = (double *)malloc(n * sizeof(double));  /* y = x^2 + noise */
    double *feat_random = (double *)malloc(n * sizeof(double));     /* no relationship */
    double *feat_periodic = (double *)malloc(n * sizeof(double));   /* y = sin(x) + noise */

    for (int i = 0; i < n; i++) {
        double x = randn_local() * 2;
        target[i] = x;
        feat_linear[i] = 2.0 * x + randn_local() * 0.5;
        feat_quadratic[i] = x * x + randn_local() * 0.5;
        feat_random[i] = randn_local() * 3;
        feat_periodic[i] = sin(x * 2) + randn_local() * 0.3;
    }

    /* Discretize */
    int *bins_target = (int *)malloc(n * sizeof(int));
    int *bins_feat = (int *)malloc(n * sizeof(int));
    discretize(target, bins_target, n, n_bins);

    struct {
        const char *name;
        double *data;
        const char *relationship;
    } features[] = {
        {"linear (2x)",     feat_linear,    "strong linear"},
        {"quadratic (x^2)", feat_quadratic, "non-linear"},
        {"random (noise)",  feat_random,    "no relationship"},
        {"periodic (sin)",  feat_periodic,  "periodic"},
    };

    printf("MI between target and features (higher = more informative):\n\n");
    printf("%-20s  %-8s  %-20s  %-s\n", "Feature", "MI", "Relationship", "Bar");
    printf("%-20s  %-8s  %-20s  %-s\n", "-------", "--", "------------", "---");

    for (int f = 0; f < 4; f++) {
        discretize(features[f].data, bins_feat, n, n_bins);

        /* Build contingency table */
        int *table = (int *)calloc(n_bins * n_bins, sizeof(int));
        for (int i = 0; i < n; i++) {
            table[bins_target[i] * n_bins + bins_feat[i]]++;
        }

        double mi = mutual_information_table(table, n_bins, n_bins, n);
        free(table);

        int bar = (int)(mi * 40);
        if (bar > 40) bar = 40;

        printf("%-20s  %-8.4f  %-20s  ", features[f].name, mi, features[f].relationship);
        for (int b = 0; b < bar; b++) printf("#");
        printf("\n");
    }

    printf("\nKey insights:\n");
    printf("  MI menangkap baik linear maupun non-linear dependencies!\n");
    printf("  Correlation hanya menangkap linear. MI lebih general.\n");
    printf("  Gunakan MI untuk feature selection di dataset real.\n\n");

    printf("--- Normalized MI (NMI) untuk clustering evaluation ---\n");
    printf("NMI = 2 * I(Y;C) / (H(Y) + H(C))\n");
    printf("NMI in [0, 1]: 1 = perfect clustering, 0 = random\n");
    printf("Ini metrik standar untuk evaluasi clustering algorithms.\n\n");

    free(target); free(feat_linear); free(feat_quadratic);
    free(feat_random); free(feat_periodic);
    free(bins_target); free(bins_feat);
}

/* =========================================================================
 * BAGIAN 5: Tying It All Together — Connections Map
 * =========================================================================
 */

void demo_connections(void) {
    printf("=== BAGIAN 5: Information Theory Connections Map ===\n\n");

    printf("Hubungan antar konsep:\n\n");
    printf("  H(P,Q) = H(P) + D_KL(P||Q)\n");
    printf("  Cross-entropy = Entropy + KL Divergence\n");
    printf("  '\"Waste\" of cross-entropy = KL divergence'\n\n");

    printf("  I(X;Y) = H(X) + H(Y) - H(X,Y)\n");
    printf("         = H(X) - H(X|Y)\n");
    printf("         = D_KL(P(X,Y) || P(X)*P(Y))\n\n");

    printf("Map ke ML concepts:\n\n");
    printf("  ┌───────────────────────────────────────────────────────────────┐\n");
    printf("  │ Info Theory Concept  │  ML Application                       │\n");
    printf("  ├───────────────────────────────────────────────────────────────┤\n");
    printf("  │ Entropy H(P)         │  Decision tree split criterion        │\n");
    printf("  │                      │  Maximum entropy classifier           │\n");
    printf("  ├───────────────────────────────────────────────────────────────┤\n");
    printf("  │ Cross-entropy H(P,Q) │  Classification loss function         │\n");
    printf("  │                      │  = -sum(y_true * log(y_pred))         │\n");
    printf("  ├───────────────────────────────────────────────────────────────┤\n");
    printf("  │ KL Divergence        │  VAE regularizer (ELBO)               │\n");
    printf("  │                      │  Knowledge distillation               │\n");
    printf("  │                      │  PPO clipping (RL)                    │\n");
    printf("  │                      │  Domain adaptation                    │\n");
    printf("  ├───────────────────────────────────────────────────────────────┤\n");
    printf("  │ Mutual Information   │  Feature selection                    │\n");
    printf("  │                      │  InfoNCE / contrastive learning       │\n");
    printf("  │                      │  Clustering evaluation (NMI)          │\n");
    printf("  ├───────────────────────────────────────────────────────────────┤\n");
    printf("  │ Bits-back coding     │  Variational inference                │\n");
    printf("  │ MDL principle        │  Model selection / regularization     │\n");
    printf("  └───────────────────────────────────────────────────────────────┘\n\n");

    printf("Fun fact: Cross-entropy loss BUKAN just 'a loss function'.\n");
    printf("Minimize CE = minimize perbedaan distribusi model vs data.\n");
    printf("Ini secara fundamental adalah information-theoretic statement.\n\n");
}

/* =========================================================================
 * MAIN
 * =========================================================================
 */

int main(void) {
    printf("============================================================\n");
    printf("  FASE 3 - MODUL 5: Information Theory untuk ML\n");
    printf("============================================================\n\n");

    demo_entropy();
    demo_cross_entropy();
    demo_kl_divergence();
    demo_mutual_information();
    demo_connections();

    printf("============================================================\n");
    printf("  MODUL 5 SELESAI\n");
    printf("============================================================\n");
    printf("Next: ../04-ml-dari-nol/01_linear_regression.c\n");

    return 0;
}

/*
 * =============================================================================
 * EXERCISE
 * =============================================================================
 *
 * Exercise 1: Implement decision tree yang menggunakan Information Gain
 *             (entropy-based) bukan Gini impurity.
 *             Bandingkan hasil split keduanya pada dataset yang sama.
 *
 * Exercise 2: Implement feature selection menggunakan MI:
 *             - Load dataset (atau generate synthetic)
 *             - Hitung MI setiap feature dengan target
 *             - Rank features berdasarkan MI
 *             - Train model dengan top-K features vs semua features
 *             - Bandingkan akurasi.
 *
 * Exercise 3: Implement cross-entropy loss dengan label smoothing:
 *             Bukan [1, 0, 0] tapi [0.9, 0.05, 0.05]
 *             Ini teknik regularization yang populer.
 *             Keuntungan: prevent overconfidence dan improve generalization.
 *
 * Exercise 4: Implement KL divergence untuk dua Gaussian secara numerik
 *             (bukan closed form). Gunakan sampling:
 *             D_KL(P||Q) ≈ (1/N) * sum_i log(P(x_i)/Q(x_i)), x_i ~ P
 *             Bandingkan dengan closed-form formula.
 *
 * =============================================================================
 * CHALLENGE: Implement Variational Autoencoder (VAE) loss:
 *            Loss = Reconstruction_loss + beta * KL(Q(z|x) || P(z))
 *            - Reconstruction: MSE atau binary CE
 *            - KL: closed form untuk two Gaussians
 *            - Implement reparameterization trick: z = mu + sigma * epsilon
 *            - Train pada simple 2D data
 *            - Experiment dengan beta (beta-VAE): apa efeknya?
 * =============================================================================
 */
