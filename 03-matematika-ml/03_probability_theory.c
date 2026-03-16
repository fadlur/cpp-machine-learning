/*
 * =============================================================================
 * FASE 3 — MODUL 3: TEORI PROBABILITAS UNTUK ML
 * =============================================================================
 *
 * Probabilitas adalah PONDASI dari machine learning.
 * Semua model ML pada dasarnya sedang memodelkan distribusi probabilitas.
 *
 * - Linear Regression:    P(y|x, w) = N(y; wx+b, sigma^2)
 * - Logistic Regression:  P(y=1|x) = sigmoid(wx+b)
 * - Neural Network:       P(y|x) ditangkap oleh output layer
 * - Naive Bayes:          P(y|x) = P(x|y) * P(y) / P(x)
 * - GAN:                  Generate samples dari P(data)
 * - VAE:                  Belajar distribusi latent P(z|x)
 *
 * Analogi Teknik Elektro:
 * - Noise analysis = distribusi probabilitas
 * - Signal detection = hypothesis testing
 * - Kalman filter = Bayesian estimation
 * - BER (Bit Error Rate) = conditional probability
 *
 * COMPILE:
 * gcc -Wall -Wextra -std=c11 -O2 -o probability 03_probability_theory.c -lm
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
 * BAGIAN 1: Aturan Dasar Probabilitas - Review & Intuisi
 * =========================================================================
 *
 * P(A)         = probability event A terjadi     [0, 1]
 * P(A, B)      = joint probability A DAN B       (intersection)
 * P(A|B)       = conditional probability A GIVEN B
 * P(A union B) = P(A) + P(B) - P(A,B)
 *
 * Dua aturan yang HARUS hafal di luar kepala:
 *
 * Product Rule:  P(A, B) = P(A|B) * P(B) = P(B|A) * P(A)
 * Sum Rule:      P(A) = sum_B P(A, B) = sum_B P(A|B) * P(B)  (marginalization)
 *
 * Dari product rule langsung keluar BAYES THEOREM:
 *   P(A|B) = P(B|A) * P(A) / P(B)
 */

void demo_probability_basics(void) {
    printf("=== BAGIAN 1: Aturan Dasar Probabilitas ===\n\n");

    /*
     * Contoh konkret: Medical diagnosis
     *
     * Penyakit langka: P(disease) = 0.001 (1 dari 1000 orang)
     * Test sensitivity: P(positive|disease) = 0.99  (true positive rate)
     * Test specificity: P(negative|healthy) = 0.95  (true negative rate)
     *
     * Pertanyaan: Kalau test positif, berapa probabilitas benar sakit?
     * Ini = P(disease|positive)
     *
     * Kebanyakan orang tebak ~95%. Jawaban sebenarnya JAUH lebih rendah!
     */

    double p_disease = 0.001;
    double p_healthy = 1.0 - p_disease;
    double p_pos_given_disease = 0.99;   /* sensitivity */
    double p_neg_given_healthy = 0.95;   /* specificity */
    double p_pos_given_healthy = 1.0 - p_neg_given_healthy;  /* false positive */

    /* Bayes theorem:
     * P(disease|pos) = P(pos|disease) * P(disease) / P(pos)
     *
     * P(pos) = P(pos|disease)*P(disease) + P(pos|healthy)*P(healthy)
     *        = marginalization over hidden variable
     */

    double p_pos = p_pos_given_disease * p_disease +
                   p_pos_given_healthy * p_healthy;

    double p_disease_given_pos = p_pos_given_disease * p_disease / p_pos;

    printf("Medical Diagnosis (Bayes Theorem in action):\n");
    printf("  P(disease)              = %.4f  (prior)\n", p_disease);
    printf("  P(positive|disease)     = %.4f  (sensitivity)\n", p_pos_given_disease);
    printf("  P(negative|healthy)     = %.4f  (specificity)\n", p_neg_given_healthy);
    printf("  P(positive|healthy)     = %.4f  (false positive rate)\n", p_pos_given_healthy);
    printf("  P(positive)             = %.4f  (total positive rate)\n", p_pos);
    printf("\n");
    printf("  P(disease|positive)     = %.4f  (= %.1f%%)\n",
           p_disease_given_pos, p_disease_given_pos * 100);
    printf("\n");
    printf("  Hanya ~%.0f%% orang yang test positif benar-benar sakit!\n",
           p_disease_given_pos * 100);
    printf("  Ini karena penyakit langka -> banyak false positive.\n");
    printf("\n");
    printf("  Lesson: PRIOR MATTERS. Di ML, prior = asumsi awal tentang model.\n");
    printf("  Ini kenapa Bayesian thinking penting.\n\n");

    /* Breakdown kenapa */
    printf("  Breakdown (per 100,000 orang):\n");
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
}

/* =========================================================================
 * BAGIAN 2: Bayes Theorem sebagai Framework ML
 * =========================================================================
 *
 * BAYES THEOREM (versi ML):
 *
 *   P(model|data) = P(data|model) * P(model) / P(data)
 *   posterior     = likelihood    * prior     / evidence
 *
 * - Posterior:   apa yang kita percaya setelah lihat data
 * - Likelihood:  seberapa cocok data dengan model
 * - Prior:       apa yang kita percaya sebelum lihat data
 * - Evidence:    normalizing constant (sering di-abaikan)
 *
 * Dalam ML terminology:
 *   P(w|X,y) proportional_to  P(y|X,w) * P(w)
 *   posterior                  likelihood  prior
 *
 * MAP estimation: w* = argmax P(w|X,y) = argmax [log P(y|X,w) + log P(w)]
 * MLE estimation: w* = argmax P(y|X,w)  (ignore prior, assume uniform)
 *
 * Fun fact: L2 regularization = Gaussian prior pada weights!
 *           L1 regularization = Laplace prior pada weights!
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
    printf("=== BAGIAN 2: MLE vs MAP Estimation ===\n\n");

    /*
     * Problem: Estimasi mean dari data, tapi data sedikit.
     * Data berasal dari N(5.0, 1.0), tapi kita hanya punya 3 sampel.
     *
     * MLE: pilih mean yang maximize likelihood (cuma lihat data)
     * MAP: pilih mean yang maximize posterior (data + prior belief)
     */

    srand(42);
    double true_mean = 5.0;
    double true_std = 1.0;

    /* Generate hanya 3 data points */
    int n_data = 3;
    double data[3];
    for (int i = 0; i < n_data; i++) {
        data[i] = true_mean + true_std * randn();
    }

    printf("True mean: %.2f, True std: %.2f\n", true_mean, true_std);
    printf("Data (%d samples): [", n_data);
    for (int i = 0; i < n_data; i++) {
        printf("%.2f%s", data[i], i < n_data - 1 ? ", " : "");
    }
    printf("]\n\n");

    /* === MLE: argmax P(data|mean) === */
    /* Untuk Gaussian, MLE of mean = sample mean */
    double mle_mean = 0.0;
    for (int i = 0; i < n_data; i++) mle_mean += data[i];
    mle_mean /= n_data;

    printf("--- MLE (Maximum Likelihood Estimation) ---\n");
    printf("MLE mean = sample mean = %.4f\n", mle_mean);
    printf("Dengan data sedikit, MLE bisa jauh dari truth.\n\n");

    /* === MAP: argmax P(data|mean) * P(mean) === */
    /* Prior: kita percaya mean dekat 4.0 (dari domain knowledge)
     * P(mean) = N(mean; prior_mean=4.0, prior_std=2.0)
     *
     * MAP solution (conjugate prior for Gaussian):
     * posterior_mean = (prior_precision * prior_mean + n * data_precision * sample_mean)
     *                / (prior_precision + n * data_precision)
     * where precision = 1/variance
     */
    double prior_mean = 4.0;
    double prior_std = 2.0;
    double prior_precision = 1.0 / (prior_std * prior_std);
    double data_precision = 1.0 / (true_std * true_std);

    double map_mean = (prior_precision * prior_mean +
                       n_data * data_precision * mle_mean) /
                      (prior_precision + n_data * data_precision);

    printf("--- MAP (Maximum A Posteriori) ---\n");
    printf("Prior: N(mean; %.1f, %.1f)  (belief: mean sekitar %.1f)\n",
           prior_mean, prior_std, prior_mean);
    printf("MAP mean = %.4f\n", map_mean);
    printf("MAP = compromise antara prior (%.1f) dan data (%.4f).\n\n",
           prior_mean, mle_mean);

    /* === Grid search untuk visualisasi === */
    printf("--- Log-posterior landscape ---\n");
    printf("%-8s %-12s %-12s %-12s %-12s\n",
           "mean", "log_lik", "log_prior", "log_post", "");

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

        printf("%-8.1f %-12.2f %-12.2f %-12.2f ", m, log_lik, log_prior, log_post);
        for (int b = 0; b < bar_len; b++) printf("#");
        printf("\n");

        if (log_post > best_post) {
            best_post = log_post;
            best_mean = m;
        }
    }

    printf("\nGrid search MAP mean = %.1f (analytical = %.4f)\n", best_mean, map_mean);
    printf("\nKey insight:\n");
    printf("  MLE = hanya maximize likelihood (bisa overfit dengan data sedikit)\n");
    printf("  MAP = likelihood + prior (regularization!)\n");
    printf("  Regularization di ML = memasukkan prior knowledge.\n");
    printf("  L2 reg = Gaussian prior: 'weights harus kecil'\n");
    printf("  L1 reg = Laplace prior: 'banyak weights harus 0' (sparsity)\n\n");
}

/* =========================================================================
 * BAGIAN 3: Naive Bayes Classifier
 * =========================================================================
 * Contoh langsung dari Bayes theorem untuk classification.
 *
 * P(class|features) = P(features|class) * P(class) / P(features)
 *
 * "Naive" assumption: features independent given class.
 * P(x1,x2,...,xn|class) = P(x1|class) * P(x2|class) * ... * P(xn|class)
 *
 * Meskipun asumsi ini hampir tidak pernah benar,
 * Naive Bayes bekerja surprisingly well dalam praktek
 * (terutama untuk text classification/spam filtering).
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
    printf("=== BAGIAN 3: Naive Bayes Classifier ===\n\n");

    /*
     * Simple Iris-like dataset:
     * Class 0 (setosa):     small flowers (petal ~1.5, sepal ~5.0)
     * Class 1 (versicolor): medium flowers (petal ~4.0, sepal ~6.0)
     * Class 2 (virginica):  large flowers (petal ~5.5, sepal ~6.5)
     */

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

    /* Train */
    NaiveBayes nb;
    nb_fit(&nb, X, y, n_samples, n_features, n_classes);

    printf("Model parameters:\n");
    const char *class_names[] = {"setosa", "versicolor", "virginica"};
    const char *feat_names[] = {"sepal_len", "petal_len"};
    for (int c = 0; c < n_classes; c++) {
        printf("  %s (prior=%.2f): ", class_names[c], nb.class_prior[c]);
        for (int f = 0; f < n_features; f++) {
            printf("%s=N(%.2f, %.2f)  ", feat_names[f],
                   nb.means[c][f], nb.stds[c][f]);
        }
        printf("\n");
    }

    /* Accuracy on training data */
    int correct = 0;
    for (int i = 0; i < n_samples; i++) {
        int pred = nb_predict(&nb, &X[i * n_features], NULL);
        if (pred == y[i]) correct++;
    }
    printf("\nTraining accuracy: %.1f%% (%d/%d)\n\n", 100.0 * correct / n_samples,
           correct, n_samples);

    /* Test predictions */
    printf("Test predictions:\n");
    double test_cases[][2] = {{5.0, 1.5}, {6.0, 4.0}, {6.5, 5.5}, {5.5, 3.0}};
    int n_tests = 4;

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

        printf("  (%.1f, %.1f) -> %s (%.0f%% | %.0f%% | %.0f%%)\n",
               test_cases[t][0], test_cases[t][1],
               class_names[pred],
               probs[0]*100, probs[1]*100, probs[2]*100);
    }

    printf("\nNaive Bayes strengths:\n");
    printf("  - Sangat cepat (training = hitung mean/std per class)\n");
    printf("  - Bekerja baik dengan data sedikit\n");
    printf("  - Baseline yang bagus untuk text classification\n");
    printf("  - Probabilistic output (bukan cuma label)\n\n");
}

/* =========================================================================
 * BAGIAN 4: Conditional Probability & Independence
 * =========================================================================
 * Memahami independence dan conditional independence penting karena:
 * - Menentukan arsitektur model (fitur mana independent?)
 * - Menentukan apakah Naive Bayes valid
 * - Graphical models (Bayesian Networks)
 */

/* Hitung mutual information: I(X;Y) = sum P(x,y) * log(P(x,y) / P(x)*P(y))
 * I(X;Y) = 0 jika X dan Y independent.
 * Semakin besar, semakin dependent. */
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
    printf("=== BAGIAN 4: Independence & Mutual Information ===\n\n");

    /* Contoh 1: Independent features (dice roll) */
    printf("Contoh 1: Dua dadu (independent)\n");
    double joint_indep[4] = {0.25, 0.25, 0.25, 0.25};  /* P(X,Y) = P(X)*P(Y) */
    double marginal[2] = {0.5, 0.5};
    double mi_indep = mutual_information(joint_indep, marginal, marginal, 2, 2);
    printf("  I(X;Y) = %.6f (= 0 -> independent)\n\n", mi_indep);

    /* Contoh 2: Dependent features */
    printf("Contoh 2: Height & weight (dependent)\n");
    double joint_dep[4] = {0.40, 0.10, 0.10, 0.40};  /* correlated */
    double mi_dep = mutual_information(joint_dep, marginal, marginal, 2, 2);
    printf("  I(X;Y) = %.6f (> 0 -> dependent)\n\n", mi_dep);

    /* Contoh 3: Perfectly dependent */
    printf("Contoh 3: X = Y (perfectly dependent)\n");
    double joint_perf[4] = {0.50, 0.00, 0.00, 0.50};
    double mi_perf = mutual_information(joint_perf, marginal, marginal, 2, 2);
    printf("  I(X;Y) = %.6f (= H(X) = maximum)\n\n", mi_perf);

    printf("Lesson untuk ML:\n");
    printf("  MI tinggi antar features -> features redundant\n");
    printf("  MI tinggi feature-target -> feature informatif, pilih ini!\n");
    printf("  Feature selection: rank features by MI dengan target.\n\n");
}

/* =========================================================================
 * BAGIAN 5: Sampling & Monte Carlo
 * =========================================================================
 * Banyak masalah ML yang integral-nya tidak bisa dihitung secara analitik.
 * Solusi: SAMPLING (Monte Carlo methods).
 *
 * Contoh di ML:
 * - Dropout = Monte Carlo approximation
 * - Bayesian Neural Network = sampling dari weight posterior
 * - MCMC = sampling dari distribusi yang complex
 * - Importance sampling = estimasi expected value
 *
 * Analogi Teknik Elektro:
 * - Monte Carlo = simulasi circuit dengan random component variations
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

/* Estimasi integral menggunakan Monte Carlo:
 * integral_a^b f(x) dx ≈ (b-a) * (1/N) * sum(f(x_i)) */
double monte_carlo_integrate(double (*f)(double), double a, double b, int n) {
    double sum = 0.0;
    for (int i = 0; i < n; i++) {
        double x = a + (b - a) * ((double)rand() / RAND_MAX);
        sum += f(x);
    }
    return (b - a) * sum / n;
}

/* Expected value: E[f(X)] dimana X ~ P(X)
 * E[f(X)] ≈ (1/N) * sum(f(x_i)), x_i ~ P(X) */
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
    printf("=== BAGIAN 5: Sampling & Monte Carlo ===\n\n");

    srand(42);

    /* Estimasi Pi */
    printf("--- Estimasi Pi dengan Monte Carlo ---\n");
    int sample_sizes[] = {100, 1000, 10000, 100000, 1000000};
    for (int s = 0; s < 5; s++) {
        double pi_est = monte_carlo_pi(sample_sizes[s]);
        printf("  N=%-8d: pi=%.6f  (error=%.6f)\n",
               sample_sizes[s], pi_est, fabs(pi_est - M_PI));
    }

    /* Estimasi integral */
    printf("\n--- Monte Carlo Integration ---\n");
    printf("Integral of N(0,1) from -3 to 3 (should be ~0.9973):\n");
    for (int s = 0; s < 5; s++) {
        double result = monte_carlo_integrate(gaussian_integral, -3.0, 3.0,
                                               sample_sizes[s]);
        printf("  N=%-8d: integral=%.6f\n", sample_sizes[s], result);
    }

    /* Expected values dari N(0,1) */
    printf("\n--- Expected Values E[f(X)], X ~ N(0,1) ---\n");
    int n_mc = 100000;
    double e_x2 = monte_carlo_expected_value(f_square, standard_normal_sample, n_mc);
    double e_abs = monte_carlo_expected_value(f_abs, standard_normal_sample, n_mc);

    printf("  E[X^2]  = %.4f (exact = 1.0000, = variance)\n", e_x2);
    printf("  E[|X|]  = %.4f (exact = %.4f = sqrt(2/pi))\n",
           e_abs, sqrt(2.0 / M_PI));

    printf("\nMonte Carlo di ML:\n");
    printf("  - Dropout: sample random subset neurons -> MC expectation\n");
    printf("  - Batch training: random batch = MC estimate of full gradient\n");
    printf("  - Data augmentation: sample transformations dari input\n");
    printf("  - More samples = less variance, but more compute\n\n");
}

/* =========================================================================
 * BAGIAN 6: Maximum Likelihood dari Nol
 * =========================================================================
 * MLE = cara paling standar untuk fit model ke data.
 *
 * w* = argmax_w P(data | w)
 *    = argmax_w sum_i log P(x_i | w)    (log-likelihood)
 *    = argmin_w -sum_i log P(x_i | w)   (negative log-likelihood = LOSS!)
 *
 * Koneksi ke loss function yang sudah kamu kenal:
 * - MSE loss = MLE dengan asumsi Gaussian noise
 * - Cross-entropy loss = MLE untuk classification (Bernoulli/Categorical)
 */

void demo_mle_connections(void) {
    printf("=== BAGIAN 6: MLE = Loss Functions yang Kamu Kenal ===\n\n");

    int n = 10;
    double x[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    double y[] = {2.1, 4.3, 5.8, 8.2, 9.9, 12.1, 14.3, 15.9, 18.2, 20.1};

    /* === Koneksi 1: MSE = Gaussian MLE === */
    printf("--- Koneksi 1: MSE Loss = Gaussian MLE ---\n\n");
    printf("Asumsi: y = wx + b + noise, noise ~ N(0, sigma^2)\n");
    printf("Maka: P(y|x,w,b) = N(y; wx+b, sigma^2)\n\n");
    printf("log P(data|w,b) = sum_i [-0.5*(y_i - wx_i - b)^2/sigma^2 + const]\n");
    printf("Maximize ini = minimize sum_i (y_i - wx_i - b)^2 = MSE!\n\n");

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

    printf("MLE result: y = %.4f*x + %.4f,  sigma=%.4f\n", w, b, sqrt(sigma_sq));
    printf("Dengan sigma, kamu bisa hitung P(y_new|x_new):\n");
    double x_new = 11.0;
    double pred = w * x_new + b;
    printf("  x=%.0f: pred=%.2f, 95%% CI=[%.2f, %.2f]\n\n",
           x_new, pred, pred - 1.96 * sqrt(sigma_sq),
           pred + 1.96 * sqrt(sigma_sq));

    /* === Koneksi 2: Cross-entropy = Bernoulli MLE === */
    printf("--- Koneksi 2: Cross-entropy Loss = Bernoulli MLE ---\n\n");
    printf("Asumsi: y ~ Bernoulli(p), dimana p = sigmoid(wx+b)\n");
    printf("P(y=1|x) = sigmoid(wx+b) = p\n");
    printf("P(y=0|x) = 1 - p\n\n");
    printf("log P(y|x) = y*log(p) + (1-y)*log(1-p)\n");
    printf("Maximize ini = minimize [-y*log(p) - (1-y)*log(1-p)]\n");
    printf("             = minimize BINARY CROSS-ENTROPY!\n\n");

    printf("Summary:\n");
    printf("  ┌────────────────────────┬──────────────────────────────┐\n");
    printf("  │ ML Loss Function       │ Probabilistic Interpretation │\n");
    printf("  ├────────────────────────┼──────────────────────────────┤\n");
    printf("  │ MSE                    │ Gaussian MLE (regression)    │\n");
    printf("  │ Binary Cross-Entropy   │ Bernoulli MLE (binary clf)   │\n");
    printf("  │ Categorical CE         │ Categorical MLE (multi clf)  │\n");
    printf("  │ MSE + L2 reg           │ Gaussian MLE + Gaussian MAP  │\n");
    printf("  │ MSE + L1 reg           │ Gaussian MLE + Laplace MAP   │\n");
    printf("  └────────────────────────┴──────────────────────────────┘\n\n");
}

/* =========================================================================
 * MAIN
 * =========================================================================
 */

int main(void) {
    printf("============================================================\n");
    printf("  FASE 3 - MODUL 3: Teori Probabilitas untuk ML\n");
    printf("============================================================\n\n");

    demo_probability_basics();
    demo_mle_map();
    demo_naive_bayes();
    demo_independence();
    demo_monte_carlo();
    demo_mle_connections();

    printf("============================================================\n");
    printf("  MODUL 3 SELESAI\n");
    printf("============================================================\n");
    printf("Next: 04_optimization_theory.c\n");

    return 0;
}

/*
 * =============================================================================
 * EXERCISE
 * =============================================================================
 *
 * Exercise 1: Implement Bayesian Linear Regression:
 *             Bukan cuma satu prediksi, tapi distribusi prediksi.
 *             P(y*|x*, X, y) = N(y*; mu*, sigma*^2)
 *             Plot confidence interval yang menyempit saat data bertambah.
 *
 * Exercise 2: Implement Naive Bayes untuk text classification (spam filter):
 *             - Tokenize text menjadi kata-kata
 *             - Hitung P(kata|spam) dan P(kata|ham) (Multinomial NB)
 *             - Tambahkan Laplace smoothing untuk kata yang belum pernah dilihat
 *
 * Exercise 3: Implement Rejection Sampling:
 *             - Generate samples dari distribusi target yang sulit
 *             - Gunakan proposal distribution yang mudah di-sample
 *             - Sample dari Beta(2,5) menggunakan uniform proposal
 *
 * Exercise 4: Implement Metropolis-Hastings MCMC:
 *             - Sample dari distribusi multimodal (mixture of Gaussians)
 *             - Track acceptance rate
 *             - Tune proposal distribution width
 *             Ini fondasi untuk Bayesian deep learning.
 *
 * =============================================================================
 * CHALLENGE: Implement Gaussian Process Regression dari nol:
 *            - Kernel function (RBF/squared exponential)
 *            - Prior: P(f) = N(0, K)
 *            - Posterior: P(f*|X, y, x*)
 *            - Bisa berikan prediction + uncertainty bands
 *            Ini "ML paling Bayesian" yang bisa kamu implement.
 * =============================================================================
 */
