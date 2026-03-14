/*
 * =============================================================================
 * FASE 8 — MODUL 1: PRODUCTION INFERENCE SERVER
 * =============================================================================
 *
 * Ini adalah puncak dari seluruh kurikulum.
 * Kita build sebuah inference server yang:
 * - Load model
 * - Accept HTTP-like requests
 * - Run inference
 * - Return predictions
 *
 * Di production nyata, ini menggunakan gRPC atau HTTP.
 * Di sini kita simulasikan dengan stdin/stdout untuk fokus
 * pada inference pipeline, bukan networking.
 *
 * Background backend developer kamu sangat berguna di sini:
 * - Request/response pattern
 * - Batch processing
 * - Performance profiling
 * - Error handling
 *
 * COMPILE:
 * g++ -Wall -Wextra -std=c++17 -O2 -o inference_server \
 *     01_inference_server.cpp -lm -lpthread
 *
 * =============================================================================
 */

#include <iostream>
#include <vector>
#include <string>
#include <sstream>
#include <chrono>
#include <algorithm>
#include <numeric>
#include <cmath>
#include <cstring>
#include <functional>
#include <queue>
#include <mutex>
#include <thread>
#include <atomic>
#include <condition_variable>

/* =========================================================================
 * BAGIAN 1: Model Definition
 * =========================================================================
 */

class SimpleModel {
public:
    struct Layer {
        std::vector<float> weights;
        std::vector<float> biases;
        int input_size;
        int output_size;
        bool use_relu;
    };

    SimpleModel() {}

    void add_layer(int in, int out, bool relu = true) {
        Layer l;
        l.input_size = in;
        l.output_size = out;
        l.use_relu = relu;
        l.weights.resize(out * in);
        l.biases.resize(out, 0.0f);

        /* He initialization */
        float scale = std::sqrt(2.0f / in);
        srand(42 + layers_.size());
        for (float& w : l.weights) {
            float u1 = ((float)rand() + 1) / (RAND_MAX + 1.0f);
            float u2 = (float)rand() / RAND_MAX;
            w = scale * std::sqrt(-2.0f * std::log(u1)) *
                std::cos(2.0f * M_PI * u2);
        }

        layers_.push_back(std::move(l));
    }

    std::vector<float> predict(const std::vector<float>& input) const {
        std::vector<float> current = input;

        for (size_t l = 0; l < layers_.size(); l++) {
            const auto& layer = layers_[l];
            std::vector<float> output(layer.output_size);

            for (int i = 0; i < layer.output_size; i++) {
                float sum = layer.biases[i];
                for (int j = 0; j < layer.input_size; j++) {
                    sum += layer.weights[i * layer.input_size + j] * current[j];
                }

                if (layer.use_relu && sum < 0) sum = 0;
                output[i] = sum;
            }

            /* Softmax on last layer */
            if (l == layers_.size() - 1) {
                float max_val = *std::max_element(output.begin(), output.end());
                float sum = 0;
                for (float& v : output) {
                    v = std::exp(v - max_val);
                    sum += v;
                }
                for (float& v : output) v /= sum;
            }

            current = std::move(output);
        }

        return current;
    }

    size_t total_params() const {
        size_t total = 0;
        for (const auto& l : layers_) {
            total += l.weights.size() + l.biases.size();
        }
        return total;
    }

private:
    std::vector<Layer> layers_;
};

/* =========================================================================
 * BAGIAN 2: Request Processing Pipeline
 * =========================================================================
 * Mirip dengan HTTP request pipeline di backend:
 * Request -> Validate -> Preprocess -> Inference -> Postprocess -> Response
 */

struct InferenceRequest {
    int id;
    std::vector<float> features;
    std::chrono::high_resolution_clock::time_point timestamp;
};

struct InferenceResponse {
    int id;
    int predicted_class;
    std::vector<float> probabilities;
    double latency_us;
    std::string error;
};

class InferenceServer {
public:
    InferenceServer(const SimpleModel& model, const std::vector<std::string>& class_names)
        : model_(model), class_names_(class_names), total_requests_(0),
          total_latency_us_(0) {}

    InferenceResponse process(const InferenceRequest& req) {
        auto start = std::chrono::high_resolution_clock::now();

        InferenceResponse resp;
        resp.id = req.id;

        /* Validate */
        if (req.features.empty()) {
            resp.error = "Empty features";
            return resp;
        }

        /* Inference */
        resp.probabilities = model_.predict(req.features);

        /* Post-process */
        resp.predicted_class = std::max_element(
            resp.probabilities.begin(), resp.probabilities.end()
        ) - resp.probabilities.begin();

        /* Metrics */
        auto end = std::chrono::high_resolution_clock::now();
        resp.latency_us = std::chrono::duration<double, std::micro>(end - start).count();

        total_requests_++;
        total_latency_us_ += resp.latency_us;
        latencies_.push_back(resp.latency_us);

        return resp;
    }

    void print_metrics() const {
        if (latencies_.empty()) return;

        std::vector<double> sorted_lat = latencies_;
        std::sort(sorted_lat.begin(), sorted_lat.end());

        double avg = total_latency_us_ / total_requests_;
        double p50 = sorted_lat[sorted_lat.size() * 50 / 100];
        double p95 = sorted_lat[sorted_lat.size() * 95 / 100];
        double p99 = sorted_lat[sorted_lat.size() * 99 / 100];

        std::cout << "\n=== Server Metrics ===\n";
        std::cout << "  Total requests: " << total_requests_ << "\n";
        printf("  Avg latency:  %.2f us\n", avg);
        printf("  P50 latency:  %.2f us\n", p50);
        printf("  P95 latency:  %.2f us\n", p95);
        printf("  P99 latency:  %.2f us\n", p99);
        printf("  Throughput:   %.0f req/sec\n",
               1e6 / avg);  /* approximate */
    }

    const std::vector<std::string>& class_names() const {
        return class_names_;
    }

private:
    SimpleModel model_;
    std::vector<std::string> class_names_;
    int total_requests_;
    double total_latency_us_;
    std::vector<double> latencies_;
};

/* =========================================================================
 * BAGIAN 3: Batch Processing
 * =========================================================================
 * Di production, requests sering di-batch untuk efficiency.
 */

class BatchProcessor {
public:
    BatchProcessor(InferenceServer& server, int batch_size)
        : server_(server), batch_size_(batch_size) {}

    std::vector<InferenceResponse> process_batch(
            const std::vector<InferenceRequest>& requests) {
        std::vector<InferenceResponse> responses;
        responses.reserve(requests.size());

        for (const auto& req : requests) {
            responses.push_back(server_.process(req));
        }

        return responses;
    }

private:
    InferenceServer& server_;
    int batch_size_;
};

/* =========================================================================
 * Demo
 * =========================================================================
 */

void demo_inference_server() {
    std::cout << "=== Motor Fault Detection Inference Server ===\n\n";

    /* Create model: 4 -> 16 -> 8 -> 3 */
    SimpleModel model;
    model.add_layer(4, 16, true);   /* Hidden 1 with ReLU */
    model.add_layer(16, 8, true);   /* Hidden 2 with ReLU */
    model.add_layer(8, 3, false);   /* Output (softmax applied internally) */

    printf("Model loaded: %zu parameters\n\n", model.total_params());

    /* Create server */
    std::vector<std::string> classes = {"Normal", "Bearing Fault", "Overheating"};
    InferenceServer server(model, classes);

    /* Simulate incoming requests */
    std::cout << "--- Processing individual requests ---\n\n";

    struct TestCase {
        std::string desc;
        std::vector<float> features;
    };

    std::vector<TestCase> test_cases = {
        {"Normal operation",     {1.5f, 45.0f, 10.0f, 55.0f}},
        {"High vibration",       {6.0f, 50.0f, 12.0f, 65.0f}},
        {"High temperature",     {2.0f, 80.0f, 15.0f, 60.0f}},
        {"High vibration+temp",  {7.0f, 75.0f, 18.0f, 72.0f}},
    };

    for (size_t i = 0; i < test_cases.size(); i++) {
        InferenceRequest req;
        req.id = i;
        req.features = test_cases[i].features;

        auto resp = server.process(req);

        printf("  Request %d (%s):\n", resp.id, test_cases[i].desc.c_str());
        printf("    Features: [%.1f, %.1f, %.1f, %.1f]\n",
               req.features[0], req.features[1],
               req.features[2], req.features[3]);
        printf("    Prediction: %s (class %d)\n",
               classes[resp.predicted_class].c_str(), resp.predicted_class);
        printf("    Probabilities: [");
        for (size_t j = 0; j < resp.probabilities.size(); j++) {
            printf("%.3f", resp.probabilities[j]);
            if (j < resp.probabilities.size() - 1) printf(", ");
        }
        printf("]\n");
        printf("    Latency: %.1f us\n\n", resp.latency_us);
    }

    /* Batch processing benchmark */
    std::cout << "--- Batch Processing Benchmark ---\n\n";

    int n_requests = 10000;
    std::vector<InferenceRequest> batch;
    srand(42);
    for (int i = 0; i < n_requests; i++) {
        InferenceRequest req;
        req.id = i;
        req.features = {
            1.0f + (float)rand() / RAND_MAX * 7.0f,
            30.0f + (float)rand() / RAND_MAX * 50.0f,
            5.0f + (float)rand() / RAND_MAX * 15.0f,
            45.0f + (float)rand() / RAND_MAX * 30.0f
        };
        batch.push_back(req);
    }

    BatchProcessor processor(server, 32);

    auto start = std::chrono::high_resolution_clock::now();
    auto responses = processor.process_batch(batch);
    auto end = std::chrono::high_resolution_clock::now();
    double total_time = std::chrono::duration<double>(end - start).count();

    printf("  Processed %d requests in %.4f sec\n", n_requests, total_time);
    printf("  Throughput: %.0f requests/sec\n", n_requests / total_time);

    /* Class distribution */
    int class_counts[3] = {0};
    for (const auto& resp : responses) {
        class_counts[resp.predicted_class]++;
    }
    std::cout << "\n  Class distribution:\n";
    for (int c = 0; c < 3; c++) {
        printf("    %s: %d (%.1f%%)\n",
               classes[c].c_str(), class_counts[c],
               100.0 * class_counts[c] / n_requests);
    }

    server.print_metrics();
}

/* =========================================================================
 * MAIN
 * =========================================================================
 */

int main() {
    std::cout << "============================================================\n";
    std::cout << "  FASE 8: Production Inference Server\n";
    std::cout << "============================================================\n\n";

    demo_inference_server();

    std::cout << "\n============================================================\n";
    std::cout << "  FASE 8 SELESAI - KURIKULUM LENGKAP!\n";
    std::cout << "============================================================\n\n";

    std::cout << "Selamat! Kamu telah menyelesaikan seluruh kurikulum.\n";
    std::cout << "Kamu sekarang memahami ML dari level byte sampai production.\n\n";

    std::cout << "Next steps:\n";
    std::cout << "  1. Coba implement llama.cpp-style LLM inference\n";
    std::cout << "  2. Pelajari CUDA programming untuk GPU acceleration\n";
    std::cout << "  3. Explore ONNX Runtime dan TensorRT untuk production\n";
    std::cout << "  4. Kontribusi ke open source ML C++ projects\n";

    return 0;
}

/*
 * =============================================================================
 * EXERCISE
 * =============================================================================
 *
 * Exercise 1: Implement HTTP server menggunakan simple socket:
 *             - Accept POST /predict dengan JSON body
 *             - Parse JSON input (features)
 *             - Run inference
 *             - Return JSON response (predictions + probabilities)
 *
 * Exercise 2: Implement model versioning:
 *             - Support loading multiple model versions
 *             - A/B testing: route percentage traffic ke model baru
 *             - Fallback: jika model baru gagal, gunakan model lama
 *
 * Exercise 3: Implement request queue dengan thread pool:
 *             - N worker threads process requests
 *             - Thread-safe queue untuk incoming requests
 *             - Benchmark throughput vs number of threads
 *
 * Exercise 4: Implement model warm-up:
 *             - Jalankan dummy inference saat startup
 *             - Measure cold start vs warm start latency
 *             - Ini penting di production karena first request
 *               selalu lebih lambat
 *
 * =============================================================================
 * CHALLENGE: Build COMPLETE end-to-end ML system:
 *            1. Data pipeline: baca CSV sensor data
 *            2. Preprocessing: normalize, split train/test
 *            3. Training: train model (di C)
 *            4. Export: save model ke binary format
 *            5. Inference server: load model, serve predictions
 *            6. Monitoring: track accuracy, latency, drift
 *            7. CLI tool: interact dengan server
 *
 *            Ini adalah capstone project yang menggabungkan
 *            SEMUA yang kamu pelajari dari Fase 0 sampai 8!
 * =============================================================================
 */
