// Runs the multithreaded pipeline on a video file replayed at camera rate and prints a summary.
// Usage: run_pipeline <video> [--models DIR] [--fps 30] [--threads 2] [--queue 1]
//                     [--max-frames N] [--emotion-threads 4] [--intra-threads 2] [--int8] [--warmup
//                     N]
//                     [--block] [--print]
// Also the benchmark harness: per-stage p50/p99, peak memory (max RSS) and CPU use.

#include <sys/resource.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "edge_infer/pipeline.h"

static double percentile(std::vector<double> values, double p) {
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    size_t index = static_cast<size_t>(p / 100.0 * (values.size() - 1) + 0.5);
    return values[index];
}

// one stage's timing over the measured frames
template <typename Field>
static void print_stage(const char* name, const std::vector<edge_infer::FrameResult>& results,
                        Field field) {
    std::vector<double> v;
    for (const edge_infer::FrameResult& r : results) v.push_back(r.*field);
    std::printf("  %-12s p50 %7.2f ms   p99 %7.2f ms\n", name, percentile(v, 50),
                percentile(v, 99));
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(
            stderr,
            "usage: %s <video> [--models DIR] [--fps 30] [--threads 2] [--queue 1] "
            "[--max-frames N] [--emotion-threads 4] [--intra-threads 2] [--int8] [--warmup N] "
            "[--detect-every N] [--classify-every N] [--block] [--print]\n",
            argv[0]);
        return 1;
    }

    edge_infer::PipelineConfig config;
    config.video_path = argv[1];
    bool print_results = false;
    size_t warmup = 10;  // first frames pay one-time costs (allocations, ORT first run)
    for (int i = 2; i < argc; i++) {
        std::string arg = argv[i];
        bool has_value = i + 1 < argc;
        if (arg == "--models" && has_value) {
            config.models_dir = argv[++i];
        } else if (arg == "--fps" && has_value) {
            config.fps = std::atof(argv[++i]);
        } else if (arg == "--threads" && has_value) {
            config.preprocess_threads = std::atoi(argv[++i]);
        } else if (arg == "--queue" && has_value) {
            config.queue_capacity = std::atoi(argv[++i]);
        } else if (arg == "--max-frames" && has_value) {
            config.max_frames = std::atoi(argv[++i]);
        } else if (arg == "--int8") {
            config.int8 = true;
        } else if (arg == "--intra-threads" && has_value) {
            config.intra_op_threads = std::atoi(argv[++i]);
        } else if (arg == "--emotion-threads" && has_value) {
            config.emotion_threads = std::atoi(argv[++i]);
        } else if (arg == "--detect-every" && has_value) {
            config.detect_every = std::atoi(argv[++i]);
        } else if (arg == "--classify-every" && has_value) {
            config.classify_every = std::atoi(argv[++i]);
        } else if (arg == "--warmup" && has_value) {
            warmup = std::atoi(argv[++i]);
        } else if (arg == "--block") {
            config.policy = edge_infer::OverflowPolicy::Block;
        } else if (arg == "--print") {
            print_results = true;
        } else {
            std::fprintf(stderr, "unknown or incomplete argument: %s\n", arg.c_str());
            return 1;
        }
    }
    if (config.preprocess_threads < 1 || config.queue_capacity < 1 || config.emotion_threads < 1 ||
        config.intra_op_threads < 1 || config.detect_every < 1 || config.classify_every < 1) {
        std::fprintf(stderr, "--threads, --queue and --emotion-threads must be at least 1\n");
        return 1;
    }

    try {
        edge_infer::Pipeline pipeline(config);
        edge_infer::PipelineStats stats = pipeline.run([&](const edge_infer::FrameResult& r) {
            if (!print_results) return;
            std::printf("frame %d: %zu face(s), %.1f ms", r.frame_id, r.faces.size(), r.latency_ms);
            for (const edge_infer::Face& f : r.faces) {
                std::printf("  [%s %.2f @ %.0f,%.0f,%.0f,%.0f]",
                            f.emotion >= 0 ? edge_infer::kEmotionLabels[f.emotion] : "-",
                            f.emotion_prob, f.box.x, f.box.y, f.box.width, f.box.height);
            }
            std::printf("\n");
        });

        std::printf(
            "models: %s, policy: %s, threads: preprocess %d, emotion %d, ORT intra-op %d, queue: "
            "%zu, "
            "fps: %.1f\n",
            config.int8 ? "int8" : "fp32",
            config.policy == edge_infer::OverflowPolicy::Block ? "block" : "drop-oldest",
            config.preprocess_threads, config.emotion_threads, config.intra_op_threads,
            config.queue_capacity, config.fps);
        std::printf("frames read: %d, processed: %d, dropped: %d\n", stats.frames_read,
                    stats.frames_processed, stats.frames_dropped);
        std::printf("throughput: %.1f processed frames/s over %.2f s\n",
                    stats.frames_processed / stats.seconds, stats.seconds);
        using edge_infer::FrameResult;
        std::vector<FrameResult> measured(
            stats.results.begin() + std::min(warmup, stats.results.size()), stats.results.end());
        std::printf("per frame, first %zu excluded as warm-up (%zu measured):\n", warmup,
                    measured.size());
        print_stage("latency", measured, &FrameResult::latency_ms);
        print_stage("preprocess", measured, &FrameResult::preprocess_ms);
        print_stage("detect", measured, &FrameResult::detect_ms);
        print_stage("emotion", measured, &FrameResult::emotion_ms);

        // whole process, including model loading
        rusage usage{};
        getrusage(RUSAGE_SELF, &usage);
        double cpu_s = usage.ru_utime.tv_sec + usage.ru_utime.tv_usec / 1e6 +
                       usage.ru_stime.tv_sec + usage.ru_stime.tv_usec / 1e6;
        std::printf("peak memory (max RSS): %.1f MB\n", usage.ru_maxrss / 1024.0);
        std::printf("CPU: %.2f s user+sys = %.2f cores busy on average\n", cpu_s,
                    cpu_s / stats.seconds);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
