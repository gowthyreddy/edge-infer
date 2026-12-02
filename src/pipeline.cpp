#include "edge_infer/pipeline.h"

#include <atomic>
#include <exception>
#include <latch>
#include <mutex>
#include <opencv2/core/utility.hpp>
#include <opencv2/videoio.hpp>
#include <stdexcept>
#include <thread>

#include "edge_infer/thread_pool.h"
#include "edge_infer/tracker.h"

namespace edge_infer {

namespace {

// A frame after preprocessing, waiting for inference.
struct PreparedFrame {
    int id = 0;
    Clock::time_point captured;
    cv::Mat image;              // original frame, needed to crop faces for the emotion model
    std::vector<float> tensor;  // detector input
    double preprocess_ms = 0.0;
};

double ms_between(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

// Classifies every face that has no emotion yet (emotion == -1), sharing the work between the
// calling thread and up to pool_threads pool workers. ONNX Runtime allows concurrent Run() calls on
// one session.
void classify_faces(EmotionClassifier& classifier, const cv::Mat& image, std::vector<Face>& faces,
                    ThreadPool& pool, int pool_threads) {
    std::atomic<size_t> next{0};
    size_t pending = 0;
    for (const Face& f : faces) pending += f.emotion < 0;
    std::mutex error_mutex;
    std::exception_ptr error;
    auto work = [&] {
        for (size_t i; (i = next++) < faces.size();) {
            if (faces[i].emotion >= 0) continue;  // already known (carried over by the tracker)
            try {
                classifier.classify(image, faces[i]);
            } catch (...) {
                std::lock_guard lock(error_mutex);
                if (!error) error = std::current_exception();
            }
        }
    };
    // no point waking a helper for a face that isn't there
    const auto helpers = static_cast<std::ptrdiff_t>(
        std::min(static_cast<size_t>(pool_threads), pending == 0 ? 0 : pending - 1));
    std::latch done(helpers);
    for (std::ptrdiff_t h = 0; h < helpers; h++) {
        if (!pool.submit([&] {
                work();
                done.count_down();
            })) {
            done.count_down();  // pool shut down; the caller's work() still covers every face
        }
    }
    work();
    done.wait();  // helpers reference this stack frame, so wait even if we already have an error
    if (error) std::rethrow_exception(error);
}

}  // namespace

Pipeline::Pipeline(const PipelineConfig& config)
    : config_(config),
      detector_(config.models_dir + "/version-RFB-320" + (config.int8 ? "-int8" : "") + ".onnx",
                config.intra_op_threads),
      classifier_(config.models_dir + "/emotion-ferplus-8" + (config.int8 ? "-int8" : "") + ".onnx",
                  config.intra_op_threads) {
    // We manage threads ourselves; stop OpenCV from starting its own pool inside resize etc.
    // (it would compete with our threads for the same cores).
    cv::setNumThreads(1);
}

PipelineStats Pipeline::run(const std::function<void(const FrameResult&)>& on_result) {
    // FFmpeg backend explicitly: with the default (CAP_ANY), a bad path makes OpenCV probe for
    // USB cameras through libgphoto2, which leaks memory (found with ASan).
    cv::VideoCapture video(config_.video_path, cv::CAP_FFMPEG);
    if (!video.isOpened()) throw std::runtime_error("cannot open video: " + config_.video_path);

    stop_requested_ = false;
    PipelineStats stats;
    const Clock::time_point start = Clock::now();

    // The policy applies to both queues in front of the slow stages. Inference is the slowest
    // stage, so stale frames must be dropped right in front of it: dropping only at the pool's
    // input let preprocessed frames pile up there and pushed p99 latency to ~0.8 s.
    // Results are never dropped; the output stage is fast.
    ThreadPool preprocess_pool(config_.preprocess_threads, config_.queue_capacity, config_.policy,
                               "preprocess");
    BoundedQueue<PreparedFrame> prepared(config_.queue_capacity, config_.policy);
    BoundedQueue<FrameResult> results(config_.queue_capacity, OverflowPolicy::Block);
    // helpers for the inference thread's per-face emotion work; Block, so no face is ever dropped
    const int emotion_helpers = std::max(config_.emotion_threads - 1, 0);
    ThreadPool emotion_pool(emotion_helpers, std::max(emotion_helpers, 1), OverflowPolicy::Block,
                            "emotion");
    FaceTracker tracker(config_.detect_every, config_.classify_every);
    const bool skipping = config_.detect_every > 1 || config_.classify_every > 1;
    int stale_skipped = 0;            // written only by the inference thread
    std::exception_ptr worker_error;  // written only by the inference thread

    // ---- decode thread: read frames at camera rate, hand each one to the pool ----
    std::thread decode_thread([&] {
        set_thread_name("decode");
        const auto period = std::chrono::duration_cast<Clock::duration>(
            std::chrono::duration<double>(config_.fps > 0 ? 1.0 / config_.fps : 0.0));
        Clock::time_point next_frame = Clock::now();
        int id = 0;
        while (!stop_requested_) {
            if (config_.max_frames > 0 && id >= config_.max_frames) break;
            cv::Mat image;  // new Mat each time, so the reader never overwrites a queued frame
            if (!video.read(image)) break;
            Clock::time_point captured = Clock::now();
            stats.frames_read++;

            // cv::Mat copies are cheap (reference counted), so the lambda can own the frame
            preprocess_pool.submit([&prepared, id, captured, image] {
                PreparedFrame p;
                p.id = id;
                p.captured = captured;
                p.image = image;
                Clock::time_point t0 = Clock::now();
                p.tensor = preprocess_ultraface(image);
                p.preprocess_ms = ms_between(t0, Clock::now());
                prepared.push(std::move(p));  // false if inference has shut down; that's fine
            });
            id++;

            if (config_.fps > 0) {
                next_frame += period;
                std::this_thread::sleep_until(next_frame);
            }
        }
        // shutdown in order: finish queued preprocessing, then tell inference no more is coming
        preprocess_pool.shutdown();
        prepared.close();
    });

    // ---- inference thread: detector + emotion classifier ----
    std::thread inference_thread([&] {
        set_thread_name("inference");
        try {
            int last_id = -1;
            while (std::optional<PreparedFrame> p = prepared.pop()) {
                // the pool can finish frames out of order; a newer frame already went through
                if (p->id < last_id) {
                    stale_skipped++;
                    continue;
                }
                last_id = p->id;
                FrameResult r;
                r.frame_id = p->id;
                r.captured = p->captured;
                r.preprocess_ms = p->preprocess_ms;
                Clock::time_point t0 = Clock::now();
                if (skipping) {
                    std::vector<Face> detections;
                    const bool detect = tracker.detect_this_frame();
                    if (detect) {
                        detections =
                            detector_.detect_preprocessed(p->tensor, p->image.cols, p->image.rows);
                    }
                    r.faces = tracker.step(p->image, detect ? &detections : nullptr);
                } else {
                    r.faces =
                        detector_.detect_preprocessed(p->tensor, p->image.cols, p->image.rows);
                }
                Clock::time_point t1 = Clock::now();
                classify_faces(classifier_, p->image, r.faces, emotion_pool, emotion_helpers);
                if (skipping) tracker.commit(r.faces);
                r.detect_ms = ms_between(t0, t1);
                r.emotion_ms = ms_between(t1, Clock::now());
                results.push(std::move(r));
            }
        } catch (...) {
            worker_error = std::current_exception();
            stop_requested_ = true;
            prepared.close();  // so pool workers blocked on push() can exit
        }
        results.close();
    });

    // ---- output: this thread ----
    std::exception_ptr output_error;
    try {
        while (std::optional<FrameResult> r = results.pop()) {
            r->latency_ms = ms_between(r->captured, Clock::now());
            stats.frames_processed++;
            if (on_result) on_result(*r);
            r->faces.clear();  // keep only the timings; a long run would otherwise hold every box
            stats.results.push_back(std::move(*r));
        }
    } catch (...) {
        // on_result threw: stop everything, but still join the threads before rethrowing
        output_error = std::current_exception();
        stop_requested_ = true;
        results.close();
    }

    decode_thread.join();
    inference_thread.join();
    if (worker_error) std::rethrow_exception(worker_error);
    if (output_error) std::rethrow_exception(output_error);

    stats.frames_dropped =
        static_cast<int>(preprocess_pool.dropped() + prepared.dropped()) + stale_skipped;
    stats.seconds = ms_between(start, Clock::now()) / 1000.0;
    return stats;
}

}  // namespace edge_infer
