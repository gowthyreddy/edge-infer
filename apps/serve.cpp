// Runs the pipeline on a video replayed at camera rate and pushes every result to subscribed
// TCP clients. Stops when the video ends, or on SIGTERM / SIGINT (Ctrl-C): the pipeline drains,
// queued results are sent, clients are closed cleanly. A second signal exits immediately.
// Usage: serve <video> [--port 7000] [--bind 127.0.0.1] [--models DIR] [--fps 30] [--int8]
//              [--client-queue 64] [--wait-subscribers N]

#include <pthread.h>
#include <sys/resource.h>

#include <algorithm>
#include <atomic>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>
#include <thread>

#include "edge_infer/pipeline.h"
#include "edge_infer/server.h"
#include "edge_infer/thread_pool.h"

int main(int argc, char** argv) {
    // Signals are handled by one thread with sigtimedwait() instead of a handler: a handler may
    // only call async-signal-safe functions, a normal thread can call pipeline.stop(). Blocked
    // here, before any thread exists, so every thread (ours, ONNX Runtime's) inherits the mask
    // and the kernel never delivers SIGTERM to a random thread.
    sigset_t signals;
    sigemptyset(&signals);
    sigaddset(&signals, SIGTERM);
    sigaddset(&signals, SIGINT);
    pthread_sigmask(SIG_BLOCK, &signals, nullptr);

    if (argc < 2) {
        std::fprintf(stderr,
                     "usage: %s <video> [--port 7000] [--bind 127.0.0.1] [--models DIR] "
                     "[--fps 30] [--int8] [--client-queue 64] [--wait-subscribers N]\n",
                     argv[0]);
        return 1;
    }
    edge_infer::PipelineConfig config;
    config.video_path = argv[1];
    edge_infer::ServerConfig server_config;
    int port = server_config.port;
    int client_queue = static_cast<int>(server_config.client_queue);
    int wait_subscribers = 0;
    for (int i = 2; i < argc; i++) {
        std::string arg = argv[i];
        bool has_value = i + 1 < argc;
        if (arg == "--port" && has_value) {
            port = std::atoi(argv[++i]);
        } else if (arg == "--bind" && has_value) {
            server_config.bind_address = argv[++i];
        } else if (arg == "--models" && has_value) {
            config.models_dir = argv[++i];
        } else if (arg == "--fps" && has_value) {
            config.fps = std::atof(argv[++i]);
        } else if (arg == "--int8") {
            config.int8 = true;
        } else if (arg == "--wait-subscribers" && has_value) {
            wait_subscribers = std::atoi(argv[++i]);
        } else if (arg == "--client-queue" && has_value) {
            client_queue = std::atoi(argv[++i]);
        } else {
            std::fprintf(stderr, "unknown or incomplete argument: %s\n", arg.c_str());
            return 1;
        }
    }
    if (port < 0 || port > 65535 || client_queue < 1) {
        std::fprintf(stderr, "--port must be 0..65535 and --client-queue at least 1\n");
        return 1;
    }

    // one fd per client: the usual soft limit of 1024 is too low for big load tests
    rlimit lim{};
    getrlimit(RLIMIT_NOFILE, &lim);
    lim.rlim_cur = lim.rlim_max;
    setrlimit(RLIMIT_NOFILE, &lim);

    server_config.port = static_cast<uint16_t>(port);
    server_config.client_queue = static_cast<size_t>(client_queue);

    try {
        edge_infer::Server server(server_config);
        edge_infer::Pipeline pipeline(config);
        std::printf("listening on %s:%u\n", server_config.bind_address.c_str(), server.port());
        std::fflush(stdout);

        std::atomic<bool> done{false};
        std::atomic<int> stopped_by{0};
        std::thread signal_thread([&] {
            edge_infer::set_thread_name("signals");
            const timespec tick{0, 100'000'000};  // wake up now and then to check done
            while (!done) {
                int sig = sigtimedwait(&signals, nullptr, &tick);
                if (sig < 0) continue;                             // timeout or EINTR
                if (stopped_by.exchange(sig) != 0) std::_Exit(1);  // second signal: give up
                // Only the pipeline: it drains, run() below returns, and then the server is
                // stopped, so the last results still reach clients.
                pipeline.stop();
            }
        });
        std::thread server_thread([&] {
            edge_infer::set_thread_name("server");
            server.run();
        });
        auto shut_down = [&] {
            server.stop();
            server_thread.join();
            done = true;
            signal_thread.join();
        };

        // for load tests: start the video only once every client is listening, so all of them
        // see the same run from frame 0
        if (wait_subscribers > 0) {
            std::printf("waiting for %d subscribers\n", wait_subscribers);
            std::fflush(stdout);
        }
        while (server.subscribers() < static_cast<size_t>(wait_subscribers) && stopped_by == 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }

        edge_infer::PipelineStats stats;
        try {
            stats = pipeline.run([&](const edge_infer::FrameResult& r) { server.publish(r); });
        } catch (...) {
            shut_down();
            throw;
        }
        shut_down();
        if (stopped_by != 0) std::printf("stopped by %s\n", strsignal(stopped_by));
        std::printf(
            "frames processed: %d, clients at the end: %zu, results dropped for slow "
            "clients: %llu, clients timed out: %llu\n",
            stats.frames_processed, server.clients(),
            static_cast<unsigned long long>(server.dropped()),
            static_cast<unsigned long long>(server.timed_out()));

        // the pipeline's share of the latency clients see (capture -> publish)
        std::vector<double> lat;
        for (const edge_infer::FrameResult& r : stats.results) lat.push_back(r.latency_ms);
        std::sort(lat.begin(), lat.end());
        if (!lat.empty()) {
            std::printf("pipeline latency (capture -> publish): p50 %.2f ms, p99 %.2f ms\n",
                        lat[static_cast<size_t>(0.50 * (lat.size() - 1) + 0.5)],
                        lat[static_cast<size_t>(0.99 * (lat.size() - 1) + 0.5)]);
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
