// Load generator: N subscribers to a running `serve`, all on one epoll thread (a thread per
// client would compete with the server for CPU and distort what is measured). Measures capture
// -> client latency for every result each client receives. Runs until the server closes the
// connections (the video ended or it was stopped) or --seconds pass.
// Usage: loadgen [--port 7000] [--host 127.0.0.1] [--clients 100] [--seconds 0]
//
// captured_ns is the server's steady clock, so latency is only meaningful on the same machine.

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <sys/epoll.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <string>
#include <vector>

#include "edge_infer/protocol.h"

namespace proto = edge_infer::protocol;
using Clock = std::chrono::steady_clock;

namespace {

struct Subscriber {
    int fd = -1;
    proto::FrameReader reader;
    long received = 0;
    long gaps = 0;  // frame ids skipped: dropped by the pipeline or by the server for this client
    long last_id = -1;
};

double percentile(std::vector<double>& v, double p) {
    if (v.empty()) return 0.0;
    size_t i = static_cast<size_t>(p / 100.0 * (v.size() - 1) + 0.5);
    std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(i), v.end());
    return v[i];
}

}  // namespace

int main(int argc, char** argv) {
    int port = 7000;
    int num_clients = 100;
    double seconds = 0;
    std::string host = "127.0.0.1";
    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        bool has_value = i + 1 < argc;
        if (arg == "--port" && has_value) {
            port = std::atoi(argv[++i]);
        } else if (arg == "--host" && has_value) {
            host = argv[++i];
        } else if (arg == "--clients" && has_value) {
            num_clients = std::atoi(argv[++i]);
        } else if (arg == "--seconds" && has_value) {
            seconds = std::atof(argv[++i]);
        } else {
            std::fprintf(stderr,
                         "usage: %s [--port 7000] [--host 127.0.0.1] [--clients 100] "
                         "[--seconds 0]\n",
                         argv[0]);
            return 1;
        }
    }
    if (num_clients < 1 || port < 1 || port > 65535) {
        std::fprintf(stderr, "--clients must be at least 1, --port 1..65535\n");
        return 1;
    }

    // one fd per client: the usual soft limit of 1024 is too low for big runs
    rlimit lim{};
    getrlimit(RLIMIT_NOFILE, &lim);
    lim.rlim_cur = lim.rlim_max;
    setrlimit(RLIMIT_NOFILE, &lim);

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    if (inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) {
        std::fprintf(stderr, "bad host: %s\n", host.c_str());
        return 1;
    }

    int epoll_fd = epoll_create1(EPOLL_CLOEXEC);
    std::vector<Subscriber> subs(static_cast<size_t>(num_clients));
    const std::vector<uint8_t> subscribe = proto::encode_subscribe();
    for (size_t i = 0; i < subs.size(); i++) {
        // blocking connect + send: simple, and the server accepts thousands per second
        int fd = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
        if (fd < 0 || connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0 ||
            send(fd, subscribe.data(), subscribe.size(), MSG_NOSIGNAL) !=
                static_cast<ssize_t>(subscribe.size())) {
            std::fprintf(stderr, "client %zu: %s\n", i, std::strerror(errno));
            return 1;
        }
        // a 5-byte send on a fresh socket can't be partial; from here on, non-blocking
        fcntl(fd, F_SETFL, fcntl(fd, F_GETFL) | O_NONBLOCK);
        epoll_event ev{};
        ev.events = EPOLLIN;
        ev.data.u64 = i;
        epoll_ctl(epoll_fd, EPOLL_CTL_ADD, fd, &ev);
        subs[i].fd = fd;
    }
    std::printf("%d clients connected and subscribed\n", num_clients);
    std::fflush(stdout);

    std::vector<double> latencies_ms;
    latencies_ms.reserve(static_cast<size_t>(num_clients) * 800);
    const Clock::time_point start = Clock::now();
    int open = num_clients;
    std::vector<epoll_event> events(256);
    uint8_t buf[65536];
    while (open > 0) {
        if (seconds > 0 && Clock::now() - start > std::chrono::duration<double>(seconds)) break;
        int n = epoll_wait(epoll_fd, events.data(), static_cast<int>(events.size()), 100);
        for (int e = 0; e < n; e++) {
            Subscriber& s = subs[events[e].data.u64];
            bool closed = false;
            while (true) {
                ssize_t got = recv(s.fd, buf, sizeof(buf), 0);
                if (got > 0) {
                    s.reader.feed(buf, static_cast<size_t>(got));
                    continue;
                }
                if (got < 0 && errno == EINTR) continue;
                closed = !(got < 0 && (errno == EAGAIN || errno == EWOULDBLOCK));
                break;
            }
            // one timestamp per wakeup: every message in this batch arrived by now
            const int64_t now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                       Clock::now().time_since_epoch())
                                       .count();
            while (std::optional<std::vector<uint8_t>> p = s.reader.next()) {
                proto::ResultMsg m = proto::decode_result(*p);
                latencies_ms.push_back(static_cast<double>(now_ns - m.captured_ns) / 1e6);
                if (s.last_id >= 0) s.gaps += static_cast<long>(m.frame_id) - s.last_id - 1;
                s.last_id = static_cast<long>(m.frame_id);
                s.received++;
            }
            if (s.reader.bad()) {
                std::fprintf(stderr, "bad stream from server\n");
                return 1;
            }
            if (closed) {
                close(s.fd);  // also removes it from the epoll set
                s.fd = -1;
                open--;
            }
        }
    }
    const double elapsed = std::chrono::duration<double>(Clock::now() - start).count();

    long min_received = subs[0].received, max_received = 0, gaps = 0;
    for (const Subscriber& s : subs) {
        min_received = std::min(min_received, s.received);
        max_received = std::max(max_received, s.received);
        gaps += s.gaps;
        if (s.fd >= 0) close(s.fd);
    }
    std::printf("clients: %d, results received: %zu over %.1f s (%.0f/s)\n", num_clients,
                latencies_ms.size(), elapsed, latencies_ms.size() / elapsed);
    std::printf("results per client: min %ld, max %ld; frame-id gaps per client: %.1f\n",
                min_received, max_received, static_cast<double>(gaps) / num_clients);
    std::printf(
        "capture -> client latency: p50 %.2f ms, p99 %.2f ms, max %.2f ms\n",
        percentile(latencies_ms, 50), percentile(latencies_ms, 99),
        latencies_ms.empty() ? 0.0 : *std::max_element(latencies_ms.begin(), latencies_ms.end()));
    close(epoll_fd);
    return 0;
}
