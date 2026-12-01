#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "edge_infer/pipeline.h"
#include "edge_infer/protocol.h"

namespace edge_infer {

struct ServerConfig {
    uint16_t port = 7000;                    // 0 picks a free port (see Server::port())
    std::string bind_address = "127.0.0.1";  // loopback only by default
    size_t client_queue = 64;                // results queued per client before dropping old ones
    // A client that connected but hasn't sent Subscribe is closed after this.
    std::chrono::milliseconds subscribe_timeout{5000};
    // A client with unsent results that hasn't accepted a single byte for this long is closed.
    // Catches peers that vanished without a FIN (cable pulled, crashed host): results arrive
    // ~30 times a second, so a live subscriber never goes this long without progress.
    std::chrono::milliseconds write_timeout{5000};
    // On stop(): how long to keep sending already-queued results before closing clients.
    std::chrono::milliseconds drain_timeout{1000};
};

// TCP server that pushes every published FrameResult to all subscribed clients.
//
// One thread runs run(): a level-triggered epoll loop over non-blocking sockets. Other threads
// call publish(); it hands the encoded message to the loop through a mutex-protected inbox and
// wakes it with an eventfd. Each client has its own outgoing queue: a client that reads too
// slowly loses its oldest unsent results (latest result wins), and never slows the others.
class Server {
   public:
    explicit Server(const ServerConfig& config);
    ~Server();
    Server(const Server&) = delete;
    Server& operator=(const Server&) = delete;

    uint16_t port() const { return port_; }

    // Runs the event loop on the calling thread until stop() and the drain that follows it.
    void run();
    // Thread-safe; can be called before run() starts. Stops accepting clients, sends what is
    // already queued (up to drain_timeout), then run() returns; the destructor closes clients.
    void stop();
    // Thread-safe. Encodes once; the same bytes go to every subscriber.
    void publish(const FrameResult& result);

    size_t clients() const { return clients_count_; }
    size_t subscribers() const { return subscribers_count_; }
    uint64_t dropped() const { return dropped_; }      // results dropped for slow clients
    uint64_t timed_out() const { return timed_out_; }  // clients closed by a timeout

   private:
    using Message = std::shared_ptr<const std::vector<uint8_t>>;

    struct Client {
        uint64_t id = 0;
        int fd = -1;
        protocol::FrameReader reader;
        std::deque<Message> out;
        size_t out_offset = 0;  // bytes of out.front() already sent
        bool subscribed = false;
        bool writing = false;  // EPOLLOUT is registered
        Clock::time_point connected;
        Clock::time_point last_progress;  // last time out was empty or a send() took bytes
    };

    void accept_clients();
    void read_client(uint64_t id);
    void deliver_published();
    void flush(uint64_t id);
    void set_events(Client& c, bool want_write);
    void close_client(uint64_t id);
    void close_timed_out_clients();
    bool queues_empty() const;

    ServerConfig config_;
    uint16_t port_ = 0;
    int listen_fd_ = -1;
    int epoll_fd_ = -1;
    int wake_fd_ = -1;  // eventfd: publish() and stop() wake the loop through it

    // Epoll events carry a connection id, not the fd: a fd closed earlier in the same batch
    // can be reused by accept(), and its stale events must not reach the new connection.
    std::unordered_map<uint64_t, Client> conns_;  // only touched by the run() thread
    uint64_t next_id_ = 2;                        // 0 = listen socket, 1 = wake_fd_

    std::mutex inbox_mutex_;
    std::vector<Message> inbox_;  // published, not yet handed to clients

    std::atomic<bool> stop_requested_{false};
    std::atomic<size_t> clients_count_{0};
    std::atomic<size_t> subscribers_count_{0};
    std::atomic<uint64_t> dropped_{0};
    std::atomic<uint64_t> timed_out_{0};
};

}  // namespace edge_infer
