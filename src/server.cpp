#include "edge_infer/server.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/epoll.h>
#include <sys/eventfd.h>
#include <sys/socket.h>
#include <sys/uio.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>
#include <stdexcept>
#include <system_error>

namespace edge_infer {

namespace {

constexpr uint64_t kListenId = 0;
constexpr uint64_t kWakeId = 1;
constexpr size_t kMaxIov = 64;  // results per sendmsg(); IOV_MAX on Linux is 1024

[[noreturn]] void throw_errno(const char* what) {
    throw std::system_error(errno, std::generic_category(), what);
}

void epoll_add(int epoll_fd, int fd, uint32_t events, uint64_t id) {
    epoll_event ev{};
    ev.events = events;
    ev.data.u64 = id;
    if (epoll_ctl(epoll_fd, EPOLL_CTL_ADD, fd, &ev) < 0) throw_errno("epoll_ctl ADD");
}

void wake(int fd) {
    uint64_t one = 1;
    // can only fail if the counter would overflow, i.e. the loop is already due to wake up
    [[maybe_unused]] ssize_t n = write(fd, &one, sizeof(one));
}

}  // namespace

Server::Server(const ServerConfig& config) : config_(config) {
    if (config.client_queue == 0) throw std::invalid_argument("client_queue must be > 0");
    try {
        listen_fd_ = socket(AF_INET, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
        if (listen_fd_ < 0) throw_errno("socket");
        int yes = 1;  // restart right away instead of waiting out TIME_WAIT
        setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(config.port);
        if (inet_pton(AF_INET, config.bind_address.c_str(), &addr.sin_addr) != 1) {
            throw std::invalid_argument("bad bind address: " + config.bind_address);
        }
        if (bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
            throw_errno("bind");
        }
        if (listen(listen_fd_, SOMAXCONN) < 0) throw_errno("listen");
        socklen_t len = sizeof(addr);
        getsockname(listen_fd_, reinterpret_cast<sockaddr*>(&addr), &len);
        port_ = ntohs(addr.sin_port);

        wake_fd_ = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
        if (wake_fd_ < 0) throw_errno("eventfd");
        epoll_fd_ = epoll_create1(EPOLL_CLOEXEC);
        if (epoll_fd_ < 0) throw_errno("epoll_create1");
        epoll_add(epoll_fd_, listen_fd_, EPOLLIN, kListenId);
        epoll_add(epoll_fd_, wake_fd_, EPOLLIN, kWakeId);
    } catch (...) {
        for (int fd : {listen_fd_, wake_fd_, epoll_fd_}) {
            if (fd >= 0) close(fd);
        }
        throw;
    }
}

Server::~Server() {
    for (auto& [id, c] : conns_) close(c.fd);
    if (listen_fd_ >= 0) close(listen_fd_);
    close(wake_fd_);
    close(epoll_fd_);
}

void Server::stop() {
    stop_requested_ = true;
    wake(wake_fd_);
}

void Server::publish(const FrameResult& result) {
    auto msg = std::make_shared<const std::vector<uint8_t>>(protocol::encode_result(result));
    {
        std::lock_guard lock(inbox_mutex_);
        // bounded too, in case the loop thread stalls: same drop-oldest rule as the clients
        if (inbox_.size() >= config_.client_queue) {
            inbox_.erase(inbox_.begin());
            dropped_++;
        }
        inbox_.push_back(std::move(msg));
    }
    wake(wake_fd_);
}

void Server::run() {
    // epoll_wait wakes at least this often so timeouts are checked even when nothing happens
    constexpr auto kTick = std::chrono::milliseconds(250);
    epoll_event events[64];
    bool draining = false;
    Clock::time_point drain_deadline;
    while (true) {
        if (stop_requested_ && !draining) {
            // stop taking new clients, hand over what was published, then flush for a while
            close(listen_fd_);  // also removes it from the epoll set
            listen_fd_ = -1;
            deliver_published();
            draining = true;
            drain_deadline = Clock::now() + config_.drain_timeout;
        }
        if (draining && (queues_empty() || Clock::now() >= drain_deadline)) return;

        auto wait = kTick;
        if (draining) {
            wait = std::min(
                wait, std::chrono::ceil<std::chrono::milliseconds>(drain_deadline - Clock::now()));
        }
        int n = epoll_wait(epoll_fd_, events, 64, static_cast<int>(wait.count()));
        if (n < 0) {
            if (errno == EINTR) continue;  // a signal arrived; check stop_requested_ again
            throw_errno("epoll_wait");
        }
        for (int i = 0; i < n; i++) {
            uint64_t id = events[i].data.u64;
            uint32_t ev = events[i].events;
            if (id == kListenId) {
                accept_clients();
            } else if (id == kWakeId) {
                uint64_t count;
                [[maybe_unused]] ssize_t r = read(wake_fd_, &count, sizeof(count));  // reset
                deliver_published();
            } else if (conns_.count(id)) {  // may have been closed earlier in this batch
                if (ev & (EPOLLHUP | EPOLLERR)) {
                    close_client(id);
                    continue;
                }
                if (ev & EPOLLIN) read_client(id);
                if ((ev & EPOLLOUT) && conns_.count(id)) flush(id);
            }
        }
        close_timed_out_clients();
    }
}

// ponytail: O(clients) sweep every tick; fine for hundreds of clients. A timer heap keyed by
// deadline is the upgrade if this ever serves thousands.
void Server::close_timed_out_clients() {
    const Clock::time_point now = Clock::now();
    std::vector<uint64_t> expired;
    for (const auto& [id, c] : conns_) {
        bool never_subscribed = !c.subscribed && now - c.connected > config_.subscribe_timeout;
        bool write_stalled = !c.out.empty() && now - c.last_progress > config_.write_timeout;
        if (never_subscribed || write_stalled) expired.push_back(id);
    }
    for (uint64_t id : expired) {
        timed_out_++;  // before close_client(): whoever sees the client gone sees it counted
        close_client(id);
    }
}

bool Server::queues_empty() const {
    for (const auto& [id, c] : conns_) {
        if (!c.out.empty()) return false;
    }
    return true;
}

void Server::accept_clients() {
    while (true) {
        int fd = accept4(listen_fd_, nullptr, nullptr, SOCK_NONBLOCK | SOCK_CLOEXEC);
        if (fd < 0) {
            if (errno == EAGAIN || errno == EWOULDBLOCK) return;  // accepted them all
            if (errno == EINTR || errno == ECONNABORTED) continue;
            // EMFILE etc.: leave the rest in the backlog and try again on the next event
            return;
        }
        int yes = 1;  // results are small and latency matters: don't wait to batch them
        setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &yes, sizeof(yes));
        uint64_t id = next_id_++;
        Client& c = conns_[id];
        c.id = id;
        c.fd = fd;
        c.connected = Clock::now();
        epoll_add(epoll_fd_, fd, EPOLLIN, id);  // EOF shows up as EPOLLIN with recv() == 0
        clients_count_ = conns_.size();
    }
}

void Server::read_client(uint64_t id) {
    Client& c = conns_.at(id);
    uint8_t buf[4096];
    while (true) {
        ssize_t n = recv(c.fd, buf, sizeof(buf), 0);
        if (n > 0) {
            c.reader.feed(buf, static_cast<size_t>(n));
            continue;
        }
        if (n < 0 && errno == EINTR) continue;
        if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) break;
        close_client(id);  // 0 = peer closed, or a real error
        return;
    }
    while (std::optional<std::vector<uint8_t>> msg = c.reader.next()) {
        if (msg->size() == 1 && (*msg)[0] == static_cast<uint8_t>(protocol::MsgType::Subscribe)) {
            if (!c.subscribed) subscribers_count_++;
            c.subscribed = true;
        } else {
            close_client(id);  // the only thing a client may send is Subscribe
            return;
        }
    }
    if (c.reader.bad()) close_client(id);
}

void Server::deliver_published() {
    std::vector<Message> batch;
    {
        std::lock_guard lock(inbox_mutex_);
        batch.swap(inbox_);
    }
    if (batch.empty()) return;
    std::vector<uint64_t> ids;
    const Clock::time_point now = Clock::now();
    for (auto& [id, c] : conns_) {
        if (!c.subscribed) continue;
        if (c.out.empty()) c.last_progress = now;  // the write-stall clock starts now
        for (const Message& m : batch) {
            if (c.out.size() >= config_.client_queue) {
                // drop the oldest result not yet started: cutting one mid-message would leave
                // the client with a corrupt stream
                c.out.erase(c.out.begin() + (c.out_offset > 0 ? 1 : 0));
                dropped_++;
            }
            c.out.push_back(m);
        }
        ids.push_back(id);
    }
    for (uint64_t id : ids) {
        if (conns_.count(id)) flush(id);
    }
}

void Server::flush(uint64_t id) {
    Client& c = conns_.at(id);
    while (!c.out.empty()) {
        // Everything queued for this client in one sendmsg(), not one send() per result: a
        // client that fell k results behind then costs one syscall instead of k. Found with
        // strace at 2000 clients: the loop fell behind, each client's queue grew, and sending
        // it one result at a time multiplied the syscalls exactly when there was no time.
        iovec iov[kMaxIov];
        size_t count = 0;
        for (size_t i = 0; i < c.out.size() && count < kMaxIov; i++, count++) {
            const std::vector<uint8_t>& m = *c.out[i];
            const size_t skip = i == 0 ? c.out_offset : 0;  // front may be partly sent
            iov[count].iov_base = const_cast<uint8_t*>(m.data() + skip);
            iov[count].iov_len = m.size() - skip;
        }
        msghdr msg{};
        msg.msg_iov = iov;
        msg.msg_iovlen = count;
        // MSG_NOSIGNAL: a client that went away gives EPIPE instead of killing us with SIGPIPE
        ssize_t n = sendmsg(c.fd, &msg, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR) continue;
            if (errno == EAGAIN || errno == EWOULDBLOCK) {
                set_events(c, true);  // socket buffer full: continue when it drains
                return;
            }
            close_client(id);
            return;
        }
        if (n > 0) c.last_progress = Clock::now();
        // The kernel may take any number of bytes, ending anywhere, even mid-message: pop the
        // results it took completely, remember how far into the next one it got.
        auto sent = static_cast<size_t>(n);
        while (sent > 0) {
            const size_t left_in_front = c.out.front()->size() - c.out_offset;
            if (sent < left_in_front) {
                c.out_offset += sent;
                break;
            }
            sent -= left_in_front;
            c.out.pop_front();
            c.out_offset = 0;
        }
    }
    set_events(c, false);  // nothing left: stop asking for EPOLLOUT, or it fires constantly
}

void Server::set_events(Client& c, bool want_write) {
    if (c.writing == want_write) return;
    epoll_event ev{};
    ev.events = EPOLLIN | (want_write ? EPOLLOUT : 0u);
    ev.data.u64 = c.id;
    epoll_ctl(epoll_fd_, EPOLL_CTL_MOD, c.fd, &ev);
    c.writing = want_write;
}

void Server::close_client(uint64_t id) {
    auto it = conns_.find(id);
    if (it == conns_.end()) return;
    close(it->second.fd);  // also removes it from the epoll set
    if (it->second.subscribed) subscribers_count_--;
    conns_.erase(it);
    clients_count_ = conns_.size();
}

}  // namespace edge_infer
