// Wire protocol and epoll server. Run these under TSan and ASan too.

#include <gtest/gtest.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <thread>

#include "edge_infer/protocol.h"
#include "edge_infer/server.h"

using namespace edge_infer;
using namespace std::chrono_literals;
namespace proto = edge_infer::protocol;

namespace {

FrameResult make_result(int id, int num_faces) {
    FrameResult r;
    r.frame_id = id;
    r.captured = Clock::time_point(std::chrono::nanoseconds(1'000'000'000LL * id + 7));
    for (int i = 0; i < num_faces; i++) {
        Face f;
        f.box = cv::Rect2f(1.5f * i, 2.0f, 30.25f, 40.0f);
        f.score = 0.9f;
        f.emotion = i % kNumEmotions;
        f.emotion_prob = 0.5f + 0.01f * i;
        r.faces.push_back(f);
    }
    return r;
}

// Blocking test client. Reads time out after 5 s so a broken server fails the test, not hangs it.
class TestClient {
   public:
    explicit TestClient(uint16_t port, int rcvbuf = 0) {
        fd_ = socket(AF_INET, SOCK_STREAM, 0);
        if (rcvbuf > 0) setsockopt(fd_, SOL_SOCKET, SO_RCVBUF, &rcvbuf, sizeof(rcvbuf));
        timeval tv{5, 0};
        setsockopt(fd_, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(port);
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        connected_ = connect(fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0;
    }
    ~TestClient() { close(fd_); }

    bool connected() const { return connected_; }
    void send_bytes(const std::vector<uint8_t>& bytes) {
        ASSERT_EQ(send(fd_, bytes.data(), bytes.size(), 0), static_cast<ssize_t>(bytes.size()));
    }
    void subscribe() { send_bytes(proto::encode_subscribe()); }
    bool has_data() {
        uint8_t b;
        return recv(fd_, &b, 1, MSG_DONTWAIT | MSG_PEEK) > 0;
    }

    // Next message's payload; nullopt on EOF, timeout or a bad stream.
    std::optional<std::vector<uint8_t>> read_message() {
        while (true) {
            if (auto msg = reader_.next()) return msg;
            if (reader_.bad()) return std::nullopt;
            uint8_t buf[4096];
            ssize_t n = recv(fd_, buf, sizeof(buf), 0);
            if (n <= 0) return std::nullopt;
            reader_.feed(buf, static_cast<size_t>(n));
        }
    }

   private:
    int fd_ = -1;
    bool connected_ = false;
    proto::FrameReader reader_;
};

// Waits for a condition the server thread changes, with a timeout instead of a fixed sleep.
template <typename Pred>
bool eventually(Pred pred) {
    for (int i = 0; i < 500; i++) {
        if (pred()) return true;
        std::this_thread::sleep_for(10ms);
    }
    return false;
}

}  // namespace

// ---------------- protocol ----------------

TEST(Protocol, ResultRoundTripsByteByByte) {
    FrameResult r = make_result(42, 3);
    r.faces[1].emotion = -1;  // a face that wasn't classified
    std::vector<uint8_t> bytes = proto::encode_result(r);

    proto::FrameReader reader;
    for (size_t i = 0; i + 1 < bytes.size(); i++) {
        reader.feed(&bytes[i], 1);  // worst case for partial reads: one byte at a time
        ASSERT_FALSE(reader.next().has_value()) << "message complete too early at byte " << i;
    }
    reader.feed(&bytes.back(), 1);
    std::optional<std::vector<uint8_t>> payload = reader.next();
    ASSERT_TRUE(payload.has_value());

    proto::ResultMsg m = proto::decode_result(*payload);
    EXPECT_EQ(m.frame_id, 42u);
    EXPECT_EQ(m.captured_ns, 42'000'000'007LL);
    ASSERT_EQ(m.faces.size(), 3u);
    for (size_t i = 0; i < 3; i++) {
        EXPECT_EQ(m.faces[i].box, r.faces[i].box);
        EXPECT_EQ(m.faces[i].score, r.faces[i].score);
        EXPECT_EQ(m.faces[i].emotion, r.faces[i].emotion);
        EXPECT_EQ(m.faces[i].emotion_prob, r.faces[i].emotion_prob);
    }
}

TEST(Protocol, SplitsAStreamOfMessagesAtAnyChunkSize) {
    std::vector<uint8_t> stream;
    for (int id = 0; id < 5; id++) {
        std::vector<uint8_t> m = proto::encode_result(make_result(id, id));
        stream.insert(stream.end(), m.begin(), m.end());
    }
    for (size_t chunk : {1u, 3u, 7u, 64u, 100000u}) {
        proto::FrameReader reader;
        int got = 0;
        for (size_t i = 0; i < stream.size(); i += chunk) {
            reader.feed(&stream[i], std::min(chunk, stream.size() - i));
            while (auto p = reader.next()) {
                EXPECT_EQ(proto::decode_result(*p).frame_id, static_cast<uint32_t>(got));
                got++;
            }
        }
        EXPECT_EQ(got, 5) << "chunk size " << chunk;
    }
}

TEST(Protocol, RejectsZeroAndOversizedLengths) {
    for (uint32_t len : {0u, proto::kMaxPayload + 1, 0xFFFFFFFFu}) {
        proto::FrameReader reader;
        uint8_t prefix[4] = {static_cast<uint8_t>(len), static_cast<uint8_t>(len >> 8),
                             static_cast<uint8_t>(len >> 16), static_cast<uint8_t>(len >> 24)};
        reader.feed(prefix, 4);
        EXPECT_FALSE(reader.next().has_value());
        EXPECT_TRUE(reader.bad()) << "length " << len;
    }
}

TEST(Protocol, DecodeRejectsMalformedResults) {
    std::vector<uint8_t> bytes = proto::encode_result(make_result(1, 2));
    std::vector<uint8_t> payload(bytes.begin() + 4, bytes.end());

    std::vector<uint8_t> truncated(payload.begin(), payload.end() - 1);
    EXPECT_THROW(proto::decode_result(truncated), std::runtime_error);

    std::vector<uint8_t> trailing = payload;
    trailing.push_back(0);
    EXPECT_THROW(proto::decode_result(trailing), std::runtime_error);

    std::vector<uint8_t> bad_emotion = payload;
    bad_emotion[1 + 4 + 8 + 2 + 20] = 99;  // first face's emotion byte
    EXPECT_THROW(proto::decode_result(bad_emotion), std::runtime_error);

    EXPECT_THROW(proto::decode_result({1}), std::runtime_error);  // a Subscribe, not a Result
}

// ---------------- server ----------------

class ServerTest : public ::testing::Test {
   protected:
    static ServerConfig config() {
        ServerConfig c;
        c.port = 0;  // any free port
        return c;
    }
    void start(const ServerConfig& c = config()) {
        server_ = std::make_unique<Server>(c);
        thread_ = std::thread([this] { server_->run(); });
    }
    void TearDown() override {
        if (server_) {
            server_->stop();
            thread_.join();
        }
    }
    std::unique_ptr<Server> server_;
    std::thread thread_;
};

TEST_F(ServerTest, EverySubscriberGetsEveryResultInOrder) {
    start();
    constexpr int kClients = 50;
    std::vector<std::unique_ptr<TestClient>> clients;
    for (int i = 0; i < kClients; i++) {
        clients.push_back(std::make_unique<TestClient>(server_->port()));
        ASSERT_TRUE(clients.back()->connected());
        clients.back()->subscribe();
    }
    ASSERT_TRUE(eventually([&] { return server_->subscribers() == kClients; }));

    for (int id = 0; id < 10; id++) server_->publish(make_result(id, 2));
    for (auto& c : clients) {
        for (int id = 0; id < 10; id++) {
            std::optional<std::vector<uint8_t>> p = c->read_message();
            ASSERT_TRUE(p.has_value());
            EXPECT_EQ(proto::decode_result(*p).frame_id, static_cast<uint32_t>(id));
        }
    }
    EXPECT_EQ(server_->dropped(), 0u);
}

TEST_F(ServerTest, ClientsThatDidNotSubscribeGetNothing) {
    start();
    TestClient quiet(server_->port());
    TestClient sub(server_->port());
    sub.subscribe();
    ASSERT_TRUE(eventually([&] { return server_->subscribers() == 1 && server_->clients() == 2; }));
    server_->publish(make_result(0, 1));
    ASSERT_TRUE(sub.read_message().has_value());

    // the server fans out a batch to all clients in one pass and loopback send() lands in the
    // receiver's buffer immediately, so anything meant for quiet would be there already
    EXPECT_FALSE(quiet.has_data());
    EXPECT_EQ(server_->clients(), 2u);
}

// The core property of the fan-out: a client that stops reading loses old results, and the
// others, and publish(), don't wait for it. Results are large here so socket buffers fill up
// and sends go partial.
TEST_F(ServerTest, SlowClientDropsOldResultsWithoutBlockingOthers) {
    ServerConfig c = config();
    c.client_queue = 16;
    start(c);
    TestClient slow(server_->port(), /*rcvbuf=*/4096);
    TestClient fast(server_->port());
    slow.subscribe();
    fast.subscribe();
    ASSERT_TRUE(eventually([&] { return server_->subscribers() == 2; }));

    constexpr int kResults = 2000;
    std::atomic<int> fast_last{-1};
    std::atomic<bool> fast_in_order{true};
    std::thread reader([&] {
        while (fast_last < kResults - 1) {
            std::optional<std::vector<uint8_t>> p = fast.read_message();
            if (!p) return;
            int id = static_cast<int>(proto::decode_result(*p).frame_id);
            if (id <= fast_last) fast_in_order = false;
            fast_last = id;
        }
    });

    const auto start_time = Clock::now();
    for (int id = 0; id < kResults; id++) server_->publish(make_result(id, 200));  // ~5 KB each
    const auto publish_time = Clock::now() - start_time;
    reader.join();

    EXPECT_EQ(fast_last, kResults - 1);  // the fast client saw the latest result
    EXPECT_TRUE(fast_in_order);
    EXPECT_GT(server_->dropped(), 0u);  // the slow client lost some
    EXPECT_LT(publish_time, 5s);        // and publish() never waited for it

    // The slow client's stream is still valid, in order, and ends with the latest result:
    // dropping never cut a message that was half sent.
    int last = -1;
    while (last < kResults - 1) {
        std::optional<std::vector<uint8_t>> p = slow.read_message();
        ASSERT_TRUE(p.has_value()) << "slow client stream ended after frame " << last;
        int id = static_cast<int>(proto::decode_result(*p).frame_id);
        ASSERT_GT(id, last);
        last = id;
    }
}

TEST_F(ServerTest, ClosesAClientThatSendsGarbage) {
    start();
    TestClient bad(server_->port());
    TestClient good(server_->port());
    good.subscribe();
    ASSERT_TRUE(eventually([&] { return server_->clients() == 2; }));
    bad.send_bytes({0xFF, 0xFF, 0xFF, 0xFF});      // 4 GB length prefix
    EXPECT_FALSE(bad.read_message().has_value());  // the server closed it
    ASSERT_TRUE(eventually([&] { return server_->clients() == 1; }));

    server_->publish(make_result(7, 1));  // the other client is unaffected
    std::optional<std::vector<uint8_t>> p = good.read_message();
    ASSERT_TRUE(p.has_value());
    EXPECT_EQ(proto::decode_result(*p).frame_id, 7u);
}

TEST_F(ServerTest, ClientDisconnectsAreCleanedUp) {
    start();
    {
        TestClient a(server_->port());
        TestClient b(server_->port());
        a.subscribe();
        b.subscribe();
        ASSERT_TRUE(eventually([&] { return server_->subscribers() == 2; }));
    }  // both close here
    ASSERT_TRUE(eventually([&] { return server_->clients() == 0; }));
    EXPECT_EQ(server_->subscribers(), 0u);
    server_->publish(make_result(0, 1));  // nobody to send to; must not crash or SIGPIPE
}

TEST_F(ServerTest, StopBeforeRunReturnsImmediately) {
    server_ = std::make_unique<Server>(config());
    server_->stop();
    thread_ = std::thread([this] { server_->run(); });
}

TEST_F(ServerTest, ClosesClientsThatNeverSubscribe) {
    ServerConfig c = config();
    c.subscribe_timeout = 300ms;
    start(c);
    TestClient idle(server_->port());
    TestClient sub(server_->port());
    sub.subscribe();
    ASSERT_TRUE(eventually([&] { return server_->clients() == 2; }));
    EXPECT_FALSE(idle.read_message().has_value());  // EOF once the timeout fires
    ASSERT_TRUE(eventually([&] { return server_->clients() == 1; }));
    EXPECT_EQ(server_->timed_out(), 1u);
    EXPECT_EQ(server_->subscribers(), 1u);  // the subscriber is kept
}

// A subscriber that stops reading entirely (like a peer that vanished without a FIN) is closed
// once its socket hasn't taken a byte for write_timeout, while results keep coming.
TEST_F(ServerTest, ClosesSubscribersWhoseWritesStall) {
    ServerConfig c = config();
    c.write_timeout = 300ms;
    start(c);
    TestClient stuck(server_->port(), /*rcvbuf=*/4096);
    stuck.subscribe();
    ASSERT_TRUE(eventually([&] { return server_->subscribers() == 1; }));
    // keep publishing like a camera, ~5 KB results, until the socket buffers fill and it stalls
    bool closed = eventually([&] {
        for (int i = 0; i < 20; i++) server_->publish(make_result(i, 200));
        return server_->clients() == 0;
    });
    EXPECT_TRUE(closed);
    EXPECT_EQ(server_->timed_out(), 1u);
}

TEST_F(ServerTest, SlowButReadingClientIsNotTimedOut) {
    ServerConfig c = config();
    c.write_timeout = 300ms;
    start(c);
    TestClient sub(server_->port());
    sub.subscribe();
    ASSERT_TRUE(eventually([&] { return server_->subscribers() == 1; }));
    for (int id = 0; id < 10; id++) {  // 1 s of results, read 100 ms apart
        server_->publish(make_result(id, 1));
        ASSERT_TRUE(sub.read_message().has_value());
        std::this_thread::sleep_for(100ms);
    }
    EXPECT_EQ(server_->timed_out(), 0u);
    EXPECT_EQ(server_->clients(), 1u);
}

// Graceful shutdown: results published just before stop() still reach the client, then the
// client sees a clean EOF after the last complete message.
TEST_F(ServerTest, StopSendsQueuedResultsThenCloses) {
    // 400 results of ~25 KB = 10 MB, more than loopback socket buffers hold (they grow to ~4 MB),
    // so most results are still in the server's own queue when stop() is called and only the
    // drain can deliver them. (With fewer, the kernel buffers everything and the test can't
    // tell a drain from none: checked by disabling the drain.)
    constexpr int kResults = 400;
    ServerConfig c = config();
    c.client_queue = kResults;
    c.drain_timeout = 10s;  // generous: sanitizer builds are slow
    start(c);
    TestClient sub(server_->port());
    sub.subscribe();
    ASSERT_TRUE(eventually([&] { return server_->subscribers() == 1; }));
    const uint16_t port = server_->port();
    for (int id = 0; id < kResults; id++) server_->publish(make_result(id, 1000));
    server_->stop();

    for (int id = 0; id < kResults; id++) {  // the server keeps sending while it drains
        std::optional<std::vector<uint8_t>> p = sub.read_message();
        ASSERT_TRUE(p.has_value()) << "lost result " << id;
        EXPECT_EQ(proto::decode_result(*p).frame_id, static_cast<uint32_t>(id));
    }
    thread_.join();                                // run() returns once the queue is empty
    server_.reset();                               // the destructor closes the client sockets
    EXPECT_FALSE(sub.read_message().has_value());  // clean EOF after the last full message
    EXPECT_FALSE(TestClient(port).connected());    // no longer listening
    EXPECT_EQ(server_, nullptr);
}
