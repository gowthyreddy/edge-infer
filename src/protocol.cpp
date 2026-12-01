#include "edge_infer/protocol.h"

#include <cstring>
#include <stdexcept>

namespace edge_infer::protocol {

namespace {

// Explicit byte order instead of memcpy'ing structs: no padding, same bytes on any host.
void put_u32(std::vector<uint8_t>& out, uint32_t v) {
    for (int i = 0; i < 4; i++) out.push_back(static_cast<uint8_t>(v >> (8 * i)));
}
void put_u64(std::vector<uint8_t>& out, uint64_t v) {
    for (int i = 0; i < 8; i++) out.push_back(static_cast<uint8_t>(v >> (8 * i)));
}
void put_f32(std::vector<uint8_t>& out, float f) {
    uint32_t v;
    std::memcpy(&v, &f, 4);
    put_u32(out, v);
}

uint32_t get_u32(const uint8_t* p) {
    return p[0] | (p[1] << 8) | (p[2] << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

// Reads fields from a payload, checking every read against the end.
class Cursor {
   public:
    explicit Cursor(const std::vector<uint8_t>& data) : data_(data) {}
    const uint8_t* take(size_t n) {
        if (data_.size() - pos_ < n) throw std::runtime_error("result message truncated");
        const uint8_t* p = data_.data() + pos_;
        pos_ += n;
        return p;
    }
    uint8_t u8() { return *take(1); }
    uint16_t u16() {
        const uint8_t* p = take(2);
        return static_cast<uint16_t>(p[0] | (p[1] << 8));
    }
    uint32_t u32() { return get_u32(take(4)); }
    uint64_t u64() {
        uint64_t lo = u32();
        return lo | (static_cast<uint64_t>(u32()) << 32);
    }
    float f32() {
        uint32_t v = u32();
        float f;
        std::memcpy(&f, &v, 4);
        return f;
    }
    bool done() const { return pos_ == data_.size(); }

   private:
    const std::vector<uint8_t>& data_;
    size_t pos_ = 0;
};

// Writes the length prefix once the payload is complete.
std::vector<uint8_t> finish(std::vector<uint8_t> msg) {
    uint32_t len = static_cast<uint32_t>(msg.size() - 4);
    for (int i = 0; i < 4; i++) msg[i] = static_cast<uint8_t>(len >> (8 * i));
    return msg;
}

}  // namespace

std::vector<uint8_t> encode_subscribe() {
    return finish({0, 0, 0, 0, static_cast<uint8_t>(MsgType::Subscribe)});
}

std::vector<uint8_t> encode_result(const FrameResult& r) {
    if (r.faces.size() > UINT16_MAX) throw std::invalid_argument("too many faces for one message");
    std::vector<uint8_t> out(4);  // length prefix, filled in by finish()
    out.reserve(4 + 15 + r.faces.size() * 25);
    out.push_back(static_cast<uint8_t>(MsgType::Result));
    put_u32(out, static_cast<uint32_t>(r.frame_id));
    put_u64(out, static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                           r.captured.time_since_epoch())
                                           .count()));
    uint16_t n = static_cast<uint16_t>(r.faces.size());
    out.push_back(static_cast<uint8_t>(n));
    out.push_back(static_cast<uint8_t>(n >> 8));
    for (const Face& f : r.faces) {
        put_f32(out, f.box.x);
        put_f32(out, f.box.y);
        put_f32(out, f.box.width);
        put_f32(out, f.box.height);
        put_f32(out, f.score);
        out.push_back(static_cast<uint8_t>(static_cast<int8_t>(f.emotion)));
        put_f32(out, f.emotion_prob);
    }
    return finish(std::move(out));
}

ResultMsg decode_result(const std::vector<uint8_t>& payload) {
    Cursor c(payload);
    if (c.u8() != static_cast<uint8_t>(MsgType::Result)) {
        throw std::runtime_error("not a result message");
    }
    ResultMsg m;
    m.frame_id = c.u32();
    m.captured_ns = static_cast<int64_t>(c.u64());
    uint16_t n = c.u16();
    m.faces.resize(n);
    for (Face& f : m.faces) {
        f.box.x = c.f32();
        f.box.y = c.f32();
        f.box.width = c.f32();
        f.box.height = c.f32();
        f.score = c.f32();
        f.emotion = static_cast<int8_t>(c.u8());
        f.emotion_prob = c.f32();
        if (f.emotion < -1 || f.emotion >= kNumEmotions) {
            throw std::runtime_error("emotion index out of range");
        }
    }
    if (!c.done()) throw std::runtime_error("trailing bytes after result message");
    return m;
}

void FrameReader::feed(const uint8_t* data, size_t size) {
    // drop consumed bytes now and then, so the buffer doesn't grow forever
    if (pos_ > 0 && pos_ >= buffer_.size() / 2) {
        buffer_.erase(buffer_.begin(), buffer_.begin() + static_cast<std::ptrdiff_t>(pos_));
        pos_ = 0;
    }
    buffer_.insert(buffer_.end(), data, data + size);
}

std::optional<std::vector<uint8_t>> FrameReader::next() {
    if (bad_ || buffer_.size() - pos_ < 4) return std::nullopt;
    uint32_t len = get_u32(buffer_.data() + pos_);
    if (len == 0 || len > kMaxPayload) {
        bad_ = true;
        return std::nullopt;
    }
    if (buffer_.size() - pos_ - 4 < len) return std::nullopt;  // payload not all here yet
    auto begin = buffer_.begin() + static_cast<std::ptrdiff_t>(pos_ + 4);
    std::vector<uint8_t> payload(begin, begin + len);
    pos_ += 4 + len;
    return payload;
}

}  // namespace edge_infer::protocol
