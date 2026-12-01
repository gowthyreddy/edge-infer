#pragma once

// Wire format between the server and its clients.
//
// Every message: u32 payload length (little-endian), then the payload. Payload byte 0 is the
// message type. All integers and floats are little-endian.
//
//   Subscribe (client -> server): [type=1]
//   Result    (server -> client): [type=2] [u32 frame_id] [i64 captured_ns] [u16 num_faces]
//                                 num_faces x [f32 x, y, w, h] [f32 score] [i8 emotion] [f32 prob]
//
// captured_ns is std::chrono::steady_clock (CLOCK_MONOTONIC on Linux), so it is only comparable
// on the same machine: enough for measuring capture -> client latency locally.

#include <cstdint>
#include <optional>
#include <vector>

#include "edge_infer/models.h"
#include "edge_infer/pipeline.h"

namespace edge_infer::protocol {

enum class MsgType : uint8_t { Subscribe = 1, Result = 2 };

// Largest payload accepted; a result with the maximum 65535 faces is ~1.6 MB.
constexpr uint32_t kMaxPayload = 2 * 1024 * 1024;

// Complete messages, length prefix included, ready to send.
std::vector<uint8_t> encode_subscribe();
std::vector<uint8_t> encode_result(const FrameResult& r);

struct ResultMsg {
    uint32_t frame_id = 0;
    int64_t captured_ns = 0;
    std::vector<Face> faces;
};
// Decodes a Result payload (without the length prefix). Throws std::runtime_error if malformed.
ResultMsg decode_result(const std::vector<uint8_t>& payload);

// Splits a byte stream into messages. TCP delivers bytes in arbitrary pieces, so a read can end
// in the middle of a length prefix or a payload; feed() keeps the leftover until the rest comes.
class FrameReader {
   public:
    void feed(const uint8_t* data, size_t size);
    // The next complete payload, or nullopt if more bytes are needed or the stream is bad().
    std::optional<std::vector<uint8_t>> next();
    // A length prefix was 0 or over kMaxPayload: the peer is broken or hostile, close it.
    bool bad() const { return bad_; }

   private:
    std::vector<uint8_t> buffer_;
    size_t pos_ = 0;  // start of the first unconsumed byte
    bool bad_ = false;
};

}  // namespace edge_infer::protocol
