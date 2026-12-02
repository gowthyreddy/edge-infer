#include "edge_infer/tracker.h"

#include <algorithm>
#include <cmath>
#include <opencv2/imgproc.hpp>

namespace edge_infer {

namespace {

constexpr int kSearchMargin = 12;         // half-size pixels a face may move between two frames
constexpr double kMinCorrelation = 0.6;   // weaker matches are not trusted: the face is dropped
constexpr float kMinIou = 0.4f;           // a detection this close to a track is the same face
constexpr float kChangeFraction = 0.25f;  // moved or resized by this much of the box: reclassify

bool changed_much(const cv::Rect2f& now, const cv::Rect2f& then) {
    const float moved = std::hypot((now.x + now.width / 2) - (then.x + then.width / 2),
                                   (now.y + now.height / 2) - (then.y + then.height / 2));
    return moved > kChangeFraction * std::max(then.width, then.height) ||
           std::abs(now.width - then.width) > kChangeFraction * then.width ||
           std::abs(now.height - then.height) > kChangeFraction * then.height;
}

}  // namespace

FaceTracker::FaceTracker(int detect_every, int classify_every)
    : detect_every_(std::max(detect_every, 1)), classify_every_(std::max(classify_every, 1)) {}

bool FaceTracker::detect_this_frame() const {
    return tracks_.empty() || frame_ % detect_every_ == 0;
}

std::vector<Face> FaceTracker::step(const cv::Mat& bgr, const std::vector<Face>* detections) {
    cv::Mat gray, small;
    cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);
    cv::resize(gray, small, cv::Size(), 0.5, 0.5, cv::INTER_AREA);

    for (Track& t : tracks_) t.age++;
    if (detections) {
        match(*detections);
    } else {
        std::vector<Track> kept;
        for (Track& t : tracks_) {
            if (!prev_small_.empty() && follow(t, small)) kept.push_back(t);
        }
        tracks_ = std::move(kept);
    }
    prev_small_ = small;
    frame_++;

    std::vector<Face> faces;
    for (Track& t : tracks_) {
        t.pending = t.face.emotion < 0 || t.age >= classify_every_ ||
                    changed_much(t.face.box, t.classified_box);
        faces.push_back(t.face);
        if (t.pending) faces.back().emotion = -1;
    }
    return faces;
}

void FaceTracker::commit(const std::vector<Face>& faces) {
    for (size_t i = 0; i < faces.size() && i < tracks_.size(); i++) {
        Track& t = tracks_[i];
        if (!t.pending || faces[i].emotion < 0) continue;
        t.face.emotion = faces[i].emotion;
        t.face.emotion_prob = faces[i].emotion_prob;
        t.classified_box = t.face.box;
        t.age = 0;
        t.pending = false;
    }
}

// Moves the track's box to where the face's pixels from the previous frame best match in this
// one. Returns false if no good match was found. Works at half size, which is 4x cheaper.
bool FaceTracker::follow(Track& track, const cv::Mat& small_gray) {
    const cv::Rect image(0, 0, small_gray.cols, small_gray.rows);
    const cv::Rect box =
        cv::Rect(cv::Point(cvRound(track.face.box.x / 2), cvRound(track.face.box.y / 2)),
                 cv::Size(cvRound(track.face.box.width / 2), cvRound(track.face.box.height / 2))) &
        image;
    if (box.width < 4 || box.height < 4) return false;
    const cv::Rect window =
        cv::Rect(box.x - kSearchMargin, box.y - kSearchMargin, box.width + 2 * kSearchMargin,
                 box.height + 2 * kSearchMargin) &
        image;

    cv::Mat result;
    cv::matchTemplate(small_gray(window), prev_small_(box), result, cv::TM_CCOEFF_NORMED);
    double best = 0;
    cv::Point at;
    cv::minMaxLoc(result, nullptr, &best, nullptr, &at);
    if (!(best >= kMinCorrelation)) return false;  // also true for NaN (a flat patch)

    const cv::Point shift = window.tl() + at - box.tl();
    track.face.box += cv::Point2f(static_cast<float>(shift.x * 2), static_cast<float>(shift.y * 2));
    return true;
}

// Keeps the emotion of every track that a detection overlaps; the others become new tracks.
void FaceTracker::match(const std::vector<Face>& detections) {
    std::vector<bool> used(tracks_.size(), false);
    std::vector<Track> next;
    for (const Face& d : detections) {
        int best = -1;
        float best_iou = kMinIou;
        for (size_t i = 0; i < tracks_.size(); i++) {
            const float v = used[i] ? 0.0f : iou(d.box, tracks_[i].face.box);
            if (v >= best_iou) {
                best = static_cast<int>(i);
                best_iou = v;
            }
        }
        Track t;
        if (best >= 0) {
            used[best] = true;
            t = tracks_[best];
        }
        t.face.box = d.box;
        t.face.score = d.score;
        next.push_back(t);
    }
    tracks_ = std::move(next);
}

}  // namespace edge_infer
