#pragma once

#include <opencv2/core.hpp>
#include <vector>

#include "edge_infer/models.h"

namespace edge_infer {

// Saves inference work between frames (an experiment, see README "Skipping work").
//  - The detector runs only every detect_every frames; in between, each face is followed by
//    template matching on a half-size grayscale copy of the frame.
//  - A face is sent to the emotion model only when it is new, or classify_every frames passed
//    since its last classification, or it moved or changed size a lot since then.
// Frames are counted as processed by the inference thread, so if the pipeline drops camera
// frames the real gap between two counted frames is bigger.
// With detect_every = classify_every = 1 every face is detected and classified on every frame.
class FaceTracker {
   public:
    FaceTracker(int detect_every, int classify_every);

    // true on frames 0, N, 2N, ..., and whenever no face is being tracked (someone may appear)
    bool detect_this_frame() const;

    // Call once per frame. detections is the detector output on a detect frame, nullptr on
    // other frames. Returns the faces of this frame; those whose emotion is -1 must be
    // classified by the caller, the others carry their last known emotion.
    std::vector<Face> step(const cv::Mat& bgr, const std::vector<Face>* detections);

    // Call after classifying: faces is the vector step() returned, now with emotions filled in.
    void commit(const std::vector<Face>& faces);

   private:
    struct Track {
        Face face;
        cv::Rect2f classified_box;  // where the face was when its emotion was computed
        int age = 0;                // frames since then
        bool pending = false;       // step() asked for a new classification
    };

    bool follow(Track& track, const cv::Mat& small_gray);
    void match(const std::vector<Face>& detections);

    int detect_every_;
    int classify_every_;
    int frame_ = 0;
    cv::Mat prev_small_;  // previous frame, half size, grayscale
    std::vector<Track> tracks_;
};

}  // namespace edge_infer
