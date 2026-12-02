// Tests for FaceTracker on synthetic images (no models needed).

#include <gtest/gtest.h>

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include "edge_infer/tracker.h"

using namespace edge_infer;

namespace {

// 640x480 blurred noise: every patch is unique, so template matching has one right answer
cv::Mat noise_image(unsigned seed = 1) {
    cv::Mat image(480, 640, CV_8UC3);
    cv::RNG rng(seed);
    rng.fill(image, cv::RNG::UNIFORM, 0, 256);
    cv::GaussianBlur(image, image, cv::Size(0, 0),
                     2.0);  // smooth, like a photo: sub-pixel shifts still match
    return image;
}

cv::Mat shifted(const cv::Mat& image, int dx) {
    cv::Mat out;
    cv::Mat shift = (cv::Mat_<double>(2, 3) << 1, 0, dx, 0, 1, 0);
    cv::warpAffine(image, out, shift, image.size());
    return out;
}

Face face_at(float x, float y, float size = 100) {
    Face f;
    f.box = cv::Rect2f(x, y, size, size);
    f.score = 0.9f;
    return f;
}

void set_emotion(std::vector<Face>& faces, int emotion) {
    for (Face& f : faces) {
        if (f.emotion < 0) f.emotion = emotion;
    }
}

}  // namespace

TEST(FaceTracker, DetectsOnFirstFrameThenEveryNth) {
    FaceTracker tracker(3, 1);
    cv::Mat image = noise_image();
    EXPECT_TRUE(tracker.detect_this_frame());  // nothing tracked yet
    std::vector<Face> detections = {face_at(200, 150)};
    tracker.commit(tracker.step(image, &detections));  // frame 0
    EXPECT_FALSE(tracker.detect_this_frame());         // frame 1
    tracker.step(image, nullptr);
    EXPECT_FALSE(tracker.detect_this_frame());  // frame 2
    tracker.step(image, nullptr);
    EXPECT_TRUE(tracker.detect_this_frame());  // frame 3
}

TEST(FaceTracker, DetectsEveryFrameWhileNobodyIsTracked) {
    FaceTracker tracker(10, 1);
    cv::Mat image = noise_image();
    std::vector<Face> none;
    for (int i = 0; i < 4; i++) {
        EXPECT_TRUE(tracker.detect_this_frame());
        EXPECT_TRUE(tracker.step(image, &none).empty());
    }
}

TEST(FaceTracker, FollowsAMovingFace) {
    FaceTracker tracker(100, 1);
    cv::Mat image = noise_image();
    std::vector<Face> detections = {face_at(200, 150)};
    tracker.commit(tracker.step(image, &detections));
    std::vector<Face> faces = tracker.step(shifted(image, 6), nullptr);
    ASSERT_EQ(faces.size(), 1u);
    EXPECT_NEAR(faces[0].box.x, 206.0f, 2.0f);  // half-size matching: 2 px precision
    EXPECT_NEAR(faces[0].box.y, 150.0f, 2.0f);
    EXPECT_EQ(faces[0].box.width, 100.0f);
}

TEST(FaceTracker, DropsAFaceThatDisappears) {
    FaceTracker tracker(100, 1);
    std::vector<Face> detections = {face_at(200, 150)};
    tracker.commit(tracker.step(noise_image(1), &detections));
    EXPECT_TRUE(tracker.step(noise_image(2), nullptr).empty());  // a different scene
}

TEST(FaceTracker, ReusesEmotionUntilClassifyEveryFramesPassed) {
    FaceTracker tracker(100, 3);
    cv::Mat image = noise_image();
    std::vector<Face> detections = {face_at(200, 150)};

    std::vector<Face> faces = tracker.step(image, &detections);  // frame 0: new face
    ASSERT_EQ(faces.size(), 1u);
    EXPECT_EQ(faces[0].emotion, -1);
    set_emotion(faces, 5);
    tracker.commit(faces);

    for (int frame = 1; frame <= 2; frame++) {  // frames 1, 2: carried over
        faces = tracker.step(shifted(image, frame), nullptr);
        ASSERT_EQ(faces.size(), 1u);
        EXPECT_EQ(faces[0].emotion, 5) << "frame " << frame;
    }
    faces = tracker.step(shifted(image, 3), nullptr);  // frame 3: due again
    ASSERT_EQ(faces.size(), 1u);
    EXPECT_EQ(faces[0].emotion, -1);
}

TEST(FaceTracker, ReclassifiesAFaceThatMovedALot) {
    FaceTracker tracker(1, 100);
    cv::Mat image = noise_image();
    std::vector<Face> detections = {face_at(200, 150)};
    std::vector<Face> faces = tracker.step(image, &detections);
    set_emotion(faces, 2);
    tracker.commit(faces);

    detections = {face_at(205, 150)};  // barely moved: keep the emotion
    faces = tracker.step(image, &detections);
    ASSERT_EQ(faces.size(), 1u);
    EXPECT_EQ(faces[0].emotion, 2);

    detections = {face_at(240, 150)};  // 40% of the box away from where it was classified
    faces = tracker.step(image, &detections);
    ASSERT_EQ(faces.size(), 1u);
    EXPECT_EQ(faces[0].emotion, -1);
}

TEST(FaceTracker, GivesEachDetectionItsOwnTrack) {
    FaceTracker tracker(1, 100);
    cv::Mat image = noise_image();
    std::vector<Face> detections = {face_at(50, 50), face_at(400, 300)};
    std::vector<Face> faces = tracker.step(image, &detections);
    faces[0].emotion = 1;
    faces[1].emotion = 4;
    tracker.commit(faces);

    detections = {face_at(402, 300), face_at(52, 50)};  // same faces, reported in another order
    faces = tracker.step(image, &detections);
    ASSERT_EQ(faces.size(), 2u);
    EXPECT_EQ(faces[0].emotion, 4);
    EXPECT_EQ(faces[1].emotion, 1);
}
