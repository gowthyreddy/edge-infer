"""Python baseline: the same pipeline as run_pipeline, written the obvious way.

One loop: decode -> preprocess + detect -> classify each face. Same models, same pre/post-
processing (from golden.py), ONNX Runtime with 1 intra-op thread unless --intra-threads is
given. Every frame is processed (no drops), so compare with run_pipeline --fps 0 --block.

Usage: python reference/baseline.py data/robot_camera.avi [--naive] [--int8] [--intra-threads N] [--warmup N]
"""

import argparse
import os
import resource
import time

import cv2
import numpy as np
import onnxruntime as ort

from golden import NMS_THRESHOLD, SCORE_THRESHOLD, classify, detect, nms, preprocess_ultraface

ROOT = os.path.join(os.path.dirname(__file__), "..")


def detect_vectorized(session, bgr):
    """golden.detect with the per-anchor Python loop replaced by numpy: same boxes, ~5 ms faster.
    golden.py keeps the loop because it mirrors the C++ line by line."""
    scores, boxes = session.run(["scores", "boxes"],
                                {session.get_inputs()[0].name: preprocess_ultraface(bgr)})
    keep = scores[0, :, 1] >= SCORE_THRESHOLD
    rows, cols = bgr.shape[:2]
    b = boxes[0][keep] * np.array([cols, rows, cols, rows], dtype=np.float32)
    faces = [{"box": (min(x1, x2), min(y1, y2), abs(x2 - x1), abs(y2 - y1)), "score": float(s)}
             for (x1, y1, x2, y2), s in zip(b, scores[0, keep, 1])]
    return nms(faces, NMS_THRESHOLD), None


def session(path, threads):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    return ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])


def pct(values, p):
    # same nearest-rank rule as run_pipeline's percentile()
    v = sorted(values)
    return v[int(p / 100 * (len(v) - 1) + 0.5)] if v else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--int8", action="store_true")
    ap.add_argument("--intra-threads", type=int, default=1)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--naive", action="store_true", help="golden.py's per-anchor loop")
    args = ap.parse_args()
    run_detect = detect if args.naive else detect_vectorized

    suffix = "-int8" if args.int8 else ""
    models = os.path.join(ROOT, "models")
    detector = session(os.path.join(models, f"version-RFB-320{suffix}.onnx"), args.intra_threads)
    classifier = session(os.path.join(models, f"emotion-ferplus-8{suffix}.onnx"), args.intra_threads)
    cv2.setNumThreads(1)  # same as the C++ pipeline

    video = cv2.VideoCapture(args.video, cv2.CAP_FFMPEG)
    if not video.isOpened():
        raise SystemExit(f"cannot open video: {args.video}")

    frames, total_ms, detect_ms, emotion_ms = 0, [], [], []
    start = time.perf_counter()
    while True:
        t0 = time.perf_counter()
        ok, bgr = video.read()
        if not ok:
            break
        t1 = time.perf_counter()
        faces, _ = run_detect(detector, bgr)  # includes preprocessing
        t2 = time.perf_counter()
        for f in faces:
            classify(classifier, bgr, f)
        t3 = time.perf_counter()
        frames += 1
        total_ms.append((t3 - t0) * 1000)
        detect_ms.append((t2 - t1) * 1000)
        emotion_ms.append((t3 - t2) * 1000)
    seconds = time.perf_counter() - start

    w = args.warmup
    usage = resource.getrusage(resource.RUSAGE_SELF)
    cpu = usage.ru_utime + usage.ru_stime
    print(f"models: {'int8' if args.int8 else 'fp32'}, ORT intra-op threads: {args.intra_threads}, "
          f"postprocess: {'naive loop' if args.naive else 'numpy'}")
    print(f"frames: {frames}, throughput: {frames / seconds:.1f} frames/s over {seconds:.2f} s")
    print(f"per frame, first {w} excluded as warm-up ({max(frames - w, 0)} measured):")
    for name, v in [("frame", total_ms), ("detect", detect_ms), ("emotion", emotion_ms)]:
        print(f"  {name:<12} p50 {pct(v[w:], 50):7.2f} ms   p99 {pct(v[w:], 99):7.2f} ms")
    print(f"peak memory (max RSS): {usage.ru_maxrss / 1024:.1f} MB")
    print(f"CPU: {cpu:.2f} s user+sys = {cpu / seconds:.2f} cores busy on average")


if __name__ == "__main__":
    main()
