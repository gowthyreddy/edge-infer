"""INT8 versions of both models, and how far their outputs drift from FP32.

Static quantization (QDQ, per-channel weights, INT8 activations): both models are CNNs, where
dynamic quantization helps little. Calibration uses the 26 original test images (face crops
from the FP32 detector for the emotion model). Accuracy is measured on the 26 robot-camera
copies: same scenes, different pixels. There are no ground-truth labels, so "accuracy" here is
agreement with FP32.

Usage: python reference/quantize.py   (writes models/*-int8.onnx, prints the comparison)
"""

import os
import tempfile

import cv2
import numpy as np
import onnx
from onnx import version_converter
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process

from golden import classify, detect, iou, make_session, preprocess_ferplus, preprocess_ultraface

ROOT = os.path.join(os.path.dirname(__file__), "..")
IMAGES = os.path.join(ROOT, "data", "images")
MODELS = os.path.join(ROOT, "models")
DET, EMO = "version-RFB-320", "emotion-ferplus-8"


class Reader(CalibrationDataReader):
    def __init__(self, input_name, tensors):
        self.it = iter([{input_name: t} for t in tensors])

    def get_next(self):
        return next(self.it, None)


def quantize(name, tensors):
    src, dst = os.path.join(MODELS, name + ".onnx"), os.path.join(MODELS, name + "-int8.onnx")
    with tempfile.TemporaryDirectory() as tmp:
        prepped = os.path.join(tmp, "prepped.onnx")
        # per-channel QDQ needs opset 13; both zoo models are older (UltraFace 9, FER+ 8)
        onnx.save(version_converter.convert_version(onnx.load(src), 13), prepped)
        quant_pre_process(prepped, prepped)  # shape inference + graph cleanup, recommended first
        input_name = make_session(prepped).get_inputs()[0].name
        quantize_static(prepped, dst, Reader(input_name, tensors), quant_format=QuantFormat.QDQ,
                        per_channel=True, activation_type=QuantType.QInt8,
                        weight_type=QuantType.QInt8)
    print(f"{dst}: {os.path.getsize(src) / 1e6:.1f} MB -> {os.path.getsize(dst) / 1e6:.1f} MB")


def crops(bgr, faces):
    for f in faces:
        x, y, w, h = (int(np.rint(v)) for v in f["box"])
        x1, y1 = max(x, 0), max(y, 0)
        x2, y2 = min(x + w, bgr.shape[1]), min(y + h, bgr.shape[0])
        if x2 > x1 and y2 > y1:
            yield preprocess_ferplus(cv2.cvtColor(bgr[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY))


def run(detector, classifier, bgr):
    faces, _ = detect(detector, bgr)
    for f in faces:
        classify(classifier, bgr, f)
    return faces


def main():
    names = sorted(os.listdir(IMAGES))
    originals = [n for n in names if not n.startswith("robot_")]
    robot = [n for n in names if n.startswith("robot_")]
    load = lambda n: cv2.imread(os.path.join(IMAGES, n), cv2.IMREAD_COLOR)

    det32 = make_session(os.path.join(MODELS, DET + ".onnx"))
    emo32 = make_session(os.path.join(MODELS, EMO + ".onnx"))
    calib = [load(n) for n in originals]
    quantize(DET, [preprocess_ultraface(b) for b in calib])
    quantize(EMO, [c for b in calib for c in crops(b, detect(det32, b)[0])])

    det8 = make_session(os.path.join(MODELS, DET + "-int8.onnx"))
    emo8 = make_session(os.path.join(MODELS, EMO + "-int8.onnx"))

    # FP32 vs INT8, per model and end to end, on the robot-camera images
    n32 = matched = same_emotion = n8 = 0
    box_iou, score_diff, prob_diff = [], [], []
    emo_only_same = emo_only_n = 0
    for n in robot:
        bgr = load(n)
        f32 = run(det32, emo32, bgr)
        f8 = run(det8, emo8, bgr)
        n32 += len(f32)
        n8 += len(f8)
        # emotion model alone: INT8 classifier on the FP32 detector's boxes
        for f in f32:
            g = dict(f)
            classify(emo8, bgr, g)
            emo_only_n += 1
            emo_only_same += g["emotion"] == f["emotion"]
        # end to end: match each FP32 face to the best-overlapping INT8 face
        for f in f32:
            best = max(f8, key=lambda g: iou(f["box"], g["box"]), default=None)
            if best is None or iou(f["box"], best["box"]) < 0.5:
                continue
            matched += 1
            box_iou.append(iou(f["box"], best["box"]))
            score_diff.append(abs(f["score"] - best["score"]))
            same_emotion += best["emotion"] == f["emotion"]
            prob_diff.append(abs(f["prob"] - best["prob"]))

    print(f"robot-camera images: {len(robot)}, FP32 faces: {n32}, INT8 faces: {n8}")
    print(f"detector: {matched}/{n32} FP32 faces found by INT8 (IoU >= 0.5), "
          f"mean IoU {np.mean(box_iou):.3f}, score diff mean {np.mean(score_diff):.4f} "
          f"max {np.max(score_diff):.4f}")
    print(f"emotion model alone (FP32 boxes): same label {emo_only_same}/{emo_only_n} "
          f"({100 * emo_only_same / emo_only_n:.1f}%)")
    print(f"end to end (matched faces): same label {same_emotion}/{matched} "
          f"({100 * same_emotion / matched:.1f}%), prob diff mean {np.mean(prob_diff):.3f}")


if __name__ == "__main__":
    main()
