"""Compares a run_pipeline --print dump against an every-frame dump of the same video.

The every-frame run (detect and classify every frame) is the reference. For each frame in both
dumps, reference faces are matched one-to-one to faces of the other run by IoU >= 0.5.
Reports the share of reference faces found (recall), the share of faces that are real
(precision), mean IoU of matches, and how often a matched face has the same emotion label.

Usage: python reference/compare_skip.py reference_dump.txt other_dump.txt
"""
import re
import sys

FACE = re.compile(r"\[(\S+) [\d.]+ @ ([\d.-]+),([\d.-]+),([\d.-]+),([\d.-]+)\]")


def load(path):
    """{frame_id: [(label, (x, y, w, h)), ...]}"""
    frames = {}
    for line in open(path, encoding="utf-8"):
        m = re.match(r"frame (\d+):", line)
        if m:
            frames[int(m.group(1))] = [
                (f[0], tuple(map(float, f[1:]))) for f in FACE.findall(line)
            ]
    return frames


def iou(a, b):
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    w = min(ax2, bx2) - max(a[0], b[0])
    h = min(ay2, by2) - max(a[1], b[1])
    inter = max(w, 0) * max(h, 0)
    return inter / (a[2] * a[3] + b[2] * b[3] - inter)


def compare(ref, other):
    n_ref = n_other = n_match = n_same_label = 0
    iou_sum = 0.0
    for frame_id, ref_faces in ref.items():
        if frame_id not in other:
            continue  # the other run dropped this frame; only shared frames count
        other_faces = other[frame_id]
        n_ref += len(ref_faces)
        n_other += len(other_faces)
        used = set()
        for label, box in ref_faces:
            best, best_iou = None, 0.5
            for j, (_, other_box) in enumerate(other_faces):
                v = iou(box, other_box)
                if j not in used and v >= best_iou:
                    best, best_iou = j, v
            if best is not None:
                used.add(best)
                n_match += 1
                iou_sum += best_iou
                n_same_label += other_faces[best][0] == label
    return {
        "recall": n_match / n_ref,
        "precision": n_match / n_other if n_other else 1.0,
        "mean_iou": iou_sum / n_match if n_match else 0.0,
        "label_agree": n_same_label / n_match if n_match else 0.0,
        "faces_ref": n_ref,
    }


if __name__ == "__main__":
    r = compare(load(sys.argv[1]), load(sys.argv[2]))
    print(" ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in r.items()))
