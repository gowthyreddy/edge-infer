# Resume bullets (every number is in the README with its hardware)

- Built a multithreaded C++20 face and expression inference pipeline (ONNX Runtime, OpenCV) with
  bounded queues and backpressure; reached 27.7 FPS (FP32) and 64.1 FPS (INT8) at max speed on
  x86-64, 2.3x and 2.0x a Python baseline, and 13.9 FPS at 279 ms p99 on a 2-vCPU ARM64 cloud VM;
  INT8 cut peak memory by 30%.
- Added an epoll-based TCP inference server with a length-prefixed protocol, serving 1,000
  concurrent clients at 89 ms p99 end to end; traced a 1.2 s p50 stall at 2,000 clients to
  per-result send() calls and fixed it (27 ms); CI runs ASan, UBSan, TSan and x86-64/ARM64 builds.

Placement: first project, in a new "Systems" section above the Python ML and data projects.
Keep "ARM64 cloud VM"; never call it an edge device.
