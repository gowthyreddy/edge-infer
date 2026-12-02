# edge-infer

C++20 face + expression perception service for a low-cost classroom robot. It reads camera frames,
finds faces and classifies their expressions with ONNX Runtime, and streams results to any number of
subscribers over TCP. Built to learn systems programming and to measure where C++ helps and where it
doesn't.

## Architecture

```
camera/video -> decode -> preprocess (thread pool) -> inference -> output -> TCP server -> clients
                (1 thread)  N workers                 (1 thread +    (callback)  (1 epoll thread,
                                                      face helpers)               per-client queues)
        bounded queues between stages: block (backpressure) or drop-oldest (latest frame wins)
```

- Models: UltraFace RFB-320 (face detection) and FER+ (8 expressions), both from the ONNX Model Zoo,
  with INT8 copies made by `reference/quantize.py`.
- `BoundedQueue`, `ThreadPool` and the epoll server are written from scratch (no threading or
  networking libraries); ONNX Runtime and OpenCV do the inference and image work.

## Results at a glance

Every number below is measured and explained in its section. Hardware: Ryzen 7 8840HS under WSL2
(x86-64), and an AWS Graviton `t4g.small`, 2 vCPU (ARM64). The ARM64 machine is a cloud VM, not an
edge device. Latency is capture to result unless stated.

| Configuration | Throughput | p99 latency | Peak memory |
|---|---|---|---|
| Python baseline, FP32, 1 thread | 11.8 fps (max speed) | | 168 MB |
| C++ single thread, FP32 | 12.0 fps (max speed) | | 181 MB |
| C++ pipeline, FP32, 2 x 4 threads | 27.7 fps (max speed) | 100 ms at 30 fps | 187 MB |
| C++ pipeline, INT8, 2 x 4 threads | 64.1 fps (max speed) | 83 ms at 30 fps | 130 MB |
| C++ pipeline, FP32, ARM64 (2 vCPU) | 13.9 fps at 30 fps camera, 8.2 max | 279 ms at 30 fps | 176-188 MB |
| TCP server, 1000 clients, INT8 | all clients got every result | 89 ms end to end | 132 MB |

The first four rows were measured with ORT thread spinning on; turning it off (now the default)
cost ~2 ms of latency for 40-55% less CPU, see [ORT thread spinning](#ort-thread-spinning-off).

![Throughput and p99 latency against emotion threads, x86-64 and ARM64 on 2 cores](docs/thread-scaling.svg)

Regenerate with `python reference/make_chart.py`.

## Design decisions

- **Drop stale frames, don't queue them.** A robot needs the latest frame, not a backlog. Dropping
  in front of the slowest stage cut p99 latency from ~0.8 s to ~0.22 s.
- **Backpressure is the other option** (`--block`), used for benchmarks so nothing is skipped.
- **One shared ONNX Runtime session per model** (`Run` is thread-safe), with faces classified in
  parallel by a few helper threads: FER+ has a fixed batch size of 1.
- **Level-triggered epoll, one thread, bounded per-client queues:** simplest to get right;
  a slow client loses its own oldest results and nobody else's latency.
- **INT8 for the robot:** one INT8 thread beats four FP32 threads while using 0.6 cores.
- **Correctness first:** outputs are checked against a Python reference (golden tests), and the
  suite runs under ASan, UBSan and TSan in CI.

## Where C++ or threading did not help

- **C++ alone is only 2-10% faster than reasonable Python** (12.0 vs 11.8 fps): 91% of the time is
  inside ONNX Runtime either way. The 2x comes from the pipeline design.
- **A second preprocessing thread did nothing:** preprocessing takes ~0.5 ms.
- **Skipping the detector with a tracker gained at most ~12%** and lost 3-13% of faces; skipping
  classification is what saves time.
- **More emotion threads than cores did nothing** (4 threads on 2 cores, both machines).
- **ORT intra-op threads burned cores spinning** until spinning was turned off.
- **INT8 moved boxes** (mean IoU 0.82 with FP32) although labels did not change.

## Limitations

- **No ground-truth labels.** Accuracy means agreement with the FP32 Python reference, not
  correctness against human annotation. The test images are public OpenCV images; the "robot
  camera" copies are an approximation (brightness, noise, blur, JPEG), not real hardware.
- **Mostly single runs** on the x86 machine, which also ran the load generator; ARM64 numbers are
  the mean of 4 sweeps. INT8 and the Python baseline were not measured on ARM64.
- **The pipeline does not keep up with a 30 fps camera on 2 ARM cores** (~14 fps; the rest are
  dropped by design). Overlapping detection with emotion classification across frames is the
  obvious next step, not done.
- **Not done from the original plan:** the XNNPACK execution provider comparison and ONNX Runtime
  operator profiling (perf cannot look inside the stripped library). Frame skipping was tested on
  x86-64 only, on videos whose expressions never change (see "Skipping work between frames").
- The server uses one epoll thread: at 3000+ clients latency grows with the client count.

## Setup (Ubuntu 24.04 / WSL)

```bash
sudo apt install -y cmake ninja-build libopencv-dev libgtest-dev clang-format clang-tidy python3-venv
./models/download.sh
./data/download.sh

python3 -m venv .venv && .venv/bin/pip install -r reference/requirements.txt
.venv/bin/python reference/degrade.py    # robot-camera copies of the test images

cmake -B build -G Ninja && cmake --build build
ctest --test-dir build --output-on-failure
./build/infer_image path/to/face.jpg models
```

## Correctness: golden outputs

`reference/golden.py` runs the same models with the same pre/post-processing in Python and writes
`tests/golden/faces.txt`. The C++ test `Golden.MatchesPythonReference` checks every image against it:
same face count, boxes within 1 px, scores within 1e-3, same emotion label, probability within 1e-2,
and the same preprocessed input tensor (sum within 1e-4 relative).

Test images: 26 public images from OpenCV's test data (`opencv_extra`, pinned commit), from single
portraits to a class photo, plus one image with no face. Each also gets a **robot-camera copy**
(`reference/degrade.py`): 640x480, 0.6x brightness (dim classroom), Gaussian noise sigma 6, blur
sigma 0.8, JPEG quality 40. These settings approximate a cheap robot camera; they are not measured
from real hardware. 52 images, 163 faces in total.

Regenerate the golden file only when the pipeline is meant to change:
`.venv/bin/python reference/golden.py`

## Multithreaded pipeline

```
decode (1 thread) -> preprocess (thread pool) -> inference (1 thread) -> output (caller's thread)
```

- `BoundedQueue<T>` (mutex + two condition variables) connects the stages. When full it either
  blocks the producer (`Block`, backpressure) or drops the oldest item (`DropOldest`, latest frame wins).
- `ThreadPool`: fixed workers pulling `std::function` tasks from a `BoundedQueue`.
- The pool can finish frames out of order; inference skips any frame older than one it already
  processed, so results always come out in frame order.
- Shutdown runs in order: decode stops → pool drains and joins → inference drains → output drains.
  `stop()` can be called from any thread, including the result callback.

```bash
.venv/bin/python reference/make_video.py        # data/robot_camera.avi: 26 s at 30 fps, 640x480
./build/run_pipeline data/robot_camera.avi      # replay at 30 fps, drop-oldest
./build/run_pipeline data/robot_camera.avi --fps 0 --block   # as fast as possible, no drops
```

### First measurements

AMD Ryzen 7 8840HS (16 logical CPUs) under WSL2, ONNX Runtime 1.22.0, 1 intra-op thread, Release
build, the 780-frame robot-camera video replayed at 30 fps with drop-oldest. Single runs; proper
benchmarks (repeated runs, warm-up excluded) come later.

| Queue capacity | Preprocess threads | Processed / read | p50 latency | p99 latency |
|---|---|---|---|---|
| 2, dropping only at the pool's input | 2 | 252 / 300* | 33 ms | 789 ms |
| 2 | 1 | 584 / 780 | 76 ms | 258 ms |
| 2 | 2 | 577 / 780 | 80 ms | 261 ms |
| 1 | 1 | 569 / 780 | 49 ms | 222 ms |
| 1 (default) | 2 | 570 / 780 | 49 ms | 217 ms |

\* first 300 frames only.

What this showed:
- **Drop stale frames in front of the slowest stage.** The first version dropped frames only at
  the pool's input. Inference is the slowest stage, so already-preprocessed frames waited in the
  queue in front of it and p99 latency reached ~0.8 s. Applying the drop policy to that queue too
  cut p99 to ~0.26 s; a capacity of 1 cut it to ~0.22 s.
- **A second preprocessing thread did not help.** Preprocessing is not the bottleneck; inference is,
  especially on the 37-face class photo, where the emotion model runs once per face.
- The pipeline sustains ~22 processed frames/s against a 30 fps camera on this machine; the rest are
  dropped as stale, by design.

## Benchmarks

`run_pipeline` is also the benchmark harness. Per processed frame it records time spent working in
each stage (latency minus these is queue waiting), excludes the first 10 frames as warm-up
(`--warmup N`), and reports peak memory (max RSS) and CPU time for the whole process via `getrusage`.

Same machine and build as above, single runs:

| | 30 fps, drop-oldest | `--fps 0 --block` |
|---|---|---|
| Processed / read | 550 / 780 | 780 / 780 |
| Throughput | 21.2 frames/s | 11.5 frames/s |
| Latency p50 / p99 | 48 / 239 ms | 215 / 4923 ms |
| Preprocess p50 / p99 | 0.4 / 1.1 ms | 0.6 / 1.1 ms |
| Detect p50 / p99 | 10.7 / 19.8 ms | 10.4 / 18.0 ms |
| Emotion (all faces) p50 / p99 | 25.2 / 213 ms | 25.1 / 869 ms |
| Peak memory | 189 MB | 180 MB |
| CPU | 0.97 cores busy | 1.03 cores busy |

- **The emotion stage is the bottleneck**, not detection: FER+ runs once per face, serially, so
  its p99 tracks the 37-face class photo. Batching faces or classifying them in parallel is the
  obvious first optimization.
- **One core does almost all the work.** The inference thread runs both models in series; the
  other threads mostly wait.
- With `--block` nothing is dropped, so latency is just the backlog: ~6 frames in flight at up to
  ~0.9 s each. Throughput is lower because blocking keeps every slow class-photo frame, which
  drop-oldest skips.

### Profiling: perf and valgrind

```bash
cmake -B build-prof -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo -DCMAKE_CXX_FLAGS=-fno-omit-frame-pointer
cmake --build build-prof --target run_pipeline
perf record -e cpu-clock -F 499 --call-graph dwarf,65528 ./build-prof/run_pipeline data/robot_camera.avi --max-frames 400
perf script | ~/FlameGraph/stackcollapse-perf.pl --tid | ~/FlameGraph/flamegraph.pl > docs/flamegraph.svg
valgrind --leak-check=full ./build-prof/run_pipeline data/robot_camera.avi --fps 0 --block --max-frames 3
valgrind --tool=massif ./build-prof/run_pipeline data/robot_camera.avi --fps 0 --block --max-frames 3
```

perf 6.8 (Ubuntu's generic build on the WSL2 6.6 kernel), `cpu-clock` sampling because WSL2 exposes
no hardware counters. [Flamegraph](docs/flamegraph.svg), one tower per thread.

- **91% of CPU samples are inside ONNX Runtime, and 92% are on the inference thread.** Decode
  (FFmpeg) takes ~5%, and both preprocessing workers together ~2%. The pipeline is effectively
  single-threaded: one thread runs both models back to back.
- **perf can't look inside ONNX Runtime.** The NuGet `libonnxruntime.so` is stripped (3 exported
  symbols), so its frames show up as raw addresses, and DWARF unwinding through it fails even with
  a 64 KB stack copy. That means perf can't split detector from emotion time either; the harness's
  per-stage timers do that. Seeing which operators dominate needs ONNX Runtime's own profiler
  (`SessionOptions::EnableProfiling`).
- **memcheck: clean.** 0 errors; 0 bytes definitely, indirectly or possibly lost; 169 KB still
  reachable (library globals). Only 3 frames, because memcheck ran detect ~740× and the emotion
  model ~2,500× slower than native; a 30-frame run had not finished after 28 minutes. 3 frames
  still cover every code path: decode, pool, both models, queues and shutdown.
- **massif:** heap peaks at 135 MB while models load, then stays at ~120 MB. Of the steady-state
  heap, 64 MiB (exactly 2^26 bytes, so an ORT arena chunk rather than the 34 MB of FER+ weights)
  belongs to the emotion session and 8 MiB to the detector's first run. The other ~55 MB of the
  189 MB peak RSS is code and libraries (OpenCV, FFmpeg, ONNX Runtime), not heap. Shrinking or
  disabling ORT's CPU memory arena is a memory optimization to measure.

### Optimizing the emotion stage

FER+ runs once per face, and its input has a fixed batch size of 1, so faces can't be batched
without editing the model. Two ways to use more cores instead:

- **A. ONNX Runtime intra-op threads** (`--intra-threads`): ORT parallelizes inside each model
  run. Speeds up every face, including frames with only one face.
- **B. Faces in parallel** (`--emotion-threads`): a frame's faces are shared between the inference
  thread and a small pool of helpers through an atomic index, then joined with `std::latch`.
  `Session::Run` is thread-safe, so they share one session. Only helps frames with several faces.
  A test checks the parallel results equal the serial ones on the 37-face class photo.

Max speed, no drops (`--fps 0 --block`), every frame including the class photo counted; mean of
3 runs (1 for intra 4 + emotion 1):

| ORT intra-op | Emotion threads | Throughput | Emotion p50 / p99 | Cores busy |
|---|---|---|---|---|
| 1 | 1 (before) | 12.0 fps | 24 / 812 ms | 1.0 |
| 2 | 1 | 18.4 fps | 14 / 505 ms | |
| 4 | 1 | 25.3 fps | 10 / 340 ms | 5.6 |
| 1 | 2 | 17.0 fps | 25 / 468 ms | 1.6 |
| 1 | 4 | 21.8 fps | 25 / 278 ms | 2.3 |
| **2** | **4 (new default)** | **27.9 fps** | **13 / 240 ms** | **4.0** |

- B alone leaves p50 untouched (most frames have one face) but cuts the many-face tail most.
- A with 4 threads burns 5.6 cores for ~4 threads of work: ORT's pool spin-waits between runs.
  2 intra-op x 4 emotion threads is faster on every metric and uses fewer cores.
- Detection barely changes (~10 ms → ~9 ms); its share was already small.

At camera rate (30 fps, drop-oldest, the robot's real mode), 3 runs each:

| | Processed / read | Latency p50 / p99 | Emotion p50 / p99 | Cores busy |
|---|---|---|---|---|
| Before (1 x 1) | 583 / 780 | 43 / 211 ms | 24 / 190 ms | 1.0 |
| After (2 x 4) | 691 / 780 | 23 / 100 ms | 13 / 72 ms | 3.0 |

Latency halved at p50 and p99 for 3x the CPU. On a small robot CPU that trade may not be worth it;
both knobs stay configurable, and the ARM64 runs will decide the defaults there.

### ORT thread spinning: off

ONNX Runtime's intra-op worker threads spin-wait between runs by default, each burning a full
core (it's why 4 intra-op threads cost 5.6 cores above). On a 4-vCPU CI runner under TSan, two
spinning threads starved the pipeline's own threads: a frame overran its 250 ms slot and
`CameraRateWithFastPipelineDropsNothing` dropped it. Reproduced locally by pinning TSan to 2–4
cores (5 failures in 6 runs; 10 passes in 10 with spinning off). Sessions now set
`session.intra_op.allow_spinning = 0`. The tables above and below were measured with spinning on;
the cost of turning it off, mean of 2–3 runs:

| Models, threads | Spinning on | Spinning off |
|---|---|---|
| FP32 2 x 4, 30 fps | p50 23 / p99 100 ms, 3.0 cores | p50 25 / p99 102 ms, 1.9 cores |
| FP32 2 x 4, max speed | 27.9 fps, 4.0 cores | 26.7 fps, 3.1 cores |
| INT8 2 x 4, 30 fps | p50 13 / p99 83 ms, 2.5 cores | p50 15 / p99 89 ms, 1.15 cores |
| INT8 1 x 1, 30 fps (no ORT pool) | p50 15 / p99 94 ms, 0.6 cores | p50 16 / p99 94 ms, 0.65 cores |

About 2 ms of latency for 40–55% less CPU, and no starving the rest of the process on machines
with few cores. The right trade for a robot.

### FP32 vs INT8

`reference/quantize.py` makes INT8 copies of both models with ONNX Runtime's static quantization:
QDQ format, per-channel INT8 weights, INT8 activations. Both models are first converted to opset
13, which per-channel quantization needs (the zoo models are opset 8 and 9). Calibration uses the 26
original test images (for FER+, the face crops the FP32 detector finds in them).
`run_pipeline --int8` loads the `*-int8.onnx` files.

```bash
.venv/bin/python reference/quantize.py    # writes models/*-int8.onnx, prints the comparison below
./build/run_pipeline data/robot_camera.avi --int8
```

**Accuracy.** There are no ground-truth labels, so this is agreement with FP32, measured on the
26 robot-camera images (same scenes as calibration, different pixels):

| | FP32 vs INT8 |
|---|---|
| Model size | detector 1.3 → 0.5 MB, FER+ 35.0 → 8.8 MB |
| Faces | 83 FP32, 85 INT8; 82 of the 83 found by INT8 (IoU ≥ 0.5) |
| Box overlap with FP32 | mean IoU 0.82 |
| Detector score | mean diff 0.019, max 0.11 |
| Emotion label, FP32 boxes | 83 / 83 identical |
| Emotion label, end to end | 82 / 82 matched faces identical, probability diff mean 0.04 |

Speed and memory, mean of 3 runs. At max speed, no drops (`--fps 0 --block`):

| Models | Threads (intra-op x emotion) | Throughput | Detect p50 | Emotion p50 / p99 | Peak RSS | Cores |
|---|---|---|---|---|---|---|
| FP32 | 1 x 1 | 12.0 fps | 10.3 ms | 24.5 / 822 ms | 181 MB | 1.0 |
| INT8 | 1 x 1 | 34.0 fps | 8.3 ms | 6.9 / 229 ms | 128 MB | 1.1 |
| FP32 | 2 x 4 | 27.7 fps | 8.8 ms | 13.2 / 243 ms | 187 MB | 4.1 |
| INT8 | 2 x 4 | 64.1 fps | 7.9 ms | 3.9 / 62 ms | 130 MB | 3.9 |

At camera rate (30 fps, drop-oldest; latency and cores for INT8 are the mean of 2 runs, frame
counts from one run each):

| Models | Threads | Processed / read | Latency p50 / p99 | Cores |
|---|---|---|---|---|
| FP32 | 1 x 1 | 583 / 780 | 43 / 211 ms | 1.0 |
| FP32 | 2 x 4 | 691 / 780 | 23 / 100 ms | 3.0 |
| INT8 | 1 x 1 | 700 / 780 | 15 / 94 ms | 0.6 |
| INT8 | 2 x 4 | 764 / 780 | 13 / 83 ms | 2.5 |

- **INT8 on one thread beats FP32 on four.** It processes more frames at lower latency using 0.6
  cores instead of 3. For a robot with a small CPU, this matters more than the threading work.
- **The gain is almost all in FER+** (3.5x faster per face); the detector improves only ~1.2x.
  FER+ is dominated by large convolutions that INT8 kernels speed up; UltraFace is small.
- **Peak memory drops 30%** (181 → 128 MB), most of it from FER+'s weights shrinking 4x.
- **The cost is box precision.** Emotion labels didn't change on any face, but INT8 boxes move
  (mean IoU 0.82 with FP32) and the detector found 1 face fewer and 3 more. That matters if a
  tracker later relies on stable boxes; quantizing only FER+ and keeping the FP32 detector is the
  fallback, since the detector gains little from INT8 anyway.
- FP32 stays the default: the golden tests and CI use the zoo models, and the INT8 files are
  generated locally.

### Python baseline

`reference/baseline.py` is the same pipeline written the obvious way in Python: one loop that
decodes, detects and classifies each face, with the same models, ONNX Runtime version and
pre/post-processing as `golden.py`. It processes every frame, so it's compared with
`run_pipeline --fps 0 --block`. `golden.py`'s detector post-processing loops over all 4,420
anchors in Python (it mirrors the C++ line by line), which costs ~5 ms per frame; the baseline uses
a numpy version by default (same boxes and scores on all 52 test images), and `--naive` keeps the
loop.

```bash
.venv/bin/python reference/baseline.py data/robot_camera.avi [--int8] [--intra-threads N] [--naive]
```

Max speed, no drops, mean of 3 runs (1 run for the 2-thread rows). Threads are ORT intra-op x
emotion; Python has no emotion threads:

| | Threads | FP32 | INT8 | Peak RSS (FP32 / INT8) |
|---|---|---|---|---|
| Python, naive post-processing | 1 | 10.8 fps | | 168 MB |
| Python | 1 | 11.8 fps | 31.6 fps | 168 / 110 MB |
| C++ | 1 x 1 | 12.0 fps | 34.0 fps | 181 / 128 MB |
| Python | 2 | 17.6 fps | 40.1 fps | 168 / 112 MB |
| C++ | 2 x 1 | 18.4 fps | 44.3 fps | 128 MB (INT8) |
| C++ | 2 x 4 | 27.7 fps | 64.1 fps | 187 / 130 MB |

Per frame (FP32, 1 thread), Python and C++ spend the same time: preprocessing + detect 10.6 vs
10.7 ms, emotion 24.3 vs 24.4 ms. Both are the same ONNX Runtime calls.

- **C++ alone is only 2–10% faster than reasonable Python.** 91% of the time is inside ONNX
  Runtime, which is C++ either way. The C++ edge at equal ORT threads comes from running decode
  and preprocessing on other threads, overlapped with inference, not from faster per-frame code.
- **The 2x comes from the pipeline design, not the language.** The full C++ pipeline is 2.3x
  (FP32) and 2.0x (INT8) faster than single-threaded Python, through overlapping stages and
  classifying faces in parallel. ONNX Runtime releases the GIL, so a Python version with a thread
  pool for faces could likely close much of that gap too; not measured.
- **Naive Python is where the language shows:** one per-anchor loop cost as much as the whole
  detector's preprocessing and post-processing in C++.
- **Python used less memory** (168 vs 181 MB FP32, 110 vs 128 MB INT8). Not investigated; per-thread
  malloc arenas in the multithreaded C++ process are a likely suspect.

### Skipping work between frames

Faces barely move between consecutive frames, so running both models on every frame may be wasted
work. `FaceTracker` ([tracker.h](include/edge_infer/tracker.h)) tests two ways to skip:

- `--detect-every N`: run the detector on every Nth frame; in between, follow each face by
  template matching on a half-size grayscale copy of the frame (OpenCV `matchTemplate`, a 12 px
  search margin). The detector also runs whenever no face is tracked, so a newcomer is found at
  once. Tracking only shifts a box; it does not follow zoom.
- `--classify-every R`: a face goes to the emotion model when it is new, when R frames passed since
  its last classification, or when it moved or changed size by more than 25% of its box since
  then. Otherwise it keeps its last label.

Counts are in frames the pipeline processed, not camera frames. Defaults (1 and 1) skip nothing
and take the original code path.

```bash
.venv/bin/python reference/make_video.py --jitter     # data/robot_camera_jitter.avi
CPU_LIST=0,2 ./scripts/bench_skip.sh data/robot_camera.avi | tee skip.txt
```

**Method.** The reference is the every-frame run (`N = R = 1`, `--block`, no drops) on the same
video; `reference/compare_skip.py` matches its faces to the other run's faces frame by frame
(IoU >= 0.5). Recall is the share of reference faces found, precision the share of reported
faces that are in the reference, label agreement the share of matched faces with the same
emotion. Throughput is at max speed, cores busy and p99 latency at 30 fps with drop-oldest.
x86-64 as above, pinned to 2 physical cores, FP32, 1 preprocessing thread, 2 emotion threads,
1 ORT thread; single runs. Raw output: [docs/skip-drift.txt](docs/skip-drift.txt),
[docs/skip-jitter.txt](docs/skip-jitter.txt).

Two videos: `robot_camera.avi` (each image drifts 1 px per frame) and `robot_camera_jitter.avi`
(a wobble of up to ~6 px per frame plus zoom). Both are made of 26 still photos with a hard cut
every 30 frames.

| Detect every / classify every | Recall | Precision | Label agree | Max speed (fps) | Cores at 30 fps | p99 at 30 fps |
|---|---|---|---|---|---|---|
| **drift video** | | | | | | |
| 1 / 1 (reference) | 1.000 | 1.000 | 1.000 | 18.0 | 1.17 | 147 ms |
| 2 / 1 | 0.967 | 0.975 | 1.000 | 19.3 | 1.11 | 142 ms |
| 4 / 1 | 0.935 | 0.931 | 0.997 | 19.6 | 1.12 | 136 ms |
| 8 / 1 | 0.865 | 0.855 | 0.993 | 20.1 | 1.12 | 138 ms |
| 1 / 2 | 1.000 | 1.000 | 0.999 | 29.0 | 1.00 | 123 ms |
| 1 / 4 | 1.000 | 1.000 | 0.997 | 40.1 | 0.81 | 119 ms |
| 1 / 8 | 1.000 | 1.000 | 0.995 | 53.5 | 0.68 | 100 ms |
| 1 / 16 | 1.000 | 1.000 | 0.997 | 57.6 | 0.64 | 92 ms |
| 4 / 8 | 0.935 | 0.931 | 0.996 | 72.0 | 0.52 | 95 ms |
| **jitter video** | | | | | | |
| 1 / 1 (reference) | 1.000 | 1.000 | 1.000 | 17.8 | 1.19 | 149 ms |
| 2 / 1 | 0.934 | 0.931 | 0.995 | 16.4 | 1.12 | 138 ms |
| 4 / 1 | 0.901 | 0.895 | 0.993 | 18.9 | 1.11 | 160 ms |
| 8 / 1 | 0.889 | 0.862 | 0.991 | 18.0 | 1.12 | 157 ms |
| 1 / 2 | 1.000 | 1.000 | 0.994 | 24.2 | 1.00 | 140 ms |
| 1 / 4 | 1.000 | 1.000 | 0.993 | 28.1 | 0.87 | 146 ms |
| 1 / 8 | 1.000 | 1.000 | 0.990 | 30.7 | 0.84 | 142 ms |
| 1 / 16 | 1.000 | 1.000 | 0.993 | 31.5 | 0.80 | 149 ms |
| 4 / 8 | 0.901 | 0.895 | 0.989 | 37.6 | 0.70 | 135 ms |

(The 8 / 16 rows are in the raw files: 94.1 fps at 0.44 cores on the drift video, 39.7 fps at 0.70
cores on the jitter video, recall 0.865 and 0.889.)

- **Skipping the detector is not worth it here.** The detector takes ~10 ms per frame against
  ~25 ms for the emotion stage at p50, so running it every 8th frame gains at most ~12% throughput (18.0 to 20.1 fps) and on the jitter
  video nothing measurable, while recall falls to 0.87-0.89.
- **Skipping classification is the lever.** The emotion model is most of the per-frame cost, so
  `--classify-every 8` triples max-speed throughput on the drift video (18.0 to 53.5 fps), cuts
  cores busy at 30 fps from 1.17 to 0.68 and p99 from 147 to 100 ms. On the jitter video the gain
  is much smaller (30.7 fps, 0.84 cores): faces that move more than a quarter of their box are
  reclassified, so a moving face costs almost as much as before.
- **The accuracy numbers are optimistic for expressions and pessimistic for detection.**
  - Both videos are still photos, so a face's expression never changes within a scene. Label
    agreement of 99-100% therefore does not show that skipping 7 of 8 classifications is safe for
    real faces; it only shows that stale labels are fine when nothing changes. A real test needs
    video of changing expressions with labels, which I do not have.
  - The reference detector is itself unstable: it finds borderline faces in one frame and not in
    the next. The every-frame run agrees with its own previous frame on only 93.8% of faces
    (recall) and 94.1% (precision), so part of the recall loss above is the reference flickering,
    not tracking mistakes. I did not separate the two causes further.
  - Recall is lowest at the first frame of each scene (0.76 with N = 8): a hard cut leaves some
    tracks matching by accident until the next detection.
- Not measured: ARM64 (the emotion stage is a larger share there, 58 of 74 ms per frame, so
  classification skipping should gain more, but that is a guess), INT8 models, and any change to
  how often a face is classified when it is stationary but changing expression.
- **Defaults stay at 1 / 1.** If this were used on the robot, `--classify-every 4` (a label at
  most 4 processed frames old, ~0.13 s at 30 fps if none are dropped) is the setting I would try first, and only after checking it on video
  with real expression changes.

### Sanitizers

All tests run clean under ASan + UBSan and TSan, locally and in CI:

```bash
cmake -B build-address -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo -DSANITIZE=address,undefined
cmake -B build-thread  -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo -DSANITIZE=thread
# TSan needs ASLR off on newer kernels, also while building (gtest test discovery runs the binary)
setarch $(uname -m) -R cmake --build build-thread
setarch $(uname -m) -R ctest --test-dir build-thread
```

- ASan found a leak when opening a missing video: OpenCV's default backend probes for USB cameras
  through libgphoto2, which leaks. Fixed by opening videos with the FFmpeg backend explicitly.
- TSan reports inside Intel TBB (OpenCV's thread pool), GDAL and ONNX Runtime's own intra-op thread
  pool are false positives, since those libraries aren't built with TSan. `tests/tsan.supp`
  suppresses only those three libraries; our own code, including the parallel emotion workers, is
  fully checked.

## Network front end

The robot's behavior logic doesn't run inside this process: it connects over TCP and subscribes
to results. `serve` runs the pipeline and pushes every result to all subscribers.

```bash
./build/serve data/robot_camera.avi --port 7000 [--int8] [--bind 127.0.0.1]
```

### Protocol

Every message is a `u32` little-endian payload length followed by the payload; byte 0 of the
payload is the type ([protocol.h](include/edge_infer/protocol.h)):

```
Subscribe  client -> server   [1]
Result     server -> client   [2] [u32 frame_id] [i64 captured_ns] [u16 num_faces]
                              num_faces x ([f32 x y w h] [f32 score] [i8 emotion] [f32 prob])
```

- Fields are written byte by byte in a fixed order, not by copying structs, so there is no
  padding and the bytes are the same on x86-64 and ARM64.
- `FrameReader` turns the byte stream back into messages. TCP can split a read anywhere, including
  inside the length prefix, so it keeps the leftover bytes until the rest arrive. A length of 0 or
  over 2 MiB marks the stream bad and the server closes that client: the length comes from the
  network, so it isn't trusted to size a buffer.
- `captured_ns` is the steady clock (`CLOCK_MONOTONIC`), so capture → client latency can be
  measured by any client on the same machine.

### Server

```
pipeline output thread --publish()--> inbox (mutex) + eventfd --> epoll thread --> per-client queues --> sockets
```

- **One thread, one `epoll` loop, non-blocking sockets.** Results are small and sending is cheap,
  so one thread is enough; inference is the expensive part and stays in the pipeline.
- **Level-triggered, not edge-triggered.** Edge-triggered saves some wakeups but every handler
  must drain its socket to `EAGAIN`, or the connection hangs. Level-triggered is harder to get
  wrong. `EPOLLOUT` is registered only while a client has unsent data; otherwise it would fire
  on every loop.
- **`publish()` never blocks.** It encodes once and hands the shared bytes to the loop through a
  small inbox, then wakes it with an `eventfd`. The pipeline's output thread never touches a socket.
- **Slow clients lose their oldest results, not everyone's latency.** Each client has its own
  queue (64 results); when it is full, the oldest unsent result is dropped, as in the frame
  queues. A result that is partly sent is never dropped, since that would corrupt the stream.
- **One `sendmsg` per client per pass, with partial writes:** everything queued for a client goes
  out in one call (one `iovec` per result), so a client that fell behind costs one system call,
  not one per result. The kernel may take only part of it, ending anywhere, even mid-result; the
  client keeps an offset into the front result and continues on the next `EPOLLOUT`.
- **Epoll events carry a connection id, not the fd.** If a client is closed earlier in the same
  batch of events, the kernel can hand its fd number to a new connection; a stale event for the
  old fd must not reach the new one.
- `TCP_NODELAY` on every client (results are small; Nagle would delay them), `MSG_NOSIGNAL` on
  sends (a vanished client returns `EPIPE` instead of killing the process with `SIGPIPE`), and a
  loopback-only bind by default.

### Timeouts and shutdown

Two timeouts, both without adding anything to the protocol:

- **Subscribe timeout (5 s):** a client that connects but never sends `Subscribe` is closed, so
  idle connections can't pile up.
- **Write-stall timeout (5 s):** a subscriber with unsent results whose socket hasn't accepted a
  single byte in 5 s is closed. This is how the server notices a peer that vanished without
  closing the connection (cable pulled, crashed host): no FIN ever arrives, but results arrive ~30
  times a second, so a live subscriber always makes progress. A client that reads slowly but
  steadily is not affected.
- `epoll_wait` wakes at least every 250 ms and sweeps all clients for expired deadlines. That is
  O(clients) per tick; a timer heap keyed by deadline is the upgrade if this ever serves thousands.

**Graceful shutdown.** `serve` stops on SIGTERM or SIGINT (Ctrl-C):

1. Both signals are blocked at the start of `main`, before any thread exists, so every thread
   (including ONNX Runtime's) inherits the mask. One thread waits for them with `sigtimedwait`.
   No signal handler: a handler may only call async-signal-safe functions, while this thread can
   call anything.
2. The first signal stops only the pipeline. It drains in order (decode, preprocessing, inference),
   and the results of frames already in flight are still published.
3. Then the server stops: it closes the listening socket, keeps sending what is queued for up to
   1 s, and closes every client. Clients see EOF after the last complete message.
4. A second signal exits immediately (`_Exit(1)`), for when shutdown hangs.

Checked end to end: SIGTERM and SIGINT both exit with code 0 after printing the summary, and a
subscriber receives valid results and then a clean EOF. Two SIGTERMs sent back to back count as
one: Linux merges a pending standard signal with a repeat of itself. The forced exit on a real
second signal is not exercised: shutdown takes ~170 ms here, too short to hit by hand.

Tests ([test_server.cpp](tests/test_server.cpp)): messages fed one byte at a time and in arbitrary
chunks, malformed lengths and payloads, 50 subscribers receiving every result in order, a client
with a 4 KB receive buffer that stops reading while 2,000 results of ~5 KB each are published
(the other client gets the latest result, `publish()` doesn't wait, and the slow client's stream
is still valid with every send partial), a client sending a 4 GB length prefix, disconnects, both
timeouts (and that a slow-but-reading client is kept), and shutdown delivering 10 MB of queued
results after `stop()`. That last test needs more data than loopback socket buffers hold (~4 MB):
with less, the kernel had buffered everything and the test passed even with the drain disabled.

### Load test

`loadgen` opens N subscriber connections on one epoll thread (a thread per client would compete
with the server for CPU), timestamps every result it receives, and reports capture → client
latency over all of them, plus results and frame-id gaps per client. `serve --wait-subscribers N`
starts the video only once all N are subscribed, so every client sees the same run.

```bash
./build/serve data/robot_camera.avi --int8 --wait-subscribers 1000 &
./build/loadgen --clients 1000
```

Same machine as above (server, pipeline and load generator share its 16 logical CPUs), INT8 models,
2 x 4 threads, the 26 s video at 30 fps; one run per row. "Pipeline" is capture → `publish()`
inside `serve`, so the difference to the client column is what the network path adds.

| Clients | Results per client | Capture → client p50 / p99 | Pipeline p50 / p99 | `serve` CPU | `serve` max RSS |
|---|---|---|---|---|---|
| 1 | 764 | 13.7 / 85.0 ms | 13.3 / 84.7 ms | 226% | 130 MB |
| 10 | 764 | 14.0 / 76.3 ms | 13.6 / 74.7 ms | 226% | 129 MB |
| 100 | 766 | 14.5 / 83.1 ms | 13.5 / 80.7 ms | 232% | 130 MB |
| 500 | 765 | 16.7 / 84.9 ms | 12.7 / 77.2 ms | 243% | 130 MB |
| 1000 | 765 | 19.9 / 88.7 ms | 12.7 / 77.6 ms | 258% | 132 MB |
| 2000 | 766 | 26.8 / 110.8 ms | 12.8 / 82.3 ms | 290% | 132 MB |
| 3000 | 766 | 57.4 / 176.8 ms | 13.6 / 84.7 ms | 318% | 133 MB |
| 5000 | 766 | 86.6 / 283.0 ms | 13.9 / 85.2 ms | 316% | 136 MB |

- **Every client received every result the pipeline produced, at every size, and the server
  dropped nothing.** The ~15 frame-id gaps per client are the pipeline's own drop-oldest skips,
  identical for all clients.
- **The network path adds ~0.4 ms at p50 with few clients, ~7 ms at 1000, ~14 ms at 2000:** one
  `sendmsg` per client per frame at ~16 µs each, so the last client is reached ~16 µs x N after
  the first. Spreading clients over several epoll threads would cut that.
- **Fan-out is cheap in CPU and memory:** ~30% of a core above the pipeline at 1000 clients
  (30,000 sends/s), and memory barely grows, since a result is encoded once and shared by every
  client's queue.
- From 3000 clients the single-threaded load generator is itself at ~90% CPU, so those rows
  partly measure the client.

**Debugging session:** the first version of this table had 2000 clients at **1219 ms p50, 2513 ms
p99**, with nothing dropped. `ss`, `top -H` with named threads, `/proc` CPU times and `strace`
traced it to the server sending each queued result with its own `send()`: the further behind the
loop fell, the more system calls each pass cost. Sending a client's whole queue with one
`sendmsg` fixed it (27 ms p50). Full write-up:
[docs/debugging-2000-clients.md](docs/debugging-2000-clients.md).

## ARM64

The same code builds natively on ARM64: CI runs the full test suite on `ubuntu-24.04-arm` as well as
x86-64, the CMake file picks the arm64 ONNX Runtime library, and `cmake/aarch64-linux-gnu.cmake`
is a cross-compile toolchain file (it needs an arm64 OpenCV). The `Dockerfile` builds a
multi-arch image of the TCP server (`docker buildx build --platform linux/amd64,linux/arm64 .`);
CI builds it on both architectures and checks that every shared library resolves.

### Benchmarks: x86-64 vs ARM64

FP32 models, the 780-frame robot-camera video, 1 ORT intra-op thread, `scripts/bench_*.sh`.
Raw output: [docs/bench-x86.txt](docs/bench-x86.txt), `docs/bench-arm64*.txt` (4 sweeps).

- **ARM64:** AWS Graviton `t4g.small`, 2 vCPU, 1.8 GiB RAM, in a container limited with
  `--cpus 2 --memory 2g` (the host has only 1.8 GiB, so the memory limit never applied).
- **x86-64:** the Ryzen 7 8840HS from the sections above, native under WSL2, pinned to two
  different physical cores with `taskset`, no memory limit.
- x86-64 is a single run; ARM64 is the mean (min-max) of 4 identical sweeps, which varied by under
  0.5 frames/s and 25 ms p99. The two machines differ in CPU, OS and
  container overhead, so this is not a controlled architecture comparison.

| Emotion threads | x86-64, 30 fps: frames/s, p99 | ARM64, 30 fps: frames/s, p99 | x86-64, max speed: frames/s | ARM64, max speed: frames/s |
|---|---|---|---|---|
| 1 | 22.8, 209 ms | 13.2 (12.7-13.5), 446 (440-452) ms | 12.1 | 5.3 (5.3-5.4) |
| 2 | 23.6, 145 ms | 13.9 (13.6-14.1), 279 (271-288) ms | 17.2 | 8.2 (8.1-8.3) |
| 4 | 24.3, 148 ms | 13.9 (13.8-14.1), 277 (264-283) ms | 16.6 | 8.3 (8.3-8.3) |

Peak memory is 176-195 MB on both. "Max speed" is `--fps 0 --block`: nothing is dropped, so its
latency is just backlog (p99 2.7 s on x86-64, 5.7 s on ARM64 with 2 threads).

- **ARM64 reaches about 14 frames/s against a 30 fps camera** and drops the rest by design; p50
  latency is ~80 ms. The x86-64 run is ~1.7x faster at 30 fps (23.6 vs 13.9) and ~2.1x at max speed (17.2 vs 8.2).
- **A second emotion thread helps, mostly in the tail; more than the 2 cores can use does
  nothing.** The p50 emotion time (58 ms on ARM64) is the same for 1, 2 and 4 threads, because
  most frames have few faces.
- **The ceiling is serial work per frame.** Detect (16 ms) plus emotion (58 ms) is ~74 ms, i.e.
  ~13.5 frames/s, which matches the measured rate. At 30 fps the process uses only 1.2 of 2 cores,
  so overlapping detection of frame N+1 with emotion of frame N is the obvious next optimization.
  Not done, and INT8 was not measured on ARM64.

## Models

[UltraFace RFB-320](https://github.com/onnx/models/tree/main/validated/vision/body_analysis/ultraface)
and [FER+](https://github.com/onnx/models/tree/main/validated/vision/body_analysis/emotion_ferplus) from the ONNX Model Zoo.
ONNX Runtime 1.22.0 (C++ from the NuGet package, Python from PyPI).
