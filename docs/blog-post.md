# What C++ did and didn't buy me in a face-and-expression pipeline

I built a C++20 service for a classroom robot: it reads camera frames, finds faces, classifies
their expressions with ONNX Runtime, and streams results to subscribers over TCP. The point was
less the robot than the measurements: where does C++ help, and where doesn't it?

## The pipeline

Decode, preprocess, inference and output run as separate stages joined by bounded queues. A queue
can block the producer (backpressure) or drop its oldest item, and for a robot the second is right:
it wants the newest frame, not a backlog. My first version dropped frames only at the start of the
pipeline, and p99 latency reached 0.8 s because already-processed frames queued up in front of the
slowest stage. Dropping there too brought it to 0.22 s. The queue and thread pool are my own code.

## Is it correct?

Before optimizing anything I wrote a Python version of the same pipeline and generated golden
outputs from it. A C++ test checks boxes within 1 px, scores within 1e-3 and identical emotion
labels on 52 images. Everything also runs under ASan, UBSan and TSan in CI. Those found real
problems: a leak in OpenCV's camera probing, and a TSan failure that turned out to be ONNX Runtime's
worker threads spin-waiting and starving my own threads.

## Where C++ did not help

On one thread, C++ ran at 12.0 fps against 11.8 for the obvious Python version. About 91% of the
time is inside ONNX Runtime, which is C++ either way. The roughly 2x speedup came from overlapping
stages and classifying faces in parallel, not from the language. Extra preprocessing threads did
nothing (preprocessing takes half a millisecond), and neither did more emotion threads than cores.

## What did help

Quantizing both models to INT8: one INT8 thread (34 fps at max speed, 0.6 cores at camera rate)
beat four FP32 threads, and peak memory dropped 30%. The cost is box precision, with a mean IoU of
0.82 against FP32, though the emotion labels did not change on any face.

## On ARM64

The same code builds natively on ARM64 and in a multi-arch Docker image. On a 2-vCPU Graviton cloud
VM (not an edge device) it ran 13.9 fps against a 30 fps camera, with 279 ms p99, using about
180 MB. The x86-64 machine is about 1.7x faster at camera rate with two cores pinned. Per frame,
detection plus emotion costs about 74 ms serially, which is exactly the ~13.5 fps ceiling, so
overlapping the two stages across frames is the next thing to try.

## The network front end

An epoll server with a length-prefixed protocol, one thread, and a bounded queue per client, so a
slow client loses its own old results and nobody else's latency. With 1,000 subscribers it added
about 7 ms at p50. At 2,000 clients my first version took 1.2 s at p50; `top -H`, `/proc` CPU times and
`strace` showed it making one `send()` per queued result per client, and one `sendmsg` per client
per pass fixed it (27 ms).

## What I'd say honestly

There are no ground-truth labels, so accuracy means agreement with my Python reference. Most x86
numbers are single runs. I did not get to frame skipping with a tracker or the XNNPACK comparison.

Code and all the tables: <repo link>.
