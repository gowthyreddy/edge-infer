# Debugging: 2000 subscribers, 1.2 s of latency, nothing dropped

The load test (`serve --int8` at 30 fps, `loadgen --clients N`, same machine: Ryzen 7 8840HS,
16 logical CPUs, WSL2, kernel 6.6) was clean up to 1000 clients. At 2000:

```
results per client: min 765, max 765; frame-id gaps per client: 15.0
capture -> client latency: p50 1218.90 ms, p99 2513.47 ms, max 2964.62 ms
frames processed: 765, clients at the end: 2000, results dropped for slow clients: 0
pipeline latency (capture -> publish): p50 13.76 ms, p99 74.88 ms
```

Every result arrived and the server dropped nothing, but over a second late. The pipeline was as
fast as ever (14 ms p50), so the time was spent between `publish()` and the client's `recv()`.

## 1. Where is the backlog? `ss`

Results that are late but not lost are sitting in some queue. There are three candidates: the
server's per-client queues (user space), the server sockets' send buffers, and the client
sockets' receive buffers (both in the kernel). `ss` shows the kernel ones, so I summed Send-Q over
the server's sockets and Recv-Q over the client's, 8 s and 18 s into the run:

```bash
ss -tnH state established '( sport = :7400 )'   # server side: Send-Q = written, not yet acked
ss -tnH state established '( dport = :7400 )'   # client side: Recv-Q = arrived, not yet read
```

```
t=~8s   server sockets: 2000, Send-Q total 0 KB, non-empty 2, max 144 B
        client sockets: 2000, Recv-Q total 0 KB, non-empty 0, max 0 B
t=~18s  server sockets: 2000, Send-Q total 0 KB, non-empty 2, max 88 B
        client sockets: 2000, Recv-Q total 0 KB, non-empty 1, max 144 B
```

Both kernel sides were empty. The load generator was keeping up, and whatever the server sent
went straight through. So the backlog was in the server's own per-client queues, which `ss` can't
see. Those hold 64 results, 2.1 s at 30 fps, which matches latencies of 1.2–2.9 s with no drops:
the queues were nearly full but never overflowed.

## 2. Which thread? `top -H`, then name the threads

`top -H` showed one thread of `serve` at 99.9%, but every thread was called `serve`. I added
`pthread_setname_np` names (`decode`, `inference`, `preprocess`, `emotion`, `server`, `signals`)
and ran it again:

```
99.9% serve      <- ONNX Runtime intra-op worker (unnamed, created inside ORT)
99.9% serve      <- the other session's ORT worker
99.9% server     <- the epoll thread
60.0% loadgen
50.0% inference
30.0% emotion (x3)
```

The epoll thread was saturated. (The two ORT workers spin-wait for work; that costs cores but is
not this problem. See "Side finding" below.)

## 3. User code or kernel? `/proc/<pid>/task/<tid>/stat`

Fields 14 and 15 are the thread's user and system CPU time, so two reads 10 s apart split its time:

```
server thread over 10 s: user 220 ms, system 9800 ms
```

98% in the kernel. The loop's own work (encoding, queue handling) is cheap; the system calls are
not.

## 4. Which system calls, and how many? `strace`

`strace -p <tid>` was refused: `kernel.yama.ptrace_scope` is 1, which only allows tracing your own
children. So I started `serve` under strace instead, with `--seccomp-bpf` so it only stops the
process on the system calls being traced:

```bash
strace -f -c --seccomp-bpf -e trace=sendto,epoll_wait,epoll_ctl,read,write,recvfrom \
    -o strace.txt ./build/serve data/robot_camera.avi --int8 --wait-subscribers N
```

100 clients:

```
% time     seconds  usecs/call     calls    errors syscall
 86.57    6.541948          85     76500           sendto
  6.03    0.455918         598       762           epoll_wait
```

2000 clients:

```
% time     seconds  usecs/call     calls    errors syscall
 97.84   24.558695          82    296000           sendto
  0.22    0.055812        1361        41           epoll_wait
```

- At 100 clients, 76,500 `sendto` = 100 clients x 765 results: **one system call per result per
  client**, and one `epoll_wait` per frame.
- At 2000 clients the loop woke only **41 times in 26 s**. Each pass took so long that ~19 frames
  piled up in the inbox, every client's queue got ~19 results, and `flush()` sent them with ~19
  separate `send()` calls per client.
- strace's per-call times (~82 µs) are inflated about 5x by tracing itself. Without strace: 9.8 s
  of system time for ~60,000 sends/s is ~16 µs per send. On loopback, `send()` also runs much of
  the receiving side's TCP processing in the sender's context, so the server pays for both ends.
- Under strace the slowdown even overflowed the server's inbox (617 results dropped, every client
  got the same 148). The same failure, pushed further.

**Root cause:** the number of system calls per loop pass grew with how far behind the loop was.
At ~60,000 sends/s the thread sat right at 100% of a core: it couldn't clear the backlog, so the
backlog never cleared and latency stayed at the queue's depth.

## 5. Fix: one `sendmsg` per client per pass

`flush()` now sends everything queued for a client in one `sendmsg()` with one `iovec` per result
(up to 64), then walks the queue by the number of bytes the kernel took, which can end in the
middle of a result. A client k results behind costs one system call instead of k, so when the
loop falls behind, each pass gets cheaper per result and it catches up.

The existing slow-client test (4 KB receive buffer, ~5 KB results) already exercises partial
sends that end in the middle of the iovec list; breaking the mid-message bookkeeping on purpose
makes 2 server tests fail.

## Result

Same setup, one run per row:

| Clients | Before: p50 / p99 | After: p50 / p99 | Dropped | `serve` CPU after |
|---|---|---|---|---|
| 1000 | 21.3 / 87.0 ms | 19.9 / 88.7 ms | 0 | 258% |
| 2000 | **1219 / 2513 ms** | **26.8 / 110.8 ms** | 0 | 290% |
| 3000 | | 57.4 / 176.8 ms | 0 | 318% |
| 5000 | | 86.6 / 283.0 ms | 0 | 316% |

2000 clients went from 1.2 s to 27 ms at p50. Past that, latency now grows gradually instead of
jumping to the queue depth, and nothing is dropped. From 3000 clients on, the single-threaded
load generator is at ~90% CPU itself, so those rows partly measure the client, not the server.

What didn't change: at steady state each client still gets one result per frame, so the server
still makes one system call per client per frame. The ~7–14 ms that 1000–2000 clients add at
p50 is the time to walk all clients: the last one is served ~16 µs x N after the first, so the
median client waits about half of that. Spreading
clients over several epoll threads would cut that; one thread is plenty for a robot with a
handful of subscribers.

## Side finding

The two ONNX Runtime intra-op worker threads sit at ~100% each even when there is little to do:
ORT's thread pool spin-waits between runs by default. That is the same effect that made 4
intra-op threads cost 5.6 cores in the emotion-stage benchmarks. ORT's
`session.intra_op.allow_spinning = 0` session option turns it off.

Follow-up: it mattered sooner than expected. CI's TSan job (4 vCPUs) started failing
`CameraRateWithFastPipelineDropsNothing`: the two spinning threads starved the pipeline, one
frame overran its slot and was dropped. Spinning is now off (README, "ORT thread spinning"):
about 2 ms more latency, 40–55% less CPU.

## Tools used

| Question | Tool |
|---|---|
| Is the backlog in kernel socket buffers? | `ss -tn` Send-Q / Recv-Q |
| Which thread is busy? | `top -H` + `pthread_setname_np` |
| User code or kernel? | `/proc/<pid>/task/<tid>/stat` fields 14–15 |
| Which system calls, how many? | `strace -f -c --seccomp-bpf` (started as parent: `ptrace_scope` = 1) |
