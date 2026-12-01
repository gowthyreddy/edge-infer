# Multi-arch (amd64 + arm64) image of the TCP server. Build natively per arch, no cross-compiling:
#   docker buildx build --platform linux/amd64,linux/arm64 -t edge-infer .
# Run on a capped box:  docker run --cpus 2 --memory 2g -p 7000:7000 edge-infer
FROM ubuntu:24.04 AS build
RUN apt-get update && apt-get install -y --no-install-recommends \
    cmake ninja-build g++ curl ca-certificates unzip libopencv-dev libgtest-dev \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY . .
RUN cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build --target serve run_pipeline
RUN ./models/download.sh
# the NuGet package holds both linux-x64 and linux-arm64; keep the one for this architecture
RUN mkdir /out && a=$(uname -m | sed -e 's/x86_64/x64/' -e 's/aarch64/arm64/')     && cp -a build/_deps/onnxruntime-src/runtimes/linux-$a/native/libonnxruntime.so* /out/

FROM ubuntu:24.04
# ponytail: pulls in all of libopencv-dev's runtime deps; trim to the 4 OpenCV libs if image size matters.
RUN apt-get update && apt-get install -y --no-install-recommends libopencv-videoio406t64 libopencv-imgcodecs406t64 \
    libopencv-imgproc406t64 libopencv-core406t64 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY --from=build /src/build/serve /src/build/run_pipeline ./
COPY --from=build /out/ ./
COPY --from=build /src/models/*.onnx ./models/
ENV LD_LIBRARY_PATH=/app
EXPOSE 7000
# video is mounted: docker run -v $PWD/data:/data ... /data/robot_camera.avi
ENTRYPOINT ["./serve"]
CMD ["/data/robot_camera.avi", "--bind", "0.0.0.0", "--models", "models"]
