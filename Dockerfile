# Runtime image for Iris: distroless Debian with ONNX Runtime 1.31.0 (loaded dynamically by iris-server
# via ORT_DYLIB_PATH so the Mac cross-compiles iris-server natively with cargo-zigbuild and zero Docker/OrbStack).
# The server binary, bundled web assets and models are bind-mounted from /mnt/ssd/iris/, so the NAS only
# rebuilds this image when this file changes.
FROM debian:trixie-slim AS ort
RUN apt-get update \
 && apt-get install -y --no-install-recommends curl ca-certificates \
 && curl -fsSL -o /tmp/ort.tgz https://github.com/microsoft/onnxruntime/releases/download/v1.31.0/onnxruntime-linux-x64-1.31.0.tgz \
 && echo "cc5c72baf5ae5c8238a6841f0897227be2d02826b9cf98eaf02fdefaeeb03a57  /tmp/ort.tgz" | sha256sum -c \
 && tar xzf /tmp/ort.tgz -C /tmp \
 && mkdir -p /ort-lib \
 && cp -a /tmp/onnxruntime-linux-x64-1.31.0/lib/libonnxruntime*.so* /ort-lib/ \
 && rm -rf /tmp/ort.tgz /tmp/onnxruntime-linux-x64-1.31.0 /var/lib/apt/lists/*

FROM gcr.io/distroless/cc-debian13
WORKDIR /srv
COPY --from=ort /ort-lib/ /usr/local/lib/

ENV IRIS_DATA=/data \
    IRIS_WEB=/srv/web \
    IRIS_MODELS=/srv/models \
    ORT_DYLIB_PATH=/usr/local/lib/libonnxruntime.so \
    HOST=0.0.0.0 \
    PORT=8080 \
    TZ=Europe/London

EXPOSE 8080
CMD ["/srv/bin/iris-server"]
