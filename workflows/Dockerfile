# One image per workflow. The program goes in on stdin, the video comes out on stdout.
FROM python:3.11-slim-bookworm AS base
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir numpy==1.26.4
WORKDIR /tmp

FROM base AS pure
COPY workflows/pure/host.py /host/
CMD python /host/host.py >/dev/null && cat movie.mp4

FROM base AS astra
RUN apt-get update && apt-get install -y --no-install-recommends g++ && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir opencv-python-headless==4.11.0.86
COPY astrasblender/cpu/host.py astrasblender/cpu/render.cpp /host/
RUN g++ -std=c++17 -O3 -fopenmp -march=native -ffast-math -ffp-contract=fast /host/render.cpp -o /host/render
ENV OMP_NUM_THREADS=5 OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=1
CMD python /host/host.py >/dev/null && cat movie.mp4

FROM base AS blender
RUN apt-get update && apt-get install -y --no-install-recommends libsm6 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir bpy==4.5.3
COPY workflows/blender/host.py /host/
CMD python /host/host.py >/dev/null && cat movie.mp4
