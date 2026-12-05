# syntax=docker/dockerfile:1
# Fisheye depth (rammp_fisheye_depth): metric depth for the six fisheyes, the obstacle clearance around the chair and
# a surround view. Jetson Orin only: FROM rammp-cuda, run with --runtime nvidia. Build from the repo root:
#   docker build -f object_detection/fisheye_depth/Dockerfile .
#
# ZipDepth (fabiotosi92/ZipDepth, MIT) and its checkpoint are baked in at the commit measured. The checkpoint is
# distilled from Depth Anything V2 Large (CC-BY-NC 4.0): non-commercial, like boxer's. Its TensorRT engine is not
# baked in: it is specific to the TensorRT version, so with -p engine_cache:=/cache/engines the node exports and
# builds it there on first start (~6 min on the AGX Orin, once) and reuses it after; mount a volume there. The six
# views then take ~13 ms, against ~36 ms in PyTorch FP16 (the fallback).
#
# The robot's files are mounted, not baked in: its fisheye calibration, robot masks and chair boxes (rammp-deployments
# config/robots/<robot>, at /config/robot; see rammp-alternative.fisheye-depth.yaml).
FROM ghcr.io/rammp-org/rammp-cuda:2.4.0-jp6

SHELL ["/bin/bash", "-o", "pipefail", "-c"]

# TensorRT 10.3 runtime, builder and Python bindings, as JetPack 6.2.1 ships them (L4T r36.4), as in the boxer image.
ARG TRT_VERSION=10.3.0.30-1+cuda12.5
RUN curl -fsSL https://repo.download.nvidia.com/jetson/jetson-ota-public.asc -o /etc/apt/trusted.gpg.d/jetson-ota-public.asc \
 && echo "deb https://repo.download.nvidia.com/jetson/common r36.4 main" > /etc/apt/sources.list.d/nvidia-l4t-common.list \
 && apt-get update \
 && apt-get install -y --no-install-recommends \
      "libnvinfer10=${TRT_VERSION}" "libnvinfer-plugin10=${TRT_VERSION}" "libnvinfer-vc-plugin10=${TRT_VERSION}" \
      "libnvonnxparsers10=${TRT_VERSION}" "python3-libnvinfer=${TRT_VERSION}" \
 && rm -rf /var/lib/apt/lists/*

# torch and torchvision come from rammp-cuda (the Jetson CUDA build) and numpy stays at its pin: ZipDepth's own
# requirements (torch >= 2.12, numpy >= 2) would replace both, so it is installed without its dependencies and
# only what its inference imports is added (cv2, tqdm, and matplotlib for its colormap module; turbojpeg is
# optional). onnx exports the TensorRT engine on first start.
RUN python3 -m pip install --no-cache-dir numpy==1.26.4 opencv-python-headless==4.11.0.86 tqdm==4.67.1 \
      matplotlib==3.9.4 onnx==1.23.2

ARG ZIPDEPTH_SHA=91f3fd21e131641f51e8d35736d1958350180e3a
RUN git clone https://github.com/fabiotosi92/ZipDepth.git /opt/ZipDepth \
 && git -C /opt/ZipDepth checkout --quiet "${ZIPDEPTH_SHA}" \
 && rm -rf /opt/ZipDepth/.git /opt/ZipDepth/assets /opt/ZipDepth/checkpoints/zipdepth_base_npu.pth \
 && python3 -m pip install --no-cache-dir --no-deps /opt/ZipDepth

# numpy-heavy per-frame work (alignment, points, zones) in a few threads: a multi-threaded OpenBLAS pool only burns
# cores (see the rfdetr Dockerfile).
ENV OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 ZIPDEPTH_CHECKPOINT=/opt/ZipDepth/checkpoints/zipdepth_base.pth \
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/matplotlib

COPY object_detection/fisheye_depth/rammp_fisheye_depth /module_ws/src/rammp_fisheye_depth
WORKDIR /module_ws
RUN . /opt/ros/humble/setup.sh \
 && . /ros2_ws/install/setup.sh \
 && colcon build --event-handlers console_direct- \
 && rm -rf build log

# Build-time check: the node's modules, ZipDepth and onnx import, and the geometry passes its synthetic tests. The
# network needs a GPU, so it is not run here; TensorRT is only located (its libraries come with the NVIDIA runtime).
RUN . /module_ws/install/setup.sh \
 && python3 -c "import importlib.util, rammp_fisheye_depth.node, rammp_fisheye_depth.pipeline, rammp_fisheye_depth.engine, zipdepth.inference.predictor, cv2, onnx, tf2_ros; assert importlib.util.find_spec('tensorrt'), 'tensorrt python bindings missing'; print('fisheye_depth ok')" \
 && test -s "${ZIPDEPTH_CHECKPOINT}" \
 && python3 -m pip install --no-cache-dir pytest==8.3.3 \
 && python3 -m pytest -q /module_ws/src/rammp_fisheye_depth/test

# World-writable so a fresh named volume mounted here is writable by the host user sheppy runs as.
RUN mkdir -p /cache/engines && chmod 1777 /cache/engines

# The node binary itself, not `ros2 run`, so SIGTERM reaches it.
ENTRYPOINT ["/ros_entrypoint.sh", "/module_ws/install/rammp_fisheye_depth/lib/rammp_fisheye_depth/fisheye_depth_node"]
