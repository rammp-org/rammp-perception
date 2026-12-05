# syntax=docker/dockerfile:1
# Fisheye depth (rammp_fisheye_depth): metric depth for the six fisheyes, the obstacle clearance around the chair and
# a surround view. Jetson Orin only: FROM rammp-cuda, run with --runtime nvidia. Build from the repo root:
#   docker build -f object_detection/fisheye_depth/Dockerfile .
#
# ZipDepth (fabiotosi92/ZipDepth, MIT) and its checkpoint are baked in at the commit measured. The checkpoint is
# distilled from Depth Anything V2 Large (CC-BY-NC 4.0): non-commercial, like boxer's. It runs in PyTorch FP16
# (~33 ms for the six views on the Orin); a TensorRT engine (~16 ms) can be passed with -p engine:=, which needs
# TensorRT in the image (not yet: see the README).
#
# The robot's files are mounted, not baked in: its fisheye calibration, robot masks and chair boxes (rammp-deployments
# config/robots/<robot>, at /config/robot; see rammp-alternative.fisheye-depth.yaml).
FROM ghcr.io/rammp-org/rammp-cuda:2.4.0-jp6

SHELL ["/bin/bash", "-o", "pipefail", "-c"]

# torch and torchvision come from rammp-cuda (the Jetson CUDA build) and numpy stays at its pin: ZipDepth's own
# requirements (torch >= 2.12, numpy >= 2) would replace both, so it is installed without its dependencies and
# only what its inference imports is added.
RUN python3 -m pip install --no-cache-dir numpy==1.26.4 opencv-python-headless==4.11.0.86 tqdm==4.67.1

ARG ZIPDEPTH_SHA=91f3fd21e131641f51e8d35736d1958350180e3a
RUN git clone https://github.com/fabiotosi92/ZipDepth.git /opt/ZipDepth \
 && git -C /opt/ZipDepth checkout --quiet "${ZIPDEPTH_SHA}" \
 && rm -rf /opt/ZipDepth/.git /opt/ZipDepth/assets /opt/ZipDepth/checkpoints/zipdepth_base_npu.pth \
 && python3 -m pip install --no-cache-dir --no-deps /opt/ZipDepth

# numpy-heavy per-frame work (alignment, points, zones) in a few threads: a multi-threaded OpenBLAS pool only burns
# cores (see the rfdetr Dockerfile).
ENV OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 ZIPDEPTH_CHECKPOINT=/opt/ZipDepth/checkpoints/zipdepth_base.pth

COPY object_detection/fisheye_depth/rammp_fisheye_depth /module_ws/src/rammp_fisheye_depth
WORKDIR /module_ws
RUN . /opt/ros/humble/setup.sh \
 && . /ros2_ws/install/setup.sh \
 && colcon build --event-handlers console_direct- \
 && rm -rf build log

# Build-time check: the node's modules and ZipDepth import, and the geometry passes its synthetic tests. The network
# itself needs a GPU, so it is not run here.
RUN . /module_ws/install/setup.sh \
 && python3 -c "import rammp_fisheye_depth.node, rammp_fisheye_depth.pipeline, zipdepth.inference.predictor, cv2, tf2_ros; print('fisheye_depth ok')" \
 && test -s "${ZIPDEPTH_CHECKPOINT}" \
 && python3 -m pip install --no-cache-dir pytest==8.3.3 \
 && python3 -m pytest -q /module_ws/src/rammp_fisheye_depth/test

# The node binary itself, not `ros2 run`, so SIGTERM reaches it.
ENTRYPOINT ["/ros_entrypoint.sh", "/module_ws/install/rammp_fisheye_depth/lib/rammp_fisheye_depth/fisheye_depth_node"]
