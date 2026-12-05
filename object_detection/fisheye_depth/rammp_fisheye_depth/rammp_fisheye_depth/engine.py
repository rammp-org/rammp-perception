"""Build and locate ZipDepth's TensorRT engine: all of a frame's views in one static batch, FP16.

An engine is specific to the checkpoint, the TensorRT version, the batch and the view size, so it is built on the
robot, once, into a cache directory (a volume), and found there on every later start. Its name carries all four:
a new checkpoint or TensorRT builds a new engine instead of loading a wrong one. On an AGX Orin the build takes a
few minutes; the engine then runs the six 416 x 256 views in ~10-16 ms against ~33 ms for PyTorch FP16.

The network's input is RGB scaled to 0-1, (B, 3, H, W), exactly what ZipDepth's own predictor feeds it (no mean
or std); its output is relative inverse depth, (B, 1, H, W). TrtZipDepth (zipdepth.py) runs it.
"""

import hashlib
import os
import shutil
import tempfile


def engine_path(cache_dir, checkpoint, batch, height, width):
    """Where the engine for this checkpoint, TensorRT version, batch and view size lives."""
    import tensorrt as trt

    h = hashlib.sha1()
    with open(checkpoint, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    name = f"zipdepth_{h.hexdigest()[:12]}_b{batch}_{height}x{width}_fp16_trt{trt.__version__}.engine"
    return os.path.join(cache_dir, name)


def export_onnx(checkpoint, onnx_path, batch, height, width):
    """ZipDepth, fused for inference as its predictor fuses it, as ONNX: input `image`, output `depth`."""
    import torch
    from zipdepth.inference.predictor import DepthInference

    net = DepthInference(
        checkpoint_path=checkpoint,
        device="cpu",
        use_half=False,  # TensorRT picks FP16 kernels itself (BuilderFlag.FP16)
        warmup_iters=0,
        upsample_unfold=True,
        input_size=height,
    )

    class Export(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, image):
            d = self.model(image)
            if d.dim() == 3:
                d = d[:, None]
            if d.shape[-2:] != image.shape[-2:]:
                d = torch.nn.functional.interpolate(
                    d, image.shape[-2:], mode="bilinear", align_corners=True
                )
            return d.float()

    m = Export(net.model).eval()
    x = torch.rand(batch, 3, height, width)
    with torch.no_grad():
        torch.onnx.export(
            m,
            (x,),
            onnx_path,
            input_names=["image"],
            output_names=["depth"],
            opset_version=17,
            dynamo=False,
        )
    return onnx_path


def build_engine(onnx_path, plan_path, workspace_gb=1.0):
    """An FP16 TensorRT engine from the ONNX, written atomically (a reader never sees half a file)."""
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(onnx_path):
        raise RuntimeError(
            f"cannot parse {onnx_path}: "
            + "; ".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        )
    config = builder.create_builder_config()
    config.set_flag(trt.BuilderFlag.FP16)
    config.set_memory_pool_limit(
        trt.MemoryPoolType.WORKSPACE, int(workspace_gb * (1 << 30))
    )
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError(f"TensorRT failed to build {plan_path}")
    tmp = plan_path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(plan)
    os.replace(tmp, plan_path)


def ensure_engine(checkpoint, cache_dir, batch, height=256, width=416, log=print):
    """The cached engine's path, building it first if there is none (a few minutes, once)."""
    path = engine_path(cache_dir, checkpoint, batch, height, width)
    if os.path.exists(path):
        return path
    os.makedirs(cache_dir, exist_ok=True)
    # a build stopped part way (the node stopped during it) leaves its work folder: cleared once it is an hour
    # old, far longer than a build takes, so a build still running elsewhere is never touched
    import glob
    import time

    for old in glob.glob(os.path.join(cache_dir, "build-zipdepth-*")):
        if time.time() - os.path.getmtime(old) > 3600:
            shutil.rmtree(old, ignore_errors=True)
    work = tempfile.mkdtemp(prefix="build-zipdepth-", dir=cache_dir)
    try:
        log(f"building {os.path.basename(path)} (once; takes a few minutes)")
        build_engine(
            export_onnx(
                checkpoint, os.path.join(work, "zipdepth.onnx"), batch, height, width
            ),
            path,
        )
    finally:
        shutil.rmtree(work, ignore_errors=True)
    log(f"built {path}")
    return path


def main():
    """Build the engine the node would use, e.g. ahead of a demo: ros2 run rammp_fisheye_depth build_engine"""
    import argparse

    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("--checkpoint", default=os.environ.get("ZIPDEPTH_CHECKPOINT", ""))
    ap.add_argument("--cache", default="/cache/engines")
    ap.add_argument(
        "--batch",
        type=int,
        default=6,
        help="views per frame: 6 cameras x views per camera",
    )
    a = ap.parse_args()
    print(ensure_engine(a.checkpoint, a.cache, a.batch))


if __name__ == "__main__":
    main()
