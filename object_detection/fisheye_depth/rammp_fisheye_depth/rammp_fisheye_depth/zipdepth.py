"""ZipDepth (Tosi et al., ECCV 2026; github.com/fabiotosi92/ZipDepth, MIT) as a per-view depth source.

Its output is relative inverse depth (disparity up to an affine map), one map per view; rammp_fisheye_depth
.align turns it metric. The package is not vendored: install it (`pip install -e <ZipDepth checkout>`) and
pass its checkpoint. Note: its weights are distilled from Depth Anything V2 Large (CC-BY-NC-4.0).
"""

import numpy as np


class ZipDepth:
    def __init__(
        self, checkpoint, npu=False, device="cuda", fp16=False, input_size=256
    ):
        """input_size: the network's shorter side (multiple of 32); 256 runs the 416 x 256 views as they are."""
        from zipdepth.inference.predictor import DepthInference

        self.net = DepthInference(
            checkpoint_path=checkpoint,
            device=device,
            use_half=fp16,
            warmup_iters=1,
            upsample_unfold=not npu,
            input_size=input_size,
        )

    def __call__(self, bgr):
        """BGR uint8 view -> (H, W) float32 relative inverse depth (larger = nearer)."""
        return np.asarray(self.net.infer_image(bgr), np.float32)

    def batch(self, bgrs):
        """Several BGR uint8 views of one size -> (N, H, W) float32, in one forward pass."""
        import torch

        m = self.net
        x = torch.from_numpy(np.stack(bgrs)[..., ::-1].copy()).to(
            m.device
        )  # RGB, (N, H, W, 3)
        x = (
            x.permute(0, 3, 1, 2)
            .to(m.dtype)
            .div_(255.0)
            .contiguous(memory_format=torch.channels_last)
        )
        with torch.no_grad():
            d = m.model(x)
        if d.dim() == 4:
            d = d[:, 0]
        if d.shape[-2:] != x.shape[-2:]:
            d = torch.nn.functional.interpolate(
                d[:, None], x.shape[-2:], mode="bilinear", align_corners=True
            )[:, 0]
        return d.float().cpu().numpy()

    def batch_tensor(self, x_bgr):
        """(N, 3, H, W) BGR 0-255 tensor already on the GPU -> (N, H, W) float32 numpy. No upload."""
        import torch

        m = self.net
        x = (x_bgr[:, [2, 1, 0]].to(m.dtype) / 255.0).contiguous(
            memory_format=torch.channels_last
        )
        with torch.no_grad():
            d = m.model(x)
        if d.dim() == 4:
            d = d[:, 0]
        if d.shape[-2:] != x.shape[-2:]:
            d = torch.nn.functional.interpolate(
                d[:, None], x.shape[-2:], mode="bilinear", align_corners=True
            )[:, 0]
        return d.float().cpu().numpy()


class TrtZipDepth:
    """ZipDepth as a TensorRT engine (built on the Jetson from the ONNX export: input `image`, RGB 0-1,
    (B, 3, H, W) float32; output `depth`, (B, 1, H, W)). Same interface as ZipDepth's batch_tensor. A batch-1
    engine runs once per view; a static batch-N engine takes N views at a time. Needs the `tensorrt` Python
    package and its libraries (JetPack's, mounted into the container)."""

    def __init__(self, engine_path):
        import tensorrt as trt
        import torch

        self._torch = torch
        self.runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
        with open(engine_path, "rb") as f:
            self.engine = self.runtime.deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError(f"could not load the TensorRT engine {engine_path}")
        self.ctx = self.engine.create_execution_context()
        self.inp, self.out = (
            self.engine.get_tensor_name(0),
            self.engine.get_tensor_name(1),
        )
        self.shape = tuple(self.engine.get_tensor_shape(self.inp))  # (B, 3, H, W)
        self.x = torch.empty(self.shape, dtype=torch.float32, device="cuda")
        self.y = torch.empty(
            tuple(self.engine.get_tensor_shape(self.out)),
            dtype=torch.float32,
            device="cuda",
        )
        self.ctx.set_tensor_address(self.inp, self.x.data_ptr())
        self.ctx.set_tensor_address(self.out, self.y.data_ptr())
        self.stream = torch.cuda.Stream()

    def batch_tensor(self, x_bgr):
        """(N, 3, H, W) BGR 0-255 tensor on the GPU -> (N, H, W) float32 numpy."""
        torch = self._torch
        b, _, h, w = self.shape
        if tuple(x_bgr.shape[-2:]) != (h, w):
            raise ValueError(
                f"views are {tuple(x_bgr.shape[-2:])}, the engine takes {(h, w)}"
            )
        n = len(x_bgr)
        out = torch.empty((n, h, w), dtype=torch.float32, device="cuda")
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            for i in range(0, n, b):
                k = min(b, n - i)
                self.x[:k] = x_bgr[i : i + k, [2, 1, 0]].float() / 255.0
                self.ctx.execute_async_v3(self.stream.cuda_stream)
                out[i : i + k] = self.y[:k, 0]
        self.stream.synchronize()
        return out.cpu().numpy()

    def batch(self, bgrs):
        """Several BGR uint8 views -> (N, H, W) float32."""
        torch = self._torch
        x = torch.from_numpy(np.stack(bgrs)).cuda().permute(0, 3, 1, 2)
        return self.batch_tensor(x)

    def __call__(self, bgr):
        return self.batch([bgr])[0]
