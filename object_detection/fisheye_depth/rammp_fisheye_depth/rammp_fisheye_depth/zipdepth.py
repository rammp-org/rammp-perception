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
