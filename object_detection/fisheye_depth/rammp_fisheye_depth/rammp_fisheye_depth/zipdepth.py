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
