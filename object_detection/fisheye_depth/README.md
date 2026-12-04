# fisheye_depth

Metric depth around the robot from its six GMSL fisheyes. From it come the obstacle clearance in each
direction (parking-sensor zones) and the surround view: a car-style 360° top view with a zone around the
robot that pulls in towards nearby obstacles.

Python package `rammp_fisheye_depth`. Offline from a bag for now; the ROS node comes next. Issue #27.

## How it works

1. **Views.** Each fisheye (OpenCV fisheye / Kannala-Brandt lens, mount in `base_link`) is resampled into
   three pinhole views, 100° wide, at −50°, 0° and +50° about its axis (`camera.py`).

   - The views are upright in `base_link`, whatever the camera's roll. The chair's fisheyes are mounted
     upside down, and depth networks are trained on upright images.

1. **Relative depth.** ZipDepth (6.1 M parameters, a CNN) runs on each 416 × 256 view (`zipdepth.py`). It
   gives inverse depth up to an unknown affine map per view.

1. **Metric and consistent** (`align.py`). Each view gets its own map, `1/z = a·pred + b`, fitted to 3D
   points:

   - **Reference:** one view has metric depth. On the robot that's the scene camera's stereo depth. Here it's
     `fisheye_front_left`'s central view fitted to the floor (`reference_from_floor`).
   - **Same fisheye:** views share the camera's centre, so a pixel's ray continues into the next view.
   - **Other fisheyes:** an aligned view's depth is projected into its neighbour.
   - **Floor:** each view's floor pixels, found by RANSAC on the floor plane, are a second anchor.
   - Views are aligned breadth first from the reference, then refitted against all their aligned
     neighbours in a few sweeps, so error doesn't pile up at the end of one chain.

1. **Obstacles** (`obstacles.py`). Depth becomes points in `base_link`. Points are kept if they're:

   - higher than 8 cm above the floor and lower than 1.8 m;
   - outside the robot's outline grown by 15 cm.

   Each of 72 sectors around the outline takes a low percentile of its distances. Clearance falls at once
   and recovers smoothly.

1. **Surround view** (`bev.py`). The fisheyes are projected onto the floor, with exposure matched from their
   overlaps.

   - The robot is drawn from above from its collision boxes (`footprint.py`: rammp-deployments' curobo
     layers, placed by `base_link → arm_mount`).
   - The zone is the outline grown by min(clearance, 1 m) per direction. Its edge is coloured red (under
     0.3 m), orange (0.6), yellow (1.0), and grey with nothing near. The nearest distance is labelled.

`mounts_node.py` publishes a calibration's mounts on `/tf_static` (`base_link → fisheye_*`) for trying it out.
A deployment publishes them from `transforms/cameras.yaml` instead.

## Live (ROS 2)

`python3 -m rammp_fisheye_depth.node --ros-args -p calibration:=<calibration.json> -p zipdepth:=<checkpoint> -p masks:=<dir> -p robot:=<robot config> [-p self_map:=<self_map.npz>] [-p rate:=2.0]` subscribes to the six
`/<camera>/image_raw/compressed` topics and publishes, in `base_link`:

- `/fisheye_depth/surround/compressed`: the surround view with the zone;
- `/fisheye_depth/zone`: the zone edge as a marker coloured by distance;
- `/fisheye_depth/obstacles`: the obstacle points;
- `/fisheye_depth/<camera>/depth/compressed`: each central view beside its depth;
- `/fisheye_depth/nearest` and `/fisheye_depth/clearance`.

Without `self_map`, it learns one while `/base/odom` shows the robot moving, and saves it on exit.

`-p engine:=<file.engine>` runs ZipDepth as a TensorRT engine (`TrtZipDepth`) instead of PyTorch; `zipdepth`
is then only the fallback. Build it on the Jetson from the ONNX export (input `image`, RGB 0-1, output `depth`)
with `trtexec --fp16`. The rfdetr image has no TensorRT, so mount JetPack's
`/usr/lib/python3.10/dist-packages/tensorrt` and its `libnvinfer*.so.10` / `libnvonnxparser.so.10` into it.
Its output matches PyTorch's up to an affine map (correlation 0.999), which the per-view alignment absorbs.

On the AGX Orin, one view per camera with background alignment, a frame takes ~100 ms (10 Hz), ~113 ms from
capture to published. Measured with sheppy's other nodes running (the scene segmenter shares the GPU):

| stage                                               | ms    |
| --------------------------------------------------- | ----- |
| JPEG decode (half size, a thread per camera)        | 9     |
| ZipDepth, 6 views, TensorRT FP16 (PyTorch FP16: 33) | 16-28 |
| reference + applying the latest alignment           | 7     |
| obstacle points                                     | 8     |
| surround view (GPU)                                 | 13    |
| zones                                               | 7     |
| drawing                                             | 13    |
| publishing                                          | 15    |

What keeps it there:

- Images are subscribed raw (`cdr.py`): rclpy would otherwise build Python messages from all 180 images a
  second, holding the GIL, though only the frames processed are needed.
- The full alignment runs at most every `align_period` (1 s). Back to back, it took the GIL from the
  frame's own work and made every CPU stage ~2x slower.
- `pipelined:=true` finishes each frame (zones, drawing, publishing) in a second thread while the next
  frame's depth runs: ~13 Hz instead of 10, but ~20 ms more delay, since the GPU is then the limit.

## Offline

```bash
pip install rosbags opencv-python-headless pyyaml torch && pip install -e <ZipDepth checkout>
python3 -m rammp_fisheye_depth.offline --bag <bag> --calib <calibration.json> \
    --zipdepth <ZipDepth>/checkpoints/zipdepth_base.pth \
    --robot <rammp-deployments>/december_2026/config/robots/gen_1_5 \
    --masks <dataset>/masks --fps 5 --out surround_out      # -> surround_out/surround.mp4
```

The calibration and robot masks come from rammp-suite-software `calibration/fisheye`. ZipDepth is MIT, but
its weights are distilled from Depth Anything V2 Large (CC-BY-NC-4.0): check that before commercial use.

## Tests

```bash
cd object_detection/fisheye_depth/rammp_fisheye_depth
uv run --with numpy --with pyyaml --with opencv-python-headless --with pytest python -m pytest test -q
```

The tests use synthetic scenes: the lens round trip, upright views on an upside-down camera, the floor
reference and alignment, zones and mounts. They need no network, camera or ROS.
