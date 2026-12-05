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

   - **Reference** (`scene.py`): the scene camera's stereo depth, metric on its own, as points in
     `base_link`. Every view whose floor those points reach is fitted to them, and becomes a reference.
     Only the points on the floor are used (`scene_points:=floor`). The scene camera looks down from
     0.9 m, the fisheyes from 0.4–0.5 m, so much of what it sees (a table top, a counter) the fisheyes see
     from below or not at all. On snorlax at a table (2026-12-05), fitting the front fisheye to all the
     points left 36% median error on the floor; to the floor points, 3.4%.
   - **Without scene depth** (offline, or none arriving): `fisheye_front_left`'s central view fitted to the
     floor (`reference_from_floor`).
   - **Same fisheye:** views share the camera's centre, so a pixel's ray continues into the next view.
   - **Other fisheyes:** an aligned view's depth is projected into its neighbour.
   - **Floor:** each view's floor pixels, found by RANSAC on the floor plane, are a second anchor, and the
     only one for views nothing links (with one view per camera, the side and rear ones). Its scale is only
     as good as the floor's height in `base_link`, so the node measures that with the scene camera at
     start-up (`floor_auto`): −0.076 m on snorlax, where the design value was −0.055 m and the planner's
     floor layer is at 0.0 m. A 5 cm error there is about 10% of scale on a 0.47 m-high camera.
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
- `/fisheye_depth/<camera>/depth/image` and `.../depth/camera_info`: each fisheye's metric depth, 16-bit mm
  (0 = unknown) at 416 × 256, every frame (`publish_depth`), in the frame `<camera>_depth_view`: the
  upright pinhole view at the fisheye's centre, which the node puts on `/tf_static`. Foxglove's 3D panel
  turns each into a point cloud.
- `/fisheye_depth/<camera>/depth/compressed`: each central view's depth, colourised for viewing, and
  `.../view/compressed`, the view it came from (every `views_every`-th frame, 5);
- `/fisheye_depth/nearest` and `/fisheye_depth/clearance`: the nearest clearance and the 72 sectors', m.
  **NaN means unknown** (no depth reaches that direction, or none at all): treat it as blocked. A check like
  `nearest < limit` is false for NaN, so it would read unknown as clear.

**Self-map.** The robot's own parts that stick out past the outline (the arm, the footrests) are left out by a
self-map, `self_map` (`.npz`), learned offline and committed with the robot's config: run the node once with
`-p learn_self_map:=true` while driving the chair in the open (it learns the points that move with the robot
while `/base/odom` shows it moving) and it saves `$HOME/fisheye_self_map.npz` on exit. It never learns in normal
use: a wall that stays beside the chair while it drives would be learned as part of the robot and read as clear.
A self-map is only valid for the calibration it was learned with: learn a new one after the mounts change.

**Scale from the scene camera.** It subscribes to `scene_depth_topic` (`/scene_camera/depth/image_rect_raw`,
16-bit mm registered to the colour image, raw like the fisheyes) and `scene_info_topic`, and reads the
camera's mount from TF (`base_frame` ← the depth image's frame). The OAK stamps its depth ~0.1 s before it
arrives (the fisheyes: under 10 ms), so the depth matching the newest fisheye set hasn't arrived yet. The
newest earlier one within `scene_max_skew` (0.25 s) is used, moved by the chair's motion between the two
stamps through `odom_frame` on TF. Every 20 frames the log says which views the scene camera scaled
(points, share agreeing) and how the rest were linked. Parameters:

| parameter                         | default       | meaning                                                                 |
| --------------------------------- | ------------- | ----------------------------------------------------------------------- |
| `scene_depth_topic`               | as above      | `""`: no scene camera, the floor fit only                               |
| `scene_points`                    | `floor`       | `all`: fit views to every point, not just the floor's                   |
| `floor_auto`                      | `true`        | measure the floor's height (median over `floor_frames`, 10) at start-up |
| `floor_z`                         | 0.0           | where that search centres (±0.3 m), and the height used without it      |
| `floor_wait`                      | 10 s          | then `floor_z` is used if the scene camera saw no floor                 |
| `scene_max_skew` / `scene_stride` | 0.25 s / 2 px | depth older than this is not used / its pixel grid                      |

The fisheye mounts come from `calibration`, not TF, so a deployment's `static_tf` that has not yet picked
up a new `cameras.yaml` (it reads it once, at start-up) doesn't put the depth in the wrong place.

**TensorRT** (`engine.py`). With `-p engine_cache:=/cache/engines` (the fragment's; mount a volume there) the
node runs ZipDepth as a TensorRT engine for all of a frame's views in one static batch, FP16: 13 ms for the six
views on the AGX Orin, against 36 ms in PyTorch FP16 (19 ms for a batch-1 engine run six times). The engine is
specific to the checkpoint, the TensorRT version, the batch and the view size, and its file name records all
four. A node that finds none builds it on start: it exports ZipDepth to ONNX (input `image`, RGB 0-1; output
`depth`) and builds it, ~6 min on the Orin, in a background thread while PyTorch runs, then switches to it
between two frames; every later start loads it in seconds. A stop during the build is not held up by it.
To build it ahead of time:

```bash
docker run --rm --runtime nvidia -v fisheye_depth_engines:/cache/engines \
  --entrypoint /ros_entrypoint.sh ghcr.io/rammp-org/rammp-perception/fisheye_depth:<tag> \
  ros2 run rammp_fisheye_depth build_engine
```

Its depth matches PyTorch's (correlation 0.9999). Without a usable engine the node runs PyTorch and logs why;
`-p engine:=<file>` names an engine file directly.

On the AGX Orin, one view per camera with background alignment, a frame takes ~100 ms (10 Hz), ~113 ms from
capture to published. Measured with sheppy's other nodes running (the scene segmenter shares the GPU):

| stage                                                       | ms  |
| ----------------------------------------------------------- | --- |
| JPEG decode (half size, a thread per camera)                | 9   |
| ZipDepth, 6 views, TensorRT FP16 batch 6 (PyTorch FP16: 36) | 13  |
| reference + applying the latest alignment                   | 7   |
| scene camera depth to points, motion compensated            | 5-8 |
| obstacle points                                             | 8   |
| surround view (GPU)                                         | 13  |
| zones                                                       | 7   |
| drawing                                                     | 13  |
| publishing                                                  | 15  |

What keeps it there:

- Images are subscribed raw (`cdr.py`): rclpy would otherwise build Python messages from all 180 images a
  second, holding the GIL, though only the frames processed are needed.
- The full alignment runs at most every `align_period` (1 s). Back to back, it took the GIL from the
  frame's own work and made every CPU stage ~2x slower.
- `pipelined:=true` finishes each frame (zones, drawing, publishing) in a second thread while the next
  frame's depth runs: ~13 Hz instead of 10, but ~20 ms more delay, since the GPU is then the limit.

## Recording for the UI

`scripts/record_ui_bag.sh [out dir] [--duration S]`, on the robot, records the six fisheyes, the scene
camera's colour and depth, the depth node's outputs (each fisheye's metric depth included) and the
calibration (`/tf_static`, `/tf`, odometry, joint states) into one MCAP bag under `~/bags/ui/<date_time>/`:
about 36 MB/s. It checks the cameras' rates,
that the depth node publishes (`--no-depth` to record without it) and that `/tf_static`'s fisheye mounts are
the deployment's `transforms/cameras.yaml` (a `static_tf` started before a pull keeps the old ones) before it
starts, and lists each topic's count after. `--help` has the rest.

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
reference and alignment, the scene camera's points (the floor's height, a view fitted to another camera's
points despite what it can't see), zones, mounts and the raw message parsers. They need no network, camera or
ROS.
