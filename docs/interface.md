# Interface reference

Message types come from `rammp_perception_interfaces` in
[rammp-interfaces-ros2](https://github.com/rammp-org/rammp-interfaces-ros2). Every detector publishes one
detection message, `ObjectDetections`: the objects in a camera frame plus one mono16 label image of their masks.
Every node runs in the `/perception` namespace.

## Scene segmenter

Every alternative (`yoloe` on GPU or DLA, `rfdetr`) runs the same node from `rammp_detection_common`, as
`/perception/scene_segmenter`. Detections go to `/perception/object_detections`, not under the node's name, so
consumers do not depend on which segmenter is running.

### Topics

Published:

| Topic                                            | Type                                           | Notes                                                                                                                                 |
| ------------------------------------------------ | ---------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------- |
| `/perception/object_detections`                  | `rammp_perception_interfaces/ObjectDetections` | every processed frame; `label_image` is mono16, pixel value = `DetectedObject.mask_id`, 0 for none. The Orchestrator reads this topic |
| `/perception/scene_segmenter/overlay/compressed` | `sensor_msgs/CompressedImage`                  | masks and labels drawn on the frame; only while subscribed and `publish_overlay` is true                                              |

Subscribed:

| Topic                                           | Type                | Notes                                               |
| ----------------------------------------------- | ------------------- | --------------------------------------------------- |
| `image_topic` (`/scene_camera/color/image_raw`) | `sensor_msgs/Image` | `rgb8`, `bgr8`, `rgba8` or `bgra8`; sensor-data QoS |

Every header is the camera frame's header, so `stamp` and `frame_id` match the image the result came from.
Ids are tracked: an object keeps its `instance_id` (`<class>_<n>`, e.g. `microwave_2`) and `mask_id` from frame to frame while the backend's tracker holds it.
YOLOE tracks with Ultralytics' built-in BoT-SORT (`model.track`), RF-DETR with Roboflow's `trackers` ByteTrack, the
pairing Roboflow recommends. A new object gets an id once it has been seen on consecutive frames; an object lost
for more than `track_buffer_frames` processed frames is dropped and gets a new id if it comes back. When two prompts or COCO classes of
one label fire on one object, it keeps the older id. `state` is always `STATE_VISIBLE`, and `has_pose` false: [BoxerNet](#boxernet-3d-boxes) adds 3D boxes on its own topic. Ids run 1 to
65535 and wrap. Where masks overlap, the higher-scoring instance owns the pixel.

### Parameters

Common to every alternative:

| Parameter             | Default                              | Meaning                                                                                                                                  |
| --------------------- | ------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------- |
| `image_topic`         | `/scene_camera/color/image_raw`      | camera to segment                                                                                                                        |
| `frame_stride`        | `3`                                  | process every Nth camera frame (3 = 10 Hz from a 30 fps camera); a backend slower than that takes the newest frame as soon as it is free |
| `tracking`            | `true`                               | keep ids across frames with the backend's tracker; `false` numbers them per frame                                                        |
| `track_buffer_frames` | `10`                                 | processed frames a lost object keeps its id before it is dropped                                                                         |
| `classes_file`        | `/etc/rammp/perception/classes.yaml` | the class list; mount a file over it to change classes                                                                                   |
| `publish_overlay`     | `true`                               | draw `~/overlay/compressed` when something subscribes                                                                                    |
| `mock`                | `false`                              | no model and no camera: publish empty results at 10 Hz                                                                                   |

YOLOE (`rammp-perception/yoloe`):

| Parameter    | Default          | Meaning                                    |
| ------------ | ---------------- | ------------------------------------------ |
| `model`      | `yoloe-26s-seg`  | `yoloe-26s-seg` or `yoloe-26m-seg`         |
| `device`     | `gpu`            | `gpu`, `dla0` or `dla1`                    |
| `imgsz`      | `640`            | network input size                         |
| `engine_dir` | `/cache/engines` | TensorRT engine cache; mount a volume here |

A TensorRT engine is specific to the model, device, input size, class prompts and TensorRT version, and its file
name records all of them. A node that finds no matching engine builds one at startup: about 2 minutes for a DLA
core, a few minutes for the GPU. To build ahead of time:

```bash
docker run --rm --runtime nvidia -v rammp_perception_engines:/cache/engines \
  --entrypoint /ros_entrypoint.sh ghcr.io/rammp-org/rammp-perception/yoloe:<tag> \
  ros2 run rammp_yoloe build_engine --model yoloe-26s-seg --device dla0
```

RF-DETR (`rammp-perception/rfdetr`):

| Parameter | Default | Meaning                                            |
| --------- | ------- | -------------------------------------------------- |
| `model`   | `small` | COCO RF-DETR-Seg size: `nano`, `small` or `medium` |

## The class list

`object_detection/config/classes.yaml`, built into every image at `/etc/rammp/perception/classes.yaml`:

| Label          | YOLOE prompts                                                       | RF-DETR COCO classes | Threshold |
| -------------- | ------------------------------------------------------------------- | -------------------- | --------- |
| food container | bowl, food container, plastic food container, tupperware, lunch box | bowl                 | 0.25      |
| drink cup      | cup, mug, drink cup, glass                                          | cup, wine glass      | 0.25      |
| fridge         | refrigerator, fridge                                                | refrigerator         | 0.25      |
| microwave      | microwave                                                           | microwave            | 0.25      |
| table          | table, dining table                                                 | dining table         | 0.15      |

Several prompts can fire on one object. Within a label, a detection whose box overlaps a higher-scoring one by
IoU 0.7 or more is dropped, so each object is reported once. A closed, lidded container has no COCO class, so
RF-DETR finds food containers only when they look like bowls.

## SAM3

`rammp-perception/sam3`, node `/perception/sam3`. Parameters and defaults are in `object_detection/sam3/sam3.yaml`.

| Service / topic                      | Type               | What it does                                                                |
| ------------------------------------ | ------------------ | --------------------------------------------------------------------------- |
| `/perception/sam3/detect`            | `Detect`           | One high-quality detection on the next frame.                               |
| `/perception/sam3/start_tracking`    | `StartTracking`    | Detect, then track every instance and stream it. Ends any open session.     |
| `/perception/sam3/renew_tracking`    | `RenewTracking`    | Extend the open session's lease (no-op while leases are disabled).          |
| `/perception/sam3/stop_tracking`     | `StopTracking`     | End the session.                                                            |
| `/perception/sam3/object_detections` | `ObjectDetections` | Tracked frames: objects plus a mono16 label image, pixel value = `mask_id`. |
| `/perception/sam3/status`            | `TrackingStatus`   | Session state at 2 Hz.                                                      |

A tracking session runs until `/perception/sam3/stop_tracking`, or until a new `/perception/sam3/start_tracking` replaces it. Leases are
off by default (`lease_enabled: false`): `lease_s` is ignored and `/perception/sam3/renew_tracking` is a no-op. With
`lease_enabled: true`, a session ends `lease_s` after the last start or renew, so a client that crashes cannot leave
the GPU busy.

Detection runs the full model at 1008 px. Tracking runs at 336 px, seeded with the detector's masks. Measured
through ROS on abra with TensorRT encoders and a 1280x720 camera:

| Operation                               | Time                              |
| --------------------------------------- | --------------------------------- |
| Detect, 1 prompt                        | ~420-470 ms                       |
| Detect, 4 prompts                       | ~830 ms                           |
| Detect, 10 prompts                      | ~870 ms                           |
| Track 1 object                          | 12.5 Hz, ~100 ms frame-to-publish |
| Track 7 objects                         | 8.3 Hz, ~145 ms frame-to-publish  |
| Startup (weights cached, engines built) | ~12 s                             |

The image carries the weights of the gated `facebook/sam3` repo at `/models/sam3`, so it stays private (the SAM
License limits redistribution); a snapshot mounted there takes precedence. Building it needs a Hugging Face token
from an account that accepted the license: `HF_TOKEN=hf_... make sam3`, and the `HF_TOKEN` secret in CI. The
TensorRT engines are not in the image: build them once per machine into a volume (about 8 minutes on an AGX Orin;
engines already current are skipped):

```bash
docker run --rm --runtime nvidia -v sam3_engines:/cache/engines \
  --entrypoint /ros_entrypoint.sh ghcr.io/rammp-org/rammp-perception/sam3:<tag> \
  ros2 run rammp_sam3 build_engines
```

Without engines the node falls back to PyTorch and logs why.

## BoxerNet 3D boxes

`rammp-perception/boxer`, node `/perception/boxer`. It lifts every object a detector finds to a 3D box with
[BoxerNet](https://github.com/facebookresearch/boxer) and republishes the detector's `ObjectDetections` on
`/perception/object_detections_3d`, unchanged except that each visible object gets `has_pose`, `pose` and `size`. It runs
apart from the detectors, so it works with any of them (SAM3 included) and never slows one down.

`pose` is the 3D box's center, and its axes as orientation, in the message's `header.frame_id` (the camera's optical
frame); `size` is the box's full extent along those axes in meters. The box is gravity-aligned: its z axis is up in
`gravity_frame`, and BoxerNet estimates only its yaw about that axis. Yaw is ambiguous by 180 degrees: a box has no front.
`has_pose` is false for objects BoxerNet is less than `min_prob` confident about, and for every object in a frame it
could not lift (no depth, camera info or TF for that stamp; the reason is logged).

Per frame it needs the color frame the detections came from (matched by stamp), depth registered to that color frame
(Orbbec: `depth_registration: true`), the color camera's intrinsics, and TF from `gravity_frame` to the camera at the
frame's stamp. Only that transform's rotation is used, for gravity.

### Topics

| Topic                              | Type                                           | Notes                                                          |
| ---------------------------------- | ---------------------------------------------- | -------------------------------------------------------------- |
| `/perception/object_detections_3d` | `rammp_perception_interfaces/ObjectDetections` | published: the input message with 3D boxes, every frame        |
| `detections_topic`                 | `rammp_perception_interfaces/ObjectDetections` | subscribed                                                     |
| `image_topic`, `depth_topic`       | `sensor_msgs/Image`                            | subscribed, sensor-data QoS; depth `16UC1` (mm) or `32FC1` (m) |
| `camera_info_topic`                | `sensor_msgs/CameraInfo`                       | subscribed; the color camera's                                 |

### Parameters

| Parameter           | Default                            | Meaning                                                                        |
| ------------------- | ---------------------------------- | ------------------------------------------------------------------------------ |
| `detections_topic`  | `/perception/object_detections`    | the detector to lift                                                           |
| `image_topic`       | `/scene_camera/color/image_raw`    | the color frames those detections came from                                    |
| `depth_topic`       | `/scene_camera/depth/image_raw`    | depth registered to the color frames                                           |
| `camera_info_topic` | `/scene_camera/color/camera_info`  | the color camera's intrinsics                                                  |
| `gravity_frame`     | `base_link`                        | any frame with +z up                                                           |
| `min_prob`          | `0.5`                              | BoxerNet confidence below which an object gets no pose                         |
| `depth_slop_s`      | `0.02`                             | how far apart in time a depth frame may be from its color frame                |
| `frame_stride`      | `1`                                | lift every Nth detections message; stacks on the detector's own `frame_stride` |
| `output_topic`      | `/perception/object_detections_3d` | where to publish                                                               |
| `engine_dir`        | `/cache/engines`                   | TensorRT engine cache; mount a volume here                                     |

The four input topics can change at run time, to lift another detector or camera without a restart:

```bash
ros2 param set /perception/boxer detections_topic /perception/sam3/object_detections
```

Measured on abra (AGX Orin, MAXN) with the 1280x720 scene camera and YOLOE-26s on DLA0: the node takes about 90 ms
per frame (73 ms of it lifting) for any number of objects, keeping up with the detector at 8.5 Hz, and adds about
100 ms to camera-to-result latency;
GPU+SoC rail about 26 W while lifting continuously. Running a detector on the GPU at the same time slows both; on a DLA
core it does not. The image carries Boxer's code and checkpoints (CC-BY-NC 4.0, non-commercial) but not the TensorRT
engines: the first start exports and builds them into `engine_dir` (a few minutes). To build ahead of time:

```bash
docker run --rm --runtime nvidia -v rammp_perception_engines:/cache/engines \
  --entrypoint /ros_entrypoint.sh ghcr.io/rammp-org/rammp-perception/boxer:<tag> \
  ros2 run rammp_boxer build_engines
```

## odom3d tracker

`rammp-perception/odom3d`, node `/perception/odom3d`. It gives the scene segmenter's objects ids that stay put. The
segmenter's own tracker (ByteTrack or BoT-SORT) matches boxes in the image. On a chair that turns in place, a box
moves too far between detections to match, and a lost object returns under a new id. odom3d tracks each object
where it is in the room instead: in the `odom` frame. The demo objects do not move, so once an object is on the
map, only the camera's pose is needed to know where it is in the image, and wheel odometry gives that.

For each detection it reads the registered depth under the object's mask, lifts it into `odom` and matches it to the
tracked objects of the same class group (`fridge`, `microwave`, `table`, `food container` with `drink cup`). The
cost is the 3D gap to the object's extent plus the overlap with its projected box. A label flip within a group does
not change an id. A new object needs 3 detections over at least 0.3 s, one of them confident, and a plausible size
and height for its class: a fridge stands on the floor and is over 0.45 m tall. A detection cut by the left or right
image side may start an object too, but its 3D centre is biased toward the visible part, so it needs 6 detections
(`cut_birth_hits`), and it starts nothing within the class's maximum size of an object already confirmed (it is that
object seen in part). An object out of view or behind something is kept, and gets its old id back when it is seen
again. Every camera frame, each object's box is drawn from the camera's current pose, so boxes follow the objects
while the chair turns, and the detector's latency is made up for.

**A fridge wins over a microwave.** The detector sometimes calls the black fridge a microwave, never the other
way round. A microwave box mostly inside a fridge box of the same frame (`fridge_wins_contain`) at the same depth
(`fridge_wins_dz_m`), a microwave detection whose 3D centre is inside a confirmed fridge track's box, and a microwave track on a
fridge track are all the fridge. A microwave on a counter in front of a fridge is nearer than the fridge, and one
standing on top of a fridge is above its box: both stay microwaves.

**Two kinds of table.** With `table_source: both` (the default):

- **The counter under the microwave**, from depth. Every depth frame's upward-facing points vote into a top-down grid
  in `odom` (`rammp_odom3d.support`), and this table is the horizontal surface a confirmed microwave stands on: the
  cells at the microwave's bottom height (±8 cm) around its footprint, grown to the connected surface while the height
  changes smoothly (a counter's measured height drifts a few cm across it) and across one-cell gaps (the stereo shadow
  beside the microwave). It keeps one id, grows as more of it comes into view, never decays, and its box covers only
  the part in view. It must agree with the depth: the surface has to reach the microwave's footprint (within
  `table_touch_m`), and it keeps only the cells within `table_reach_m` of it, so a cabinet top beside it or the arm at
  counter height never stretches it. A counter whose microwave goes moves to another microwave standing on it, or
  goes too, and two counter tables over one counter are one. Two microwaves on one counter share it: it keeps the
  cells within `table_reach_m` of either. A detector table on that counter, or under a microwave
  track before its counter is found, is the counter and never a second table.
- **Any other table the detector sees**, such as the dining table across the room. It is tracked from its detections
  like any object, then grounded: its top is the strongest surface in the grid under its footprint at a table's height
  (`table_top_m`), and its 3D box runs from the floor to that top. Without grounding, the mask's depth (the top, the
  legs and the floor seen between them) put the box in mid-air. Until the grid has its top (seen only in passing, or
  too far), the box still stands on the floor, its top the detection's, kept to `table_top_m`.

`table_source: under_microwave` keeps only the counter, and `detector` only the detector's tables, not grounded.

**A food container wins over a cup on it.** Food containers and cups share one class group. The detector boxes a bowl
twice, the whole bowl and its rim, and calls the rim a cup too. A small-object box at least 60% inside a larger one
(`small_contain`), and at the same depth (`small_contain_dz_m`) or with its 3D centre inside the larger one's 3D box (a glass in a bowl), is that object again: the larger box is kept, and it is a food container if either box says so. A
cup track within 10 cm (`small_merge_m`) of a food container in the floor plane, or with a touching footprint, is
merged into it without its cup votes, and stays a food container unless cups clearly outvote it. Every vote fades all of a track's votes, so a label from old evidence wears off. A cup
standing apart from the bowl keeps its own track and label.

**The clear part of each table** is published on `/perception/table_clear` (`ObjectDetections`), once per detection
frame and only while something subscribes. Its header is the detection frame's, so the depth frame with the same
stamp goes with it. Per table odom3d shows (confirmed, `p_exist` at least `show_p`) it has two objects with the table's box (`pose`/`size`, turned as on
`/perception/object_detections`):

- `table` (`table_<id>`): its mask is the part of the top that is not clear;
- `table clear` (`table_<id>_clear`): its mask is the clear part.

The whole visible top is the union of the two masks. A part with no pixels is `STATE_OCCLUDED` with a zero box, and
with no mask at all `label_image` is 0x0. A pixel is on the top when its depth point is inside the table's
footprint (the counter's surface cells, another table's turned box), faces up (`clear_min_up`), and is within a tolerance of the top's height that grows with range
(`clear_tol_m`, `clear_tol_growth`, at most `clear_tol_max_m`): on a bare table the scene camera's depth bands by
±3 cm at 1 m. It is clear when it is at least `clear_margin_m` from anything on the table: the mask of a small-object or
microwave detection at a score that could start a track (a weak whole-image mask once hid the counter), a tracked
object's turned box, or a point clearly taller than the depth noise (`clear_obstacle_m`, or 1.5× the tolerance).
Pixels without depth are in neither mask. The robot's own body is not on the table: a depth point within
`clear_robot_m` of the segments between the `robot_links` (TF at the frame's stamp) and at least
`clear_robot_above_m` above the top is not an obstacle, so the arm parked over a table does not mark the top under it
not clear; lower down (the gripper beside a cup) everything still counts. A link without TF leaves the
robot in (warned once per loss). Consumers add their own footprint and edge margins.

### Wiring

The segmenter runs with `classes_file: /etc/rammp/perception/classes_tracking.yaml` (the same labels with
thresholds of 0.10, plus `tv`, which only ever counts as evidence for a fridge-shaped object) and `tracking: false`,
and is remapped to publish on `/perception/object_detections_raw`. odom3d then publishes on
`/perception/object_detections`, so consumers do not change:

```yaml
# scene_segmenter: rfdetr
params:
  classes_file: /etc/rammp/perception/classes_tracking.yaml
  tracking: false
command: [--ros-args, -r, /perception/object_detections:=/perception/object_detections_raw]
# object_tracker: odom3d, see rammp-alternative.odom3d.yaml
```

Its output is the segmenter's message with these differences:

- one message per camera frame (`camera_info_topic`), not per processed frame;
- `instance_id` is `<label>_<track id>` and stable for the whole run;
- `state` is `STATE_VISIBLE` with the re-projected box, or `STATE_OCCLUDED` with a zero box for an object in view
  behind something (and, with `publish_out_of_view`, for one out of view);
- `has_pose` is true: `pose` and `size` are the object's 3D box in the camera's optical frame, gravity-aligned and
  turned about the vertical by a yaw, `size` along the box's own axes (see below);
- masks are not re-projected: `mask_id` is 0 and `label_image` is empty.

**Turned boxes.** A table's box is turned as its top lies: the smallest rectangle round its top's cells in the depth
(the largest connected patch, so a stool top beside it at the same height does not turn it; `rect_trim` of the cells
cut off each side), refit every `table_period_s`, its yaw moved `yaw_alpha` of the way each time. A table across the
room shows only a strip of its top in the depth, so its box also spans its detections' extent in that frame. An object
standing on a table (its bottom within `on_table_m` of the top, its centre over the footprint) takes the table's yaw,
and its size is measured along the table's axes; anything else has yaw 0. Axis-aligned, a 0.8 × 1.6 m table turned
52° from odom's axes had a 1.44 × 1.65 m box. The image box (`box`) is still the last detection's, carried as a card
at the object's depth: on the Dec 4–5 bags it matched the next detection better than the 3D box projected (median IoU
0.98 against 0.89), since the depth sees only an object's front.

It needs depth registered to the color frame, the color camera's intrinsics, and TF `odom_frame` ← camera at image
stamps. If the TF tree has no `base_frame` → camera link, set `camera_extrinsic` and only `odom_frame` ←
`base_frame` is looked up. The camera's lever arm matters: with the camera wrongly placed at `base_link`, ids per
object went from 1.0 to 1.4–2.2 on the flatbot bags.

### Topics

| Topic                        | Type                                           | Notes                                                           |
| ---------------------------- | ---------------------------------------------- | --------------------------------------------------------------- |
| `output_topic`               | `rammp_perception_interfaces/ObjectDetections` | published: tracked objects, every camera frame                  |
| `/perception/odom3d/markers` | `visualization_msgs/MarkerArray`               | published: tracked 3D boxes in `odom_frame`                     |
| `/perception/table_clear`    | `rammp_perception_interfaces/ObjectDetections` | published: each table's top and clear part, while subscribed    |
| `detections_topic`           | `rammp_perception_interfaces/ObjectDetections` | subscribed; masks from `label_image` when present, else the box |
| `depth_topic`                | `sensor_msgs/Image`                            | subscribed; `16UC1` (mm) or `32FC1` (m), registered to color    |
| `camera_info_topic`          | `sensor_msgs/CameraInfo`                       | subscribed; the color camera's, one output message each         |
| `/tf`, `/tf_static`          | `tf2_msgs/TFMessage`                           | subscribed                                                      |

### Parameters

| Parameter             | Default                              | Meaning                                                                      |
| --------------------- | ------------------------------------ | ---------------------------------------------------------------------------- |
| `detections_topic`    | `/perception/object_detections_raw`  | the segmenter's detections                                                   |
| `depth_topic`         | `/scene_camera/depth/image_rect_raw` | depth registered to the color frames                                         |
| `camera_info_topic`   | `/scene_camera/color/camera_info`    | the color camera's intrinsics                                                |
| `output_topic`        | `/perception/object_detections`      | where to publish                                                             |
| `markers_topic`       | `/perception/odom3d/markers`         | where to publish the 3D boxes                                                |
| `table_clear_topic`   | `/perception/table_clear`            | where to publish the tables' clear part ("" = off)                           |
| `odom_frame`          | `odom`                               | the world-fixed frame objects are tracked in                                 |
| `base_frame`          | `base_link`                          | the robot frame `camera_extrinsic` is given in                               |
| `camera_extrinsic`    | unset                                | `[x, y, z, qx, qy, qz, qw]` of the optical frame in `base_frame`; unset = TF |
| `publish_out_of_view` | `false`                              | also publish remembered objects outside the image, as `STATE_OCCLUDED`       |
| `robot_links`         | the Gen3's `arm_*` links             | its links in chain order: not an obstacle in table_clear (`[]` = off)        |
| `render_stride`       | `1`                                  | publish every Nth camera frame                                               |
| `depth_slop_s`        | `0.02`                               | how far apart in time a depth frame may be from its detections               |
| `tf_wait_s`           | `0.08`                               | how long to wait for odometry at a frame's stamp before using the newest     |
| `sensor_qos`          | `sensor_data`                        | `reliable` for bag playback                                                  |
| `tracker_params`      | empty                                | YAML overrides of `rammp_odom3d.core.DEFAULTS`, e.g. the ones below          |
| `label_kinds`         | empty                                | YAML overrides of the label → class group map                                |

`tracker_params` keys added for tables, small objects and cut-off objects (see `core.DEFAULTS` for the rest):

| Key                   | Default        | Meaning                                                                       |
| --------------------- | -------------- | ----------------------------------------------------------------------------- |
| `table_source`        | `both`         | `both` (counter + other tables, grounded), `under_microwave` or `detector`    |
| `table_margin_m`      | `0.30`         | how far around the microwave's footprint its counter is looked for            |
| `table_z_tol_m`       | `0.08`         | the counter's height within this of the microwave's bottom                    |
| `table_min_area_m2`   | `0.04`         | smaller flat patches are not a table                                          |
| `table_period_s`      | `1.0`          | a found table is regrown this often, a missing one looked for 4x as often     |
| `table_touch_m`       | `0.06`         | the counter's surface must reach this close to the microwave's footprint      |
| `table_reach_m`       | `0.6`          | the counter keeps only cells this close to the microwave's footprint          |
| `fridge_wins_contain` | `0.7`          | a microwave box this much inside a fridge box is the fridge                   |
| `fridge_wins_dz_m`    | `0.15`         | ... when their depths differ by less than this (m)                            |
| `table_top_m`         | `[0.45, 1.15]` | the heights a detector table's top may have, where its surface is looked for  |
| `table_on_counter_m`  | `0.15`         | a detector table touching the counter this close to its height is the counter |
| `small_contain`       | `0.6`          | a small-object box this much inside a larger one is that object again         |
| `small_contain_dz_m`  | `0.05`         | if also within this depth of it (a cup in front of a bowl stays a cup)        |
| `small_merge_m`       | `0.10`         | a small track this close to a food container (or half its size) is part of it |
| `cut_birth_hits`      | `6`            | detections an object started from a box cut by the image side needs (else 3)  |
| `rect_trim`           | `0.01`         | a table's rectangle: this fraction of its top's cells cut off each side       |
| `yaw_alpha`           | `0.5`          | each refit moves a table's yaw this far toward the new one                    |
| `on_table_m`          | `0.10`         | an object whose bottom is this close to a table's top stands on it            |
| `draw_trim`           | `0.02`         | an object on a table: its size is its points' extent, this fraction cut off   |
| `clear_tol_m`         | `0.012`        | table_clear: a point is on the top within this near the camera ...            |
| `clear_tol_growth`    | `0.1`          | ... plus this × (range − `clear_tol_from_m`)², at most `clear_tol_max_m`      |
| `clear_min_up`        | `0.8`          | table_clear: a top point's normal is at least this vertical                   |
| `clear_obstacle_m`    | `0.04`         | table_clear: a point this far above the top is something on it                |
| `clear_margin_m`      | `0.02`         | table_clear: clear = at least this far from anything on the top               |
| `clear_robot_m`       | `0.25`         | table_clear: depth this close to a `robot_links` segment is the robot's own   |
| `clear_robot_above_m` | `0.20`         | ... where it is at least this far above the top                               |
| `support`             | `{}`           | overrides of `rammp_odom3d.support.SUPPORT_DEFAULTS` (grid, sampling, fading) |

Measured on the flatbot bags (2026-11-10, two runs of about 50 s, RF-DETR-Seg S at 5 Hz): 1 id per object and 0 id
switches, against 11–12 ids per object and 127–131 switches for the segmenter's ByteTrack, and boxes that overlap
the current frame's detection by IoU 0.93 against 0.72–0.76. On a desktop CPU it takes about 4 ms per detection
message and under 1 ms per camera frame, and publishes 50–55 ms (p50) after the camera stamp. On the Jetson Orin, with
the whole stack running, a detection message takes 13–20 ms (median) and up to ~31 ms (p95; the table is regrown once
a second), against 8–10 ms without the table (2026-12-05 bags). It logs these numbers every 10 s.

## Fisheye depth

`rammp-perception/fisheye_depth`, node `/fisheye_depth`, fragment `rammp-alternative.fisheye-depth.yaml`. It gives
the six fisheyes metric depth, and from it the obstacle clearance around the chair and a surround view.

ZipDepth predicts each fisheye's relative depth on an upright 120° pinhole view cut from it. Relative depth is
right up to an affine map per view, `1/z = a·pred + b`. The scene camera's stereo depth fixes it: its floor points
scale every view they reach, and the floor's height it measures at start-up scales the views it doesn't (each fitted
to its own floor), with neighbouring views linked through their overlap. Points 8 cm to 1.8 m above the floor and
more than 15 cm outside the chair's outline are obstacles; each of 72 directions takes a low percentile of their
distance to the outline. About 5 Hz on the Orin with the stack running.

### Topics

| Topic                                                          | Type                             | Direction | Notes                                                                                              |
| -------------------------------------------------------------- | -------------------------------- | --------- | -------------------------------------------------------------------------------------------------- |
| `/fisheye_*/image_raw/compressed` (six)                        | `sensor_msgs/CompressedImage`    | in        | the fisheyes                                                                                       |
| `/scene_camera/depth/image_rect_raw`                           | `sensor_msgs/Image`              | in        | 16UC1 mm, registered to colour: the metric reference                                               |
| `/scene_camera/color/camera_info`                              | `sensor_msgs/CameraInfo`         | in        |                                                                                                    |
| `/base/odom`                                                   | `nav_msgs/Odometry`              | in        | learning the robot's own parts while moving                                                        |
| `/fisheye_depth/<camera>/depth/image`                          | `sensor_msgs/Image`              | out       | metric depth, 16UC1 mm (0 = unknown), 416 × 256, each frame                                        |
| `/fisheye_depth/<camera>/depth/camera_info`                    | `sensor_msgs/CameraInfo`         | out       | its pinhole intrinsics, frame `<camera>_depth_view`                                                |
| `/fisheye_depth/nearest`                                       | `std_msgs/Float32`               | out       | nearest obstacle to the chair's outline, m (2.0 = none seen near); NaN = unknown, treat as blocked |
| `/fisheye_depth/clearance`                                     | `std_msgs/Float32MultiArray`     | out       | 72 sectors from straight behind, counter-clockwise, m; NaN = unknown, treat as blocked             |
| `/fisheye_depth/zone`                                          | `visualization_msgs/MarkerArray` | out       | the zone edge coloured by distance, and the chair outline                                          |
| `/fisheye_depth/obstacles`                                     | `sensor_msgs/PointCloud2`        | out       | the obstacle points, `base_link`                                                                   |
| `/fisheye_depth/surround/compressed`                           | `sensor_msgs/CompressedImage`    | out       | the surround view with the zone, ±3 m at 1 cm                                                      |
| `/fisheye_depth/<camera>/depth/compressed`, `/view/compressed` | `sensor_msgs/CompressedImage`    | out       | colourised depth and its view, for viewing (every 5th frame)                                       |
| `/tf_static`                                                   | `tf2_msgs/TFMessage`             | out       | `base_link → <camera>_depth_view`, once                                                            |

### Parameters

| Parameter                       | Default                              | Meaning                                                                                                         |
| ------------------------------- | ------------------------------------ | --------------------------------------------------------------------------------------------------------------- |
| `calibration`                   | (required)                           | the fisheyes' intrinsics and mounts (`calibration.json`)                                                        |
| `masks` / `bev_masks`           | none                                 | folders of `<camera>.png`, the robot's own parts (white = keep)                                                 |
| `robot`                         | none                                 | rammp-deployments robot config: the chair's boxes                                                               |
| `self_map`                      | none (fragment: the robot's)         | the robot's own parts (`.npz`), learned offline                                                                 |
| `learn_self_map`                | false                                | learn the self-map while driving in the open, save it to `$HOME` on exit                                        |
| `rate`                          | 5.0                                  | frames a second at most                                                                                         |
| `views`                         | 1                                    | views per fisheye (2 or 3: wider, slower)                                                                       |
| `publish_depth`                 | true                                 | the metric depth topics                                                                                         |
| `publish_views` / `views_every` | true / 5                             | the colourised depth and view images, every n-th frame                                                          |
| `scene_depth_topic`             | `/scene_camera/depth/image_rect_raw` | `""`: no scene camera, the reference camera's floor fit only                                                    |
| `scene_points`                  | `floor`                              | `all`: fit views to every scene point, not just the floor's                                                     |
| `floor_auto` / `floor_z`        | true / 0.0                           | measure the floor's height at start-up (searched ±0.3 m around `floor_z`)                                       |
| `engine_cache`                  | none (fragment: `/cache/engines`)    | TensorRT engine cache; built there in the background on first start (~6 min, PyTorch meanwhile); mount a volume |
| `engine`                        | none                                 | a ZipDepth TensorRT engine file instead of the cache's                                                          |

The rest (`align`, `align_period`, `pipelined`, `decode_scale`, `scene_max_skew`, ...) are in
[`object_detection/fisheye_depth/README.md`](https://github.com/rammp-org/rammp-perception/blob/dev/object_detection/fisheye_depth/README.md).
