# Scene YOLO supplement weights

**Pending: no weights here yet.** The model is still being trained; its file,
provenance, SHA-256 and results go here in the same commit.

This directory is copied into the rfdetr image at `/models/scene/`. The
segmenter loads a file from it only when `yolo_weights` names one (off by
default), e.g. `yolo_weights: /models/scene/scene_objects_seg.pt` with
`yolo_sha256` set to the hash below, so a different file is refused. See
`rammp_detection_common/yolo.py` and docs/interface.md, "YOLO supplement".

## What the model must be

- An Ultralytics YOLO `.pt`, segmentation preferred (odom3d lifts each object
  from the depth under its mask; a box-only detection falls back to the box's
  centre). It must load under the image's Ultralytics 8.4.174.
- Trained for the **scene camera**: the OAK-D Pro W on the chair,
  `/scene_camera/color/image_raw`, 640 x 400 RGB, undistorted by the driver,
  upright (no rotation), looking at the table in front of the chair.
  Wrist-camera views alone are not enough: the scene camera's lens is much
  wider and it sees the table from farther away.
- Class names, as in the class list (`object_detection/config/classes_tracking.yaml`,
  key `yolo`): `fork_holder`, `cup`, `food_container`. Any other class it has
  (`fork_opening`, `cup_handle`) is ignored.

## Provenance

To fill in: training data (no real frames or datasets in git), base model,
Ultralytics version, epochs, image size, seed, SHA-256.

## Results (offline)

To fill in: precision and recall per class at the class list's
`yolo_min_score` (0.6 until these numbers say otherwise), on real scene-camera
frames held out of training.

## On the robot

To fill in: time per frame on the Jetson beside RF-DETR, and the tracks odom3d
makes from it.
