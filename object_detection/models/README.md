# Scene YOLO supplement weights

`scene_objects_seg.pt` is the YOLO segmentation model the segmenter's optional
supplement runs on the scene camera (off by default). It finds three objects on
the table in front of the chair: `fork_holder`, `cup` and `food_container`.

This directory is copied into the rfdetr image at `/models/scene/`. The
segmenter loads a file from it only when `yolo_weights` names one:

```yaml
yolo_weights: /models/scene/scene_objects_seg.pt
yolo_sha256: c2b449c328e2abcb847566d054164b19e987fb395b05967d8bab3745f0c5bb79
```

With `yolo_sha256` set, any other file is refused. See
`rammp_detection_common/yolo.py` and docs/interface.md, "YOLO supplement".

## What the model is

- Ultralytics YOLO11n-seg, 3 classes, 640 px input. It loads under the image's
  Ultralytics 8.4.174.
- For the **scene camera**: the OAK-D Pro W on the chair,
  `/scene_camera/color/image_raw`, 640 x 400 RGB, undistorted by the driver,
  upright, looking across the table.
- Class names as in the class list (`object_detection/config/classes_tracking.yaml`,
  key `yolo`). Each label's `yolo_min_score` there comes from the validation
  numbers below: fork holder 0.75, drink cup 0.70, food container 0.75.

## Provenance

- Fine-tuned 2026-12-07 from COCO `yolo11n-seg.pt`. Ultralytics 8.4.174,
  torch 2.15, 40 epochs (patience 10), 640 px, batch 16, AdamW at lr0 0.001,
  mosaic, horizontal flips, HSV augmentation. Three seeds (0, 1, 2) were
  trained on the same data. Seed 0 ships: it had the best validation mask
  mAP50-95 (0.753; seeds 1 and 2: 0.749, 0.752).
- Training data, 5,130 images:
  - 4,635 renders of the demo table (Blender). They use the scene camera's
    intrinsics from its `camera_info` and its mount pose. The holder, cup with
    its handle frame, and food container are placed in the demo's layout
    ±8 cm and in random layouts. The scene has clutter, people and the arm,
    and the lighting varies. Hard negatives: a dark phone on a charging puck
    and dark blocks next to the holder; cans, bottles, an empty strap holder
    and plain white cups next to the cup; bowls and plates without the blue
    flange, and a lone blue lid, next to the container. In about a quarter of
    the images the cup is cut by the image's edge.
  - 495 real scene-camera frames, all from one session (2026-12-05, a kitchen
    counter with a microwave), plus 3 frames from 2026-11-13. Masks were made
    with SAM 2.1 from per-clip prompts and checked by eye.
  - No real frame shows the cup: the cup class is learned from renders only.
- Validation, 580 images: 515 renders (98 of them hard-negative scenes) and 65
  real frames from two other clips of the 2026-12-05 session.
- None of the datasets or real frames are in git. Real frames can show people.
- SHA-256 `c2b449c328e2abcb847566d054164b19e987fb395b05967d8bab3745f0c5bb79`.

## Thresholds (validation only)

The lowest score on a 0.05 grid whose mask precision is at least 0.99 on the
validation set. The 2026-12-07 test frames below played no part in this
choice.

| Label          | `yolo_min_score` | Val precision | Val recall | Val AP50 (mask) |
| -------------- | ---------------: | ------------: | ---------: | --------------: |
| fork holder    |             0.75 |         0.992 |      0.850 |           0.948 |
| drink cup      |             0.70 |         0.991 |      0.854 |           0.942 |
| food container |             0.75 |         0.993 |      0.921 |           0.982 |

## Results (offline, held-out real frames)

**Test set:** the whole 2026-12-07 session from the scene camera, 272 frames in
another room (an open lab). None of these frames were used in training or
validation.

- 272 frames show the holder and the container; 245 show the cup, at the
  image's left edge.
- One layout: the objects stand still through the session, so these frames
  behave like a few independent views, not 272.

Mask IoU 0.5. Each cell is min / median / max over the three seeds, each seed
at its own validation thresholds:

| Class          | Precision          | Recall             | AP50 (mask)        |
| -------------- | ------------------ | ------------------ | ------------------ |
| fork holder    | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |
| drink cup      | 1.00 / 1.00 / 1.00 | 0.93 / 0.99 / 1.00 | 1.00 / 1.00 / 1.00 |
| food container | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |

The worst seed (2) found the cup in 228 of 245 frames and made no false
detection. No seed made a false cup detection in the 27 test frames without a
cup, or in the 65 real validation frames, which have no cup.

Today's RF-DETR S (`rfdetr_tracking`, the class list's map, box IoU 0.5) on the
same 272 frames:

| Label          | At the deployed 0.10                                                    | At 0.5           |
| -------------- | ----------------------------------------------------------------------- | ---------------- |
| drink cup      | P 0.16, R 1.00 (1,292 false)                                            | P 0.99, R 0.82   |
| food container | P 0.29, R 1.00 (656 false)                                              | P 1.00, R 1.00   |
| fork holder    | no class: boxed as "drink cup" in 272 of 272 frames (median score 0.26) | none at 0.5 here |

- RF-DETR also calls a can standing on the table a "drink cup", at scores up
  to 0.83.
- On the 2026-12-05 frames, 27 of 65 holder views score 0.5 or more as a cup
  (up to 0.77).

### What this does and does not show

- **It shows:** in one session, held out and from a room the model never saw,
  the model finds all three objects at high precision. RF-DETR at its deployed
  cut-off turns the holder into a drink cup.
- **One scene only.** The test set is a single layout, so it says little about
  other layouts, other lighting, or the arm passing in front of the objects.
- **No real cup in training.** The cup's numbers come from one view of one
  cup.
- **Not run on a robot** or on a bag through odom3d: the tracks are untested.

## Inference time

Batch 1, 640 x 400 frame, the whole Ultralytics `predict()` call:

| Where                           | Backend             | ms per frame |
| ------------------------------- | ------------------- | -----------: |
| Desktop RTX 3090 (training box) | PyTorch FP16 / FP32 |    3.0 / 3.0 |
| Desktop CPU, 8 threads          | PyTorch             |         12.7 |
| Mac M4 Pro CPU, 8 threads       | PyTorch             |         21.7 |

On a Jetson AGX Orin: **abra** (an Orin dev kit; L4T R36.4.7, JetPack 6.2.1,
CUDA 12.6, TensorRT 10.3.0, torch 2.10, Ultralytics 8.4.174), with the
architecture shipped here (YOLO11n-seg, 3 classes, untrained weights and 6
forced detections, so post-processing has a realistic mask count). 640 x 400
rendered frames, letterboxed to 640, batch 1, 30 warm-up then 300 frames,
median (p90) ms:

| Backend (abra)           | Pre | Inference   | Post (6 masks) |
| ------------------------ | --: | ----------- | -------------: |
| PyTorch GPU FP16 (`.pt`) | 0.7 | 20.3 (20.5) |            4.0 |
| PyTorch GPU FP32         | 0.7 | 19.8 (20.6) |            4.1 |
| TensorRT FP16 engine     | 0.7 | 2.2 (2.2)   |            4.2 |
| CPU, 2 threads           | 2.2 | 259 (418)   |           10.1 |

- **Next to RF-DETR S at 5 Hz** (the `rfdetr:dev` image on abra, measured
  with the larger YOLO11s-seg alongside): RF-DETR took 33.6 ms (p90 35.6) and
  held 5.0 Hz in all 4 runs. The YOLO's median did not change (GPU FP16 +0.3
  ms; post p90 +3 ms).
- **Both together:** about 34 + 25 ms with the `.pt` at FP16, inside a 200 ms
  frame budget at 5 Hz with a wide margin.
- **Snorlax, partial,** with the robot's stack running (YOLO11s-seg only; the
  run was stopped early on the owner's order): PyTorch GPU FP16 23.6 ms
  inference (p90 26.1), post 5.0. TensorRT FP16 4.2 ms (p90 6.3). About 15%
  slower than abra idle.
- **#117's brim model**, same method on abra: 24 ms inference at FP16 plus
  about 4 ms post. That is less than the "about 40 ms" its README gives.

**Recommended backend: the `.pt` at FP16**, as the supplement loads it.

- This PR's rfdetr image adds Ultralytics only. To load a TensorRT `.engine`
  (about 2 ms instead of about 20), the image would also need the `tensorrt`
  Python package 10.3.0. The engine would also have to be built on the robot
  (about 5 minutes for YOLO11n, FP16, 2 GB workspace), because an engine is
  tied to the TensorRT version and the GPU.
- That is worth doing only if the GPU becomes the bottleneck.
