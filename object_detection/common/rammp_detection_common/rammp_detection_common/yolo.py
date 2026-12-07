"""An optional fine-tuned closed-set YOLO that runs beside a segmenter's own model on the same frame and adds its
confident detections to that frame's message (the "supplement"). Off unless yolo_weights is set.

What it is for: classes the primary detector cannot see (the fork holder: no COCO class) and objects it sees badly (a
lidded food container that does not look like a bowl). It feeds odom3d, which tracks, so it runs only with
tracking: false; its detections are per frame, as the primary's are then.

Parameters (read by rammp_detection_common.node):
  yolo_weights     ""      a YOLO .pt (detect or segment); "" = off and nothing changes
  yolo_sha256      ""      the weights' SHA-256 (object_detection/models/README.md); set = refuse a different file
  yolo_imgsz       640     network input size
  yolo_dedup_iou   0.5     a primary detection overlapping a YOLO one by this IoU is that object: the YOLO one is kept

Class list keys (classes_tracking.yaml), per label:
  yolo             the model's class names reported as this label; any other class the model has is dropped
  yolo_min_score   the YOLO score this label needs (default_yolo_min_score, 0.6): high, since a wrong track is worse
                   than a missing one, and the primary's weak detections keep tracks alive anyway

One object, one detection: where the YOLO and the primary box the same object (IoU >= yolo_dedup_iou), whatever the
two labels, the primary's detection is dropped. Two labels of one object in one frame would otherwise both reach
odom3d: a cup and a food container share a class group there and are deduplicated again, but a fork holder is a group
of its own, and the primary calling it a cup would start a drink cup track on it.

No ROS and no GPU in the functions below the class, so they are unit-tested on their own.
"""

from __future__ import annotations

import hashlib

import numpy as np

from .classes import ClassMap, Detection, box_iou


def yolo_detections(
    names: dict[int, str],
    cls: np.ndarray,
    conf: np.ndarray,
    xyxy: np.ndarray,
    polygons: list | None,
    classes: ClassMap,
) -> list[Detection]:
    """One frame's YOLO output as Detections: classes mapped to labels by the class list's `yolo` names (unmapped
    classes dropped), each kept only at or above its label's yolo_min_score. Ids are 0 (numbered later by clean())."""
    polygons = polygons if polygons is not None else [None] * len(cls)
    out = []
    for c, s, b, poly in zip(cls, conf, xyxy, polygons):
        label = classes.yolo_to_label.get(names[int(c)])
        if label is None or float(s) < classes.yolo_min_score(label):
            continue
        out.append(
            Detection(
                label=label,
                score=float(s),
                box=np.asarray(b, np.float64),
                polygon=None if poly is None or len(poly) < 3 else np.asarray(poly),
            )
        )
    return out


def supplement(
    primary: list[Detection], extra: list[Detection], iou: float = 0.5
) -> list[Detection]:
    """The primary's detections and the YOLO's, one per object: a primary detection overlapping any YOLO one by IoU
    >= iou is dropped, whatever either's label. Returns the primary survivors, then the YOLO's."""
    kept = [d for d in primary if not any(box_iou(d.box, e.box) >= iou for e in extra)]
    for d in extra:
        d.id = 0  # numbered with the rest of the frame by clean()
    return kept + list(extra)


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class YoloSupplement:
    """The fine-tuned model, on the GPU through Ultralytics (PyTorch FP16)."""

    def __init__(
        self,
        weights: str,
        classes: ClassMap,
        imgsz: int = 640,
        expected_sha256: str = "",
        log=print,
    ):
        from ultralytics import YOLO

        if expected_sha256:
            got = sha256(weights)
            if got != expected_sha256.lower():
                raise ValueError(
                    f"{weights}: SHA-256 {got}, expected {expected_sha256} (models/README.md)"
                )
        self.classes, self.imgsz = classes, int(imgsz)
        self.model = YOLO(weights)
        names = dict(self.model.names)
        mapped = {
            n: classes.yolo_to_label[n]
            for n in names.values()
            if n in classes.yolo_to_label
        }
        if not mapped:
            raise ValueError(
                f"{weights} has classes {sorted(names.values())}, none of them a `yolo` name in the class list "
                f"({sorted(classes.yolo_to_label)})"
            )
        missing = sorted(set(classes.yolo_to_label) - set(names.values()))
        if missing:
            log(f"YOLO supplement: the class list's {missing} are not in {weights}")
        self.conf = min(classes.yolo_min_score(lb) for lb in mapped.values())
        self.model.predict(
            np.zeros((400, 640, 3), np.uint8),
            imgsz=self.imgsz,
            quantize=16,
            verbose=False,
        )  # warm up
        self.description = (
            f"YOLO supplement {weights} ({self.model.task}, {self.imgsz}px, FP16): "
            + ", ".join(
                f"{n} -> {lb} >= {classes.yolo_min_score(lb):.2f}"
                for n, lb in mapped.items()
            )
        )

    def infer(self, rgb: np.ndarray) -> list[Detection]:
        bgr = np.ascontiguousarray(rgb[:, :, ::-1])
        r = self.model.predict(
            bgr, imgsz=self.imgsz, conf=self.conf, quantize=16, verbose=False
        )[0]
        if not len(r.boxes):
            return []
        return yolo_detections(
            r.names,
            r.boxes.cls.cpu().numpy(),
            r.boxes.conf.cpu().numpy(),
            r.boxes.xyxy.cpu().numpy(),
            r.masks.xy if r.masks is not None else None,
            self.classes,
        )


def make_supplement(
    weights: str,
    tracking: bool,
    classes: ClassMap,
    imgsz: int = 640,
    expected_sha256: str = "",
    log=print,
) -> YoloSupplement | None:
    """The supplement the node's parameters ask for: None (off) when weights is empty, the default."""
    if not weights:
        return None
    if tracking:
        raise ValueError(
            "yolo_weights needs tracking: false: the supplement feeds odom3d, which tracks, and its detections "
            "have no ids of the primary's tracker"
        )
    if not classes.yolo_to_label:
        raise ValueError(
            "yolo_weights is set but the class list has no `yolo` names (use classes_tracking.yaml)"
        )
    return YoloSupplement(weights, classes, imgsz, expected_sha256, log)
