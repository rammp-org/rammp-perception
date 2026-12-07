"""The YOLO supplement's class map, thresholds and one-detection-per-object rule, on synthetic boxes and scores (no
model, no frames)."""

from pathlib import Path

import numpy as np
import pytest

from rammp_detection_common.classes import ClassMap, Detection, clean
from rammp_detection_common.yolo import make_supplement, supplement, yolo_detections

CONFIG = Path(__file__).resolve().parents[3] / "config"
TRACKING = ClassMap.load(str(CONFIG / "classes_tracking.yaml"))
# the class names of the model being trained (its dataset's names)
NAMES = {
    0: "fork_opening",
    1: "fork_holder",
    2: "cup_handle",
    3: "cup",
    4: "food_container",
}


def det(label, score, box):
    return Detection(label=label, score=score, box=np.array(box, float))


def yolo(rows, classes=TRACKING, polygons=None):
    """rows: (class id, score, box)"""
    return yolo_detections(
        NAMES,
        np.array([r[0] for r in rows]),
        np.array([r[1] for r in rows]),
        np.array([r[2] for r in rows], float),
        polygons,
        classes,
    )


def test_class_names_map_to_the_tracker_labels_and_the_rest_are_dropped():
    out = yolo(
        [
            (0, 0.9, [0, 0, 10, 10]),  # fork_opening: no label
            (1, 0.9, [20, 0, 40, 20]),
            (2, 0.9, [50, 0, 60, 10]),  # cup_handle: no label
            (3, 0.9, [70, 0, 90, 30]),
            (4, 0.9, [100, 0, 150, 30]),
        ]
    )
    assert [d.label for d in out] == ["fork holder", "drink cup", "food container"]


def test_each_label_needs_its_own_yolo_threshold():
    classes = ClassMap.from_dict(
        {
            "default_yolo_min_score": 0.6,
            "classes": [
                {"label": "fork holder", "prompts": [], "yolo": ["fork_holder"]},
                {"label": "drink cup", "yolo": ["cup"], "yolo_min_score": 0.8},
            ],
        }
    )
    out = yolo(
        [
            (1, 0.59, [0, 0, 10, 10]),
            (1, 0.60, [20, 0, 30, 10]),
            (3, 0.79, [40, 0, 50, 10]),
            (3, 0.81, [60, 0, 70, 10]),
        ],
        classes,
    )
    assert [(d.label, d.score) for d in out] == [
        ("fork holder", 0.6),
        ("drink cup", 0.81),
    ]


def test_repo_yolo_thresholds_are_conservative_and_leave_the_primary_ones_alone():
    assert TRACKING.yolo_to_label == {
        "food_container": "food container",
        "cup": "drink cup",
        "fork_holder": "fork holder",
    }
    assert {lb: TRACKING.yolo_min_score(lb) for lb in TRACKING.yolo_min_scores} == {
        "food container": 0.75,
        "drink cup": 0.70,
        "fork holder": 0.75,
    }


def test_with_the_supplement_off_the_class_list_is_what_it_was():
    """The fork holder has no prompt and no COCO class: YOLOE's engine (built from the prompts) and RF-DETR's COCO map
    are unchanged, and so is every threshold the primary uses."""
    assert TRACKING.labels[:-1] == [
        "food container",
        "drink cup",
        "fridge",
        "microwave",
        "table",
        "tv",
    ]
    assert (
        TRACKING.labels[-1] == "fork holder"
    )  # last: the other classes keep their overlay colours
    assert "fork holder" not in TRACKING.prompt_to_label.values()
    assert "fork holder" not in TRACKING.coco_to_label.values()
    assert TRACKING.prompts == [
        "bowl", "food container", "plastic food container", "tupperware", "lunch box",
        "cup", "mug", "drink cup", "glass",
        "refrigerator", "fridge", "microwave", "table", "dining table", "tv",
    ]  # fmt: skip
    assert TRACKING.lowest_min_score == 0.10 and TRACKING.min_score("tv") == 0.30


def test_off_by_default():
    assert make_supplement("", tracking=True, classes=TRACKING) is None
    assert make_supplement("", tracking=False, classes=TRACKING) is None


def test_on_needs_tracking_off_and_yolo_names():
    with pytest.raises(ValueError, match="tracking: false"):
        make_supplement("/models/scene/x.pt", tracking=True, classes=TRACKING)
    plain = ClassMap.load(str(CONFIG / "classes.yaml"))
    with pytest.raises(ValueError, match="no `yolo` names"):
        make_supplement("/models/scene/x.pt", tracking=False, classes=plain)


def test_one_object_seen_by_both_is_reported_once_as_the_yolo_saw_it():
    primary = [
        det("drink cup", 0.3, [100, 100, 140, 160]),  # the cup, from RF-DETR
        det(
            "drink cup", 0.2, [300, 120, 330, 170]
        ),  # the holder, which RF-DETR calls a cup
        det("table", 0.4, [0, 150, 640, 400]),
    ]
    extra = yolo(
        [
            (3, 0.9, [102, 98, 141, 158]),  # the same cup
            (1, 0.8, [298, 118, 332, 172]),  # the holder
        ]
    )
    out = clean(supplement(primary, extra, 0.5), TRACKING)
    assert sorted((d.label, d.score) for d in out) == [
        ("drink cup", 0.9),
        ("fork holder", 0.8),
        ("table", 0.4),
    ]
    assert sorted(d.id for d in out) == [
        1,
        2,
        3,
    ]  # one mask id each, numbered per frame


def test_objects_only_one_detector_sees_are_all_kept():
    primary = [det("food container", 0.5, [200, 200, 300, 260])]
    extra = yolo([(1, 0.8, [400, 150, 440, 210])])
    out = clean(supplement(primary, extra, 0.5), TRACKING)
    assert sorted(d.label for d in out) == ["food container", "fork holder"]


def test_a_cup_in_front_of_the_container_overlapping_less_than_dedup_iou_is_kept():
    # the cup's box is inside the bowl's but far smaller (IoU 0.12): odom3d decides from depth whether it is the bowl
    primary = [det("drink cup", 0.4, [220, 210, 250, 250])]
    extra = yolo([(4, 0.8, [200, 200, 300, 300])])
    out = supplement(primary, extra, 0.5)
    assert sorted(d.label for d in out) == ["drink cup", "food container"]


def test_masks_come_through_as_polygons():
    tri = np.array([[0, 0], [10, 0], [0, 10]], float)
    (d,) = yolo([(1, 0.9, [0, 0, 10, 10])], polygons=[tri])
    assert d.polygon is not None and d.polygon.shape == (3, 2) and d.mask is None
    (d,) = yolo([(1, 0.9, [0, 0, 10, 10])], polygons=[np.zeros((0, 2))])
    assert d.polygon is None  # an empty mask: odom3d then uses the box's centre
