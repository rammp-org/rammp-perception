"""Synthetic scenes for the odom3d core: no ROS, no GPU. Run: python3 -m pytest object_detection/odom3d/rammp_odom3d."""

import numpy as np
import pytest

from rammp_odom3d.core import Odom3DTracker, containment, wrap90

W, H = 640, 400
K = np.array([[284.0, 0, 320], [0, 284.0, 200], [0, 0, 1]])
# optical (x right, y down, z fwd) -> level body (x fwd, y left, z up)
R_BODY_OPT = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)
CAM_H = 0.9


def T_odom_cam(yaw, x=0.0, y=0.0):
    c, s = np.cos(yaw), np.sin(yaw)
    T = np.eye(4)
    T[:3, :3] = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ R_BODY_OPT
    T[:3, 3] = (x, y, CAM_H)
    return T


def render_scene(T_oc, boxes3d):
    """Depth image (mm) and per-object (2D box, mask) of boxes in odom, by ray casting: (lo, hi) axis-aligned, or
    (lo, hi, yaw) turned by yaw about z round its centre."""
    v, u = np.mgrid[0:H, 0:W]
    rays = np.stack(
        [(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u, float)], -1
    )
    d_odom = rays @ T_oc[:3, :3].T
    o = T_oc[:3, 3]
    depth = np.full((H, W), np.inf)
    idx = np.full((H, W), -1)
    for n, b in enumerate(boxes3d):
        lo, hi = np.asarray(b[0], float), np.asarray(b[1], float)
        oo, dd = o, d_odom
        if len(b) > 2:  # the rays in the box's own frame
            c, s = np.cos(b[2]), np.sin(b[2])
            Rt = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
            ctr = (lo + hi) / 2
            oo, dd = Rt @ (o - ctr) + ctr, d_odom @ Rt.T
        with np.errstate(divide="ignore", invalid="ignore"):
            t0 = (lo - oo) / dd
            t1 = (hi - oo) / dd
        tmin = np.nanmax(np.minimum(t0, t1), -1)
        tmax = np.nanmin(np.maximum(t0, t1), -1)
        hit = (tmax >= tmin) & (tmin > 0.1) & (tmin < depth)
        depth[hit] = tmin[hit]  # t along a ray with z_opt = 1 is the optical depth
        idx[hit] = n
    out = []
    for n in range(len(boxes3d)):
        m = idx == n
        if m.sum() < 50:
            out.append(None)
            continue
        ys, xs = np.nonzero(m)
        out.append((np.array([xs.min(), ys.min(), xs.max(), ys.max()], float), m))
    D = np.where(np.isfinite(depth), depth * 1000, 0).astype(np.uint16)
    return D, out


FRIDGE = (np.array([2.0, 0.3, 0.0]), np.array([2.5, 0.8, 0.9]))
MICROWAVE = (np.array([1.8, -0.6, 0.75]), np.array([2.1, -0.15, 1.05]))
TABLE = (np.array([1.6, -1.0, 0.0]), np.array([2.4, 0.1, 0.75]))


def sweep(n=150, amp=0.9):
    """Camera yawing +-amp rad (the bag motion), 15 Hz."""
    for k in range(n):
        yield k, k / 15.0, amp * np.sin(2 * np.pi * k / 90)


def run(scene, kinds, stride=3, drop=(), flip=None, score=0.7, params=None):
    tr = Odom3DTracker(K, W, H, params)
    shown = []
    for k, t, yaw in sweep():
        T = T_odom_cam(yaw)
        D, objs = render_scene(T, scene)
        if k % stride == 0 and k not in drop:
            dets = []
            for n, ob in enumerate(objs):
                if ob is None:
                    continue
                kind = flip(k, kinds[n]) if flip else kinds[n]
                dets.append(dict(kind=kind, score=score, box=ob[0], mask=ob[1]))
            tr.update(t, T, D, dets)
        shown.append((k, tr.render(t, T, D), objs))
    return tr, shown


def ids_by_label(shown):
    ids = {}
    for _, out, _ in shown:
        for o in out:
            ids.setdefault(o["label"], set()).add(o["tid"])
    return ids


def test_one_id_per_object_through_rotation():
    _, shown = run([FRIDGE, MICROWAVE], ["refrigerator", "microwave"])
    ids = ids_by_label(shown)
    assert {k: len(v) for k, v in ids.items()} == {"fridge": 1, "microwave": 1}


def test_boxes_follow_camera_between_detections():
    """At 5 Hz detections, the re-projected box on in-between frames stays on the object."""
    from rammp_odom3d.core import iou

    _, shown = run([MICROWAVE], ["microwave"], stride=3)
    ious = [
        iou(out[0]["box"], objs[0][0])
        for k, out, objs in shown
        if k % 3
        and out
        and objs[0] is not None
        and objs[0][0][0] > 5
        and objs[0][0][2] < W - 6
    ]
    assert len(ious) > 30
    assert np.median(ious) > 0.8


def test_an_object_half_out_of_the_image_is_still_shown():
    """Seen whole, then with the camera turned until about a third of it is left at the image side: the microwave,
    still detected, stays shown while a fair part of it (2 % of the image) is in view. Hidden whenever over half its
    remembered box was out, it vanished at the image edge on the Dec 4-5 bags though detected at 0.6-0.94
    (2026-12-04_175006: shown in 77 % of such frames)."""
    tr = Odom3DTracker(K, W, H)
    yaws = [0.0] * 45 + list(np.linspace(0.0, 0.55, 15)) + [0.55] * 30
    cut = shown = 0
    for k, yaw in enumerate(yaws):
        t = k / 15.0
        T = T_odom_cam(yaw, x=1.0)
        D, objs = render_scene(T, [MICROWAVE])
        dets = [
            dict(kind="microwave", score=0.8, box=o[0], mask=o[1])
            for o in objs
            if o is not None
        ]
        if k % 3 == 0:
            tr.update(t, T, D, dets)
        if k < 60 or not dets:
            continue
        b = dets[0]["box"]
        assert (
            b[2] >= W - 5 and (b[2] - b[0]) * (b[3] - b[1]) > 0.02 * W * H
        )  # the case: cut, a fair part in view
        cut += 1
        shown += any(o["label"] == "microwave" for o in tr.render(t, T, D))
    assert cut == 30
    assert shown == cut, f"shown in {shown} of {cut} frames"


def test_id_survives_detection_gap_and_leaving_view():
    # no detections for 2 s in the middle; the object also leaves the view at the sweep extremes
    _, shown = run([MICROWAVE], ["microwave"], drop=set(range(45, 75)))
    assert len(ids_by_label(shown)["microwave"]) == 1


def test_label_flips_do_not_change_id():
    def flip(k, kind):
        return ("cup" if (k // 3) % 2 else "bowl") if kind == "bowl" else kind

    cup = (np.array([1.9, -0.1, 0.75]), np.array([1.98, -0.02, 0.85]))
    # the detector's tables (table_source "detector"): here the test is about label flips, not where tables come from
    _, shown = run(
        [TABLE, cup],
        ["dining table", "bowl"],
        flip=flip,
        params={"table_source": "detector"},
    )
    ids = ids_by_label(shown)
    small = ids.get("food container", set()) | ids.get("drink cup", set())
    assert len(small) == 1 and len(ids["table"]) == 1


def test_tv_alone_needs_fridge_shape():
    wall_tv = (
        np.array([2.5, -0.4, 1.2]),
        np.array([2.55, 0.4, 1.7]),
    )  # high on a wall: never a fridge
    _, shown = run([wall_tv], ["tv"])
    assert "fridge" not in ids_by_label(shown)


def test_low_scores_never_start_tracks():
    _, shown = run([MICROWAVE], ["microwave"], score=0.2)
    assert ids_by_label(shown) == {}


@pytest.mark.parametrize("stride", [1, 3])
def test_ghost_behind_object_is_suppressed(stride):
    """A same-class detection whose depth lands behind a tracked object (glass door) is not a new object."""
    tr = Odom3DTracker(K, W, H)
    for k, t, yaw in sweep(90, amp=0.3):
        T = T_odom_cam(yaw)
        D, objs = render_scene(T, [MICROWAVE])
        if k % stride:
            continue
        dets = [dict(kind="microwave", score=0.8, box=objs[0][0], mask=objs[0][1])]
        if (
            k > 30
        ):  # window detection inside the microwave, with depth from far behind it
            b = objs[0][0]
            wb = np.array(
                [
                    b[0] + 0.2 * (b[2] - b[0]),
                    b[1] + 0.2 * (b[3] - b[1]),
                    b[2] - 0.3 * (b[2] - b[0]),
                    b[3] - 0.2 * (b[3] - b[1]),
                ]
            )
            m = np.zeros((H, W), bool)
            m[int(wb[1]) : int(wb[3]), int(wb[0]) : int(wb[2])] = True
            Dg = D.copy()
            Dg[m] = 3500
            dets = [dict(kind="microwave", score=0.6, box=wb, mask=m)] + (
                dets if k % 2 else []
            )
            tr.update(t, T, Dg, dets)
        else:
            tr.update(t, T, D, dets)
    confirmed = [x for x in tr.tracks if x.confirmed]
    assert len(confirmed) == 1


DESK = (
    np.array([1.6, 0.6, 0.0]),
    np.array([2.4, 1.2, 0.72]),
)  # a desk with nothing on it, beside the counter


def test_table_is_the_counter_under_the_microwave():
    """table_source under_microwave: only the surface the microwave stands on is a table, found from depth, not from
    the detector, which also "sees" a table elsewhere that is then never published."""
    tr, shown = run(
        [TABLE, MICROWAVE, DESK],
        ["dining table", "microwave", "dining table"],
        params={"table_source": "under_microwave"},
    )
    ids = ids_by_label(shown)
    assert len(ids.get("table", ())) == 1 and len(ids["microwave"]) == 1
    (table,) = [x for x in tr.tracks if x.group == "table"]
    assert table.surface is not None and abs(table.hi[2] - TABLE[1][2]) < 0.03
    # its extent stays on the counter and never reaches the desk beside it
    assert table.lo[1] > TABLE[0][1] - 0.05 and table.hi[1] < DESK[0][1]
    assert table.surface["area"] > 0.04


def test_no_microwave_no_table():
    _, shown = run(
        [TABLE], ["dining table"], params={"table_source": "under_microwave"}
    )
    assert "table" not in ids_by_label(shown)


def test_counter_and_a_dining_table():
    """The default: the counter under the microwave (from depth) and the detector's other table, two tables. The
    detector's table on the counter is the counter, never a third one, even before the counter's surface is found."""
    tr, shown = run(
        [TABLE, MICROWAVE, DESK], ["dining table", "microwave", "dining table"]
    )
    ids = ids_by_label(shown)
    assert len(ids.get("table", ())) == 2 and len(ids["microwave"]) == 1
    tables = [x for x in tr.tracks if x.group == "table" and x.confirmed]
    (counter,) = [x for x in tables if x.surface is not None]
    (desk,) = [x for x in tables if x.surface is None]
    assert abs(counter.hi[2] - TABLE[1][2]) < 0.03 and counter.hi[1] < DESK[0][1]
    assert (
        desk.ground is not None
        and abs(desk.hi[2] - DESK[1][2]) < 0.03
        and desk.lo[2] == 0.0
    )
    assert desk.lo[1] > DESK[0][1] - 0.15


def run_dets(scene, make_dets, params=None, after=None):
    """run() for detections that are not one per object: make_dets(objs) -> dets from the rendered objects.
    after(tr): called after every update (to check what the tracker holds then, not only at the end)."""
    tr = Odom3DTracker(K, W, H, params)
    shown = []
    for k, t, yaw in sweep():
        T = T_odom_cam(yaw)
        D, objs = render_scene(T, scene)
        if k % 3 == 0:
            tr.update(t, T, D, make_dets(objs))
            if after is not None:
                after(tr)
        shown.append((k, tr.render(t, T, D), objs))
    return tr, shown


def union(objs, idx):
    """One detection box and mask over several rendered parts (a table: its top and legs)."""
    parts = [objs[i] for i in idx if objs[i] is not None]
    if not parts:
        return None
    m = np.logical_or.reduce([p[1] for p in parts])
    ys, xs = np.nonzero(m)
    return np.array([xs.min(), ys.min(), xs.max(), ys.max()], float), m


def test_dining_table_stands_on_the_floor():
    """A table seen by the detector alone: its mask's depth is the top and four thin legs, which put the old box in
    mid-air. Grounded, its top is the support surface and its box runs from the floor."""
    top = (np.array([1.8, -0.5, 0.70]), np.array([2.6, 0.5, 0.74]))
    legs = [
        (np.array([x, y, 0.0]), np.array([x + 0.05, y + 0.05, 0.70]))
        for x in (1.85, 2.5)
        for y in (-0.45, 0.4)
    ]

    def dets(objs):
        u = union(objs, range(5))
        return (
            []
            if u is None
            else [dict(kind="dining table", score=0.7, box=u[0], mask=u[1])]
        )

    tr, shown = run_dets([top] + legs, dets)
    assert len(ids_by_label(shown).get("table", ())) == 1
    (table,) = [x for x in tr.tracks if x.group == "table"]
    assert (
        table.ground is not None
        and abs(table.hi[2] - 0.74) < 0.03
        and table.lo[2] == 0.0
    )


DESK_TOP = 0.72
BOWL = (np.array([1.9, -0.1, DESK_TOP]), np.array([2.05, 0.05, DESK_TOP + 0.07]))
CUP = (
    np.array([1.9, 0.07, DESK_TOP]),
    np.array([1.97, 0.14, DESK_TOP + 0.10]),
)  # 2 cm beside the bowl
DESK2 = (np.array([1.6, -0.6, 0.0]), np.array([2.4, 0.6, DESK_TOP]))


def test_rim_boxed_again_as_a_cup_is_the_food_container():
    """The detector boxes the whole bowl and, again, its rim, which it calls a cup too (bag cheese-stab-20261205-175030).
    One food container at the whole bowl's size, never a cup."""

    def dets(objs):
        b = objs[1]
        if b is None:
            return []
        box, m = b
        rim = box.copy()
        rim[3] = box[1] + 0.5 * (box[3] - box[1])  # the upper half
        rim[0], rim[2] = (
            box[0] + 0.15 * (box[2] - box[0]),
            box[2] - 0.15 * (box[2] - box[0]),
        )
        rm = np.zeros_like(m)
        rm[int(rim[1]) : int(rim[3]) + 1, int(rim[0]) : int(rim[2]) + 1] = True
        return [
            dict(kind="bowl", score=0.45, box=box, mask=m),
            dict(kind="cup", score=0.5, box=rim, mask=rm & m),
            dict(kind="bowl", score=0.4, box=rim, mask=rm & m),
        ]

    tr, shown = run_dets([DESK2, BOWL], dets)
    ids = ids_by_label(shown)
    assert len(ids.get("food container", ())) == 1 and "drink cup" not in ids
    (bowl,) = [x for x in tr.tracks if x.group == "small" and x.confirmed]
    assert np.max(bowl.size[:2]) > 0.1


def bowl_and_cup(objs):
    out = []
    if objs[1] is not None:
        out.append(dict(kind="bowl", score=0.5, box=objs[1][0], mask=objs[1][1]))
    if objs[2] is not None:
        out.append(dict(kind="cup", score=0.5, box=objs[2][0], mask=objs[2][1]))
    return out


def test_cup_in_a_food_container_is_part_of_it():
    cup_in = (
        np.array([1.95, -0.05, DESK_TOP + 0.01]),
        np.array([2.0, 0.0, DESK_TOP + 0.11]),
    )
    _, shown = run_dets([DESK2, BOWL, cup_in], bowl_and_cup)
    ids = ids_by_label(shown)
    assert len(ids.get("food container", ())) == 1 and "drink cup" not in ids


def test_cup_beside_a_food_container_stays_a_cup():
    # the drinking demo's cup stands next to the bowl: it keeps its own track and label
    _, shown = run_dets([DESK2, BOWL, CUP], bowl_and_cup)
    ids = ids_by_label(shown)
    assert (
        len(ids.get("food container", ())) == 1 and len(ids.get("drink cup", ())) == 1
    )


def test_cup_in_front_of_a_food_container_stays_a_cup():
    """Its image box is inside the bowl's, but it is 8 cm nearer the camera: its own object (review of #32)."""
    bowl = (np.array([2.0, -0.12, DESK_TOP]), np.array([2.2, 0.08, DESK_TOP + 0.12]))
    cup = (np.array([1.88, -0.04, DESK_TOP]), np.array([1.92, 0.0, DESK_TOP + 0.06]))

    def dets(objs):
        out = []
        if (
            objs[1] is not None
        ):  # the bowl's box: the bowl and the cup in front of it, as the detector boxes it
            b = objs[1][0].copy()
            if objs[2] is not None:
                c = objs[2][0]
                b = np.array(
                    [min(b[0], c[0]), min(b[1], c[1]), max(b[2], c[2]), max(b[3], c[3])]
                )
            out.append(dict(kind="bowl", score=0.5, box=b, mask=objs[1][1]))
        if objs[2] is not None:
            out.append(dict(kind="cup", score=0.5, box=objs[2][0], mask=objs[2][1]))
        return out

    _, shown = run_dets([DESK2, bowl, cup], dets)
    ids = ids_by_label(shown)
    assert (
        len(ids.get("food container", ())) == 1 and len(ids.get("drink cup", ())) == 1
    )


def test_two_cups_close_together_stay_two():
    a = (np.array([1.9, -0.06, DESK_TOP]), np.array([1.95, -0.01, DESK_TOP + 0.1]))
    b = (
        np.array([1.9, 0.01, DESK_TOP]),
        np.array([1.95, 0.06, DESK_TOP + 0.1]),
    )  # 7 cm apart, centre to centre

    def dets(objs):
        return [
            dict(kind="cup", score=0.5, box=o[0], mask=o[1])
            for o in objs[1:]
            if o is not None
        ]

    _, shown = run_dets([DESK2, a, b], dets)
    assert len(ids_by_label(shown).get("drink cup", ())) == 2


def test_one_false_microwave_detection_keeps_a_confirmed_table():
    """A microwave box once on the dining table must not delete it: only a confirmed microwave's counter does."""
    top = (np.array([1.8, -0.5, 0.70]), np.array([2.6, 0.5, 0.74]))
    ghost = (
        np.array([2.0, -0.2, 0.74]),
        np.array([2.3, 0.2, 0.95]),
    )  # never rendered: a box only

    tr = Odom3DTracker(K, W, H)
    before = None
    for k, t, yaw in sweep():
        T = T_odom_cam(yaw)
        D, objs = render_scene(T, [top])
        if k % 3 == 0 and objs[0] is not None:
            dets = [
                dict(kind="dining table", score=0.7, box=objs[0][0], mask=objs[0][1])
            ]
            if k == 90:  # one microwave detection, on the table
                before = [x.id for x in tr.tracks if x.group == "table" and x.confirmed]
                Dg, og = render_scene(T, [top, ghost])
                if og[1] is not None:
                    dets.append(
                        dict(kind="microwave", score=0.9, box=og[1][0], mask=og[1][1])
                    )
                    D = Dg
            tr.update(t, T, D, dets)
    tables = [x for x in tr.tracks if x.group == "table" and x.confirmed]
    assert (
        len(before) == 1 and [x.id for x in tables] == before
    )  # the same table, never deleted and reborn


def test_stale_cup_votes_fade_and_the_food_container_returns():
    """A bowl track that once had cup votes (a cup merged into it, or the bowl carried past the cups) is a food
    container again once it keeps being detected as one. Before, only the label voted for faded, and the bowl stayed a
    drink cup for good (snorlax, 2026-12-05: food_container_2 became drink_cup_2 while RF-DETR said food 0.71)."""
    tr = Odom3DTracker(K, W, H)
    track = None
    for n in range(300):
        k, t, yaw = n, n / 15.0, 0.9 * np.sin(2 * np.pi * n / 90)
        T = T_odom_cam(yaw)
        D, objs = render_scene(T, [DESK2, BOWL])
        if k % 3 == 0 and objs[1] is not None:
            tr.update(
                t, T, D, [dict(kind="bowl", score=0.5, box=objs[1][0], mask=objs[1][1])]
            )
        if k == 45:
            (track,) = [x for x in tr.tracks if x.group == "small" and x.confirmed]
            track.hist["drink cup"] = 30.0  # as if merged in
            assert tr.label(track) == "drink cup"
        tr.render(t, T, D)
    assert tr.label(track) == "food container"


def small_track(tid, c, size, hist, label):
    from rammp_odom3d.core import Track

    tr = Track()
    tr.id, tr.group, tr.confirmed = tid, "small", True
    tr.c, tr.size = np.array(c, float), np.array(size, float)
    tr.lo, tr.hi = tr.c - tr.size / 2, tr.c + tr.size / 2
    tr.P, tr.bb, tr.p_exist, tr.hits, tr.first_t, tr.last_hit_t = (
        np.full(3, 1e-3),
        None,
        1.0,
        10,
        0.0,
        0.0,
    )
    tr.hist, tr.label_shown, tr.score, tr.max_score = dict(hist), label, 0.5, 0.5
    tr.cut_born, tr.surface, tr.ground = False, None, None
    return tr


def test_a_cup_merged_into_a_food_container_brings_no_cup_votes():
    tr = Odom3DTracker(K, W, H)
    bowl = small_track(
        1,
        [2.0, 0.0, 0.75],
        [0.15, 0.15, 0.07],
        {"food container": 10.0},
        "food container",
    )
    cup = small_track(
        2, [2.05, 0.0, 0.77], [0.07, 0.07, 0.1], {"drink cup": 30.0}, "drink cup"
    )
    tr.tracks = [bowl, cup]
    tr._merge()
    assert [x.id for x in tr.tracks] == [1]
    assert (
        tr.tracks[0].hist.get("drink cup", 0.0) == 0.0
        and tr.label(tr.tracks[0]) == "food container"
    )


def meas(kind, box, z, c, lo, hi):
    from rammp_odom3d.core import GROUP

    return dict(
        group=GROUP[kind],
        kind=kind,
        score=0.5,
        box=np.array(box, float),
        z=z,
        c=np.array(c, float),
        lo=np.array(lo, float),
        hi=np.array(hi, float),
    )


def test_a_glass_in_a_deep_bowl_is_the_food_container():
    """Nested image boxes, depths 8 cm apart (the glass seen at the bowl's far side), its 3D centre inside the bowl's 3D
    box: the food container. The same boxes with the glass's centre outside the bowl (in front of it) stay two."""
    tr = Odom3DTracker(K, W, H)
    bowl = meas(
        "bowl",
        [100, 100, 200, 180],
        1.00,
        [2.0, 0, 0.8],
        [1.9, -0.1, 0.72],
        [2.1, 0.1, 0.88],
    )
    glass_in = meas(
        "cup",
        [130, 110, 170, 170],
        1.08,
        [2.05, 0, 0.8],
        [2.02, -0.03, 0.74],
        [2.08, 0.03, 0.86],
    )
    out = tr._small_containment([bowl, glass_in])
    assert [m["kind"] for m in out] == ["bowl"]
    glass_front = meas(
        "cup",
        [130, 110, 170, 170],
        0.92,
        [1.85, 0, 0.78],
        [1.82, -0.03, 0.72],
        [1.88, 0.03, 0.84],
    )
    out = tr._small_containment([dict(bowl), glass_front])
    assert sorted(m["kind"] for m in out) == ["bowl", "cup"]


# the bench fridge: 0.64 m tall on ~0.4 m mats, a plausible microwave too (rammp-perception core._plausible)
BENCH_FRIDGE = (np.array([2.0, 0.3, 0.4]), np.array([2.4, 0.75, 1.04]))


def test_a_fridge_also_called_a_microwave_is_one_fridge():
    """The detector calls the black fridge a microwave in some frames, alone or beside its fridge box (snorlax,
    2026-12-05: microwave_6748 on fridge_6620's box, and a counter grown under it). The fridge wins: no microwave and no
    table there."""
    fridge = BENCH_FRIDGE

    def dets(objs):
        if objs[0] is None:
            return []
        box, m = objs[0]
        return [
            dict(kind="refrigerator", score=0.7, box=box, mask=m),
            dict(kind="microwave", score=0.6, box=box, mask=m),
        ]

    def no_microwave(tr):
        # after every update, not only at the end: _merge would remove a confirmed microwave track later anyway, so
        # only this shows the same-frame filter (_fridge_wins) never lets one start
        assert not [x for x in tr.tracks if x.group == "microwave"]

    _, shown = run_dets([fridge], dets, after=no_microwave)
    ids = ids_by_label(shown)
    assert (
        len(ids.get("fridge", ())) == 1
        and "microwave" not in ids
        and "table" not in ids
    )


def test_a_microwave_detection_on_a_confirmed_fridge_starts_no_track():
    """Once the fridge is confirmed, frames that call it only a microwave (no fridge box in that frame, so
    _fridge_wins cannot see it) are dropped by _on_fridge: no microwave track, even an unconfirmed one, after any
    update."""
    fridge = BENCH_FRIDGE
    k = [0]

    def dets(objs):
        k[0] += 1
        if objs[0] is None:
            return []
        kind = "refrigerator" if k[0] <= 20 else "microwave"
        return [dict(kind=kind, score=0.7, box=objs[0][0], mask=objs[0][1])]

    def check(tr):
        if k[0] > 20:
            assert [x.group for x in tr.tracks if x.confirmed] == ["fridge"]
            assert not [x for x in tr.tracks if x.group == "microwave"]

    run_dets([fridge], dets, after=check)


def test_an_unconfirmed_fridge_track_drops_no_microwave_detection():
    """One false fridge detection over a real microwave starts an unconfirmed fridge track there; the microwave's
    detections still reach its track (only a confirmed fridge wins)."""
    tr, _ = run([MICROWAVE], ["microwave"])
    (mw,) = [x for x in tr.tracks if x.group == "microwave" and x.confirmed]
    import copy

    false_fridge = copy.copy(mw)
    false_fridge.id, tr.next_id = tr.next_id, tr.next_id + 1
    false_fridge.group, false_fridge.hist = "fridge", {}
    false_fridge.confirmed, false_fridge.p_exist, false_fridge.hits = False, 0.5, 1
    t0 = 20.0
    false_fridge.first_t = false_fridge.last_hit_t = t0
    false_fridge.lo, false_fridge.hi = mw.lo - 0.1, mw.hi + 0.1
    tr.tracks.append(false_fridge)
    hits = mw.hits
    T = T_odom_cam(0.0)
    D, objs = render_scene(T, [MICROWAVE])
    for n in range(3):  # within birth_window_s, so the false track is still there
        tr.update(
            t0 + n / 5,
            T,
            D,
            [dict(kind="microwave", score=0.7, box=objs[0][0], mask=objs[0][1])],
        )
        assert false_fridge in tr.tracks and not false_fridge.confirmed
    assert mw.hits == hits + 3


def test_a_microwave_track_on_a_fridge_is_dropped():
    """Frames that call the fridge only a microwave start a microwave track before the fridge is confirmed; once the
    fridge is, the microwave track on it goes."""
    fridge = BENCH_FRIDGE
    k = [0]

    def dets(objs):
        k[0] += 1
        if objs[0] is None:
            return []
        kind = "microwave" if k[0] <= 6 else "refrigerator"
        return [dict(kind=kind, score=0.7, box=objs[0][0], mask=objs[0][1])]

    tr, _ = run_dets([fridge], dets)
    assert [x.group for x in tr.tracks if x.confirmed] == ["fridge"]


def test_a_microwave_beside_a_fridge_stays():
    tr, shown = run(
        [FRIDGE, MICROWAVE, TABLE], ["refrigerator", "microwave", "dining table"]
    )
    ids = ids_by_label(shown)
    assert len(ids["fridge"]) == 1 and len(ids["microwave"]) == 1


def test_a_microwave_on_a_counter_in_front_of_a_fridge_stays():
    """The microwave's image box is inside the fridge's behind it, but nearer: it is a microwave, and its counter stays."""
    fridge = (np.array([2.6, -1.0, 0.0]), np.array([3.0, 0.5, 1.7]))
    tr, shown = run(
        [fridge, TABLE, MICROWAVE], ["refrigerator", "dining table", "microwave"]
    )
    # the case: the microwave's box mostly inside the fridge's in the image
    D, objs = render_scene(T_odom_cam(0.0), [fridge, TABLE, MICROWAVE])
    assert containment(objs[2][0], objs[0][0]) > tr.p["fridge_wins_contain"]
    ids = ids_by_label(shown)
    assert len(ids["fridge"]) == 1 and len(ids["microwave"]) == 1
    assert [x for x in tr.tracks if x.surface is not None]  # its counter


def test_a_microwave_on_top_of_a_fridge_stays():
    """A microwave standing on a fridge: inside its footprint, but above it, so not the fridge."""
    on_top = (np.array([2.05, 0.35, 0.9]), np.array([2.4, 0.75, 1.2]))
    tr, shown = run([FRIDGE, on_top], ["refrigerator", "microwave"])
    ids = ids_by_label(shown)
    assert len(ids["fridge"]) == 1 and len(ids["microwave"]) == 1
    mw = next(x for x in tr.tracks if x.group == "microwave")
    assert mw.confirmed and mw.p_exist > 0


def test_two_microwaves_on_one_counter_grow_one_steady_counter():
    """Each microwave's table_reach_m cut alone gave the counter a different box, and the box switched between them
    as the two took turns regrowing it. The counter is the cells within reach of either."""
    long_counter = (np.array([1.6, -2.5, 0.0]), np.array([2.4, 2.5, 0.75]))
    mw2 = (MICROWAVE[0] + [0, 1.2, 0], MICROWAVE[1] + [0, 1.2, 0])
    tr = Odom3DTracker(K, W, H, {"table_source": "under_microwave"})
    boxes = []
    for k, t, yaw in sweep(n=270):
        T = T_odom_cam(yaw)
        D, objs = render_scene(T, [long_counter, MICROWAVE, mw2])
        if k % 3:
            continue
        kinds = ["dining table", "microwave", "microwave"]
        tr.update(
            t,
            T,
            D,
            [
                dict(kind=kinds[n], score=0.7, box=o[0], mask=o[1])
                for n, o in enumerate(objs)
                if o is not None
            ],
        )
        mws = [x for x in tr.tracks if x.group == "microwave" and x.confirmed]
        counters = [x for x in tr.tracks if x.surface is not None]
        if t > 12.0:  # both confirmed, both seen through a full sweep
            assert len(mws) == 2 and len(counters) == 1
            boxes.append(np.round(np.r_[counters[0].lo[:2], counters[0].hi[:2]], 2))
    boxes = np.array(boxes)
    # it grows as the sweep shows more of the counter, but never jumps back to one microwave's cut
    assert np.all(np.diff(boxes[:, 1]) <= 0.031) and np.all(
        np.diff(boxes[:, 3]) >= -0.031
    )
    lo_y, hi_y = boxes[-1][1], boxes[-1][3]
    assert lo_y < MICROWAVE[0][1] - 0.3 and hi_y > mw2[1][1] + 0.3


def test_no_counter_unless_the_depth_shows_it_under_the_microwave():
    """A microwave in a wall (an oven) with a desk 15 cm in front at its bottom's height: the desk does not reach the
    microwave, so it is not its counter."""
    oven = (np.array([2.3, -0.6, 0.75]), np.array([2.6, -0.15, 1.05]))
    wall = (np.array([2.6, -1.5, 0.0]), np.array([2.7, 1.0, 2.0]))
    desk = (np.array([1.4, -0.8, 0.0]), np.array([2.15, 0.1, 0.75]))
    tr, _ = run(
        [oven, wall, desk],
        ["microwave", "dining table", "dining table"],
        params={"table_source": "under_microwave"},
    )
    assert [x.group for x in tr.tracks if x.confirmed] == [
        "microwave"
    ]  # the oven is a confirmed microwave ...
    assert not [x for x in tr.tracks if x.surface is not None]  # ... with no counter


def test_the_counter_stops_table_reach_m_from_the_microwave():
    long_counter = (np.array([1.6, -2.5, 0.0]), np.array([2.4, 2.5, 0.75]))
    tr, _ = run(
        [long_counter, MICROWAVE],
        ["dining table", "microwave"],
        params={"table_source": "under_microwave"},
    )
    (counter,) = [x for x in tr.tracks if x.surface is not None]
    mw = next(x for x in tr.tracks if x.group == "microwave")
    reach = tr.p["table_reach_m"] + 0.03
    assert counter.lo[1] >= mw.lo[1] - reach and counter.hi[1] <= mw.hi[1] + reach


def test_a_counter_without_its_microwave_goes_and_duplicates_merge():
    tr, _ = run(
        [TABLE, MICROWAVE],
        ["dining table", "microwave"],
        params={"table_source": "under_microwave"},
    )
    (counter,) = [x for x in tr.tracks if x.surface is not None]
    # a second counter table over the same counter (as grown before a microwave's id changed): merged into the older
    dup = Track_copy(counter, tr.next_id)
    tr.next_id += 1
    dup.hi = dup.hi + [0, 0, 0.05]
    tr.tracks.append(dup)
    tr._tables_under_microwaves(1e6)
    assert [x.id for x in tr.tracks if x.surface is not None] == [counter.id]
    # its microwave gone (dropped as a fridge, or merged away), with no other microwave on it: the counter goes
    tr.tracks = [x for x in tr.tracks if x.group != "microwave"]
    tr._tables_under_microwaves(2e6)
    assert not [x for x in tr.tracks if x.surface is not None]


def Track_copy(tr, new_id):
    import copy

    c = copy.copy(tr)
    c.id, c.surface = new_id, dict(tr.surface, microwave=-1)
    c.lo, c.hi = tr.lo.copy(), tr.hi.copy()
    return c


def _desk_tracker(scene, kinds, stripes=0.0, setup=None, at=(0.0, 0.0)):
    """A tracker that has seen `scene` (a desk first) through the sweep, and the last frame's T, depth and dets.
    stripes: amplitude (m) of diagonal depth bands, as the scene camera shows on a bare table at a grazing view.
    setup(tracker) runs before the first update. at: where the camera (and so the scene, given relative to it) is in
    odom."""
    tr = Odom3DTracker(K, W, H)
    if setup:
        setup(tr)
    last = None
    off = np.r_[at, 0.0]
    scene = [(b[0] + off, b[1] + off, *b[2:]) for b in scene]
    for k, t, yaw in sweep():
        T = T_odom_cam(yaw, *at)
        D, objs = render_scene(T, scene)
        if stripes:
            v, u = np.mgrid[0:H, 0:W]
            band = stripes * np.sin((u + 2 * v) / 9.0)
            D = np.where(D > 0, D * (1 + band / np.maximum(D / 1000.0, 0.1)), 0).astype(
                np.uint16
            )
        dets = [
            dict(kind=kinds[n], score=0.7, box=o[0], mask=o[1])
            for n, o in enumerate(objs)
            if o is not None
            and kinds[n] is not None  # None: in the depth, never detected
        ]
        if k % 3 == 0:
            tr.update(t, T, D, dets)
        last = (T, D, dets, objs)
    return tr, last


def test_table_clear_is_the_empty_top_despite_depth_stripes():
    """An empty desk seen through +-2.5 cm depth bands: almost all of its seen top is clear (a fixed 1.5 cm cut called
    much of it an obstacle)."""
    tr, (T, D, dets, objs) = _desk_tracker([DESK2], ["dining table"], stripes=0.025)
    (tb,) = tr.table_clear(T, D, dets)
    assert tb["top"].sum() > 2000
    assert tb["clear"].sum() > 0.9 * tb["top"].sum()


def test_table_clear_leaves_out_what_stands_on_it():
    tr, (T, D, dets, objs) = _desk_tracker([DESK2, BOWL], ["dining table", "bowl"])
    (tb,) = tr.table_clear(T, D, dets)
    bowl_px = objs[1][1]
    assert not (tb["clear"] & bowl_px).any() and not (tb["top"] & bowl_px).any()
    assert tb["clear"].sum() > 0.8 * tb["top"].sum()  # the rest of the top is clear
    # no clear point within clear_margin_m (less a grid cell) of the bowl's visible surface, in the floor plane
    from rammp_odom3d.core import transform

    v, u = np.mgrid[0:H, 0:W]
    z = D / 1000.0
    P = transform(
        T,
        np.stack(
            [(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z], -1
        ).reshape(-1, 3),
    )
    P = P.reshape(H, W, 3)
    bowl_xy, clear_xy = P[bowl_px][:, :2], P[tb["clear"]][:, :2]
    d = np.min(
        np.linalg.norm(clear_xy[:, None, :] - bowl_xy[None, ::4, :], axis=2), axis=1
    )
    assert d.min() >= tr.p["clear_margin_m"] - tr.p["clear_cell_m"]


def test_table_clear_leaves_out_the_robot_over_the_table():
    """The arm parked over the desk (an undetected box 40-50 cm above the top, gen_1_5's wrist): odom3d marks the
    top under it not clear, as anything above the top. Given the arm's links as `robot`, its points are not an
    obstacle, and the top under it is clear again. Low down (the gripper beside a cup nobody detected) everything
    still counts: the cup stays an obstacle."""
    arm = (
        np.array([2.0, -0.35, DESK_TOP + 0.40]),
        np.array([2.1, -0.25, DESK_TOP + 0.50]),
    )
    tr, (T, D, dets, objs) = _desk_tracker(
        [DESK2, BOWL, arm, CUP], ["dining table", "bowl", None, None]
    )
    links = np.array([[2.05, -0.40, DESK_TOP + 0.45], [2.05, -0.20, DESK_TOP + 0.45]])
    (without,) = tr.table_clear(T, D, dets)
    (with_robot,) = tr.table_clear(T, D, dets, robot=[links])
    from rammp_odom3d.core import transform

    v, u = np.mgrid[0:H, 0:W]
    z = D / 1000.0
    P = transform(
        T,
        np.stack(
            [(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z], -1
        ).reshape(-1, 3),
    )
    xy = P.reshape(H, W, 3)[..., :2]
    under = (np.abs(xy[..., 0] - 2.05) < 0.07) & (np.abs(xy[..., 1] + 0.30) < 0.07)
    assert (
        without["top"] & ~without["clear"] & under
    ).sum() > 20  # the arm made it not clear
    assert not (with_robot["top"] & ~with_robot["clear"] & under).any()
    assert with_robot["clear"].sum() > without["clear"].sum()
    beside_cup = (np.abs(xy[..., 0] - 1.935) < 0.06) & (
        np.abs(xy[..., 1] - 0.105) < 0.06
    )
    gripper = np.array(
        [[1.935, -0.05, DESK_TOP + 0.12], [1.935, 0.25, DESK_TOP + 0.12]]
    )
    (low,) = tr.table_clear(T, D, dets, robot=[gripper])
    assert (without["top"] & ~without["clear"] & beside_cup).sum() > 5
    assert (low["clear"] == without["clear"]).all()


def test_near_robot_is_the_distance_to_the_nearest_segment():
    """_near_robot against the plain point-to-segment distance, for points near the segments and far outside the box
    round them (those it drops before measuring)."""
    segs = np.array([[[0.0, 0, 0], [0.3, 0, 0.2]], [[0.3, 0, 0.2], [0.3, 0.4, 0.2]]])
    Q = np.random.default_rng(0).uniform(-1.5, 1.5, (4000, 3))

    def dist(q, a, b):
        t = np.clip((q - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
        return np.linalg.norm(q - (a + t * (b - a)))

    want = np.array([min(dist(q, a, b) for a, b in segs) < 0.25 for q in Q])
    assert want.any() and not want.all()
    assert (Odom3DTracker._near_robot(Q, segs, 0.25) == want).all()


def test_a_weak_whole_image_mask_does_not_hide_the_top():
    """A 0.10 "refrigerator" whose mask covers the whole image (bag 2026-12-04_175006) is not on the table: the top
    stays seen and clear. A confident bowl's mask still counts."""
    tr, (T, D, dets, objs) = _desk_tracker([DESK2], ["dining table"])
    (want,) = tr.table_clear(T, D, dets)
    junk = dict(
        kind="refrigerator",
        score=0.10,
        box=np.array([0, 0, W - 1, H - 1.0]),
        mask=np.ones((H, W), bool),
    )
    weak_bowl = dict(kind="bowl", score=0.12, box=junk["box"], mask=junk["mask"])
    (tb,) = tr.table_clear(T, D, dets + [junk, weak_bowl])
    assert (
        tb["top"].sum() == want["top"].sum()
        and tb["clear"].sum() == want["clear"].sum()
    )
    bowl = dict(kind="bowl", score=0.7, box=junk["box"], mask=junk["mask"])
    assert not tr.table_clear(
        T, D, dets + [bowl]
    )  # a confident mask over all of it: no top seen


def test_table_clear_has_no_pixel_without_depth():
    tr, (T, D, dets, objs) = _desk_tracker([DESK2], ["dining table"])
    D = D.copy()
    D[200:260, 250:350] = 0
    (tb,) = tr.table_clear(T, D, dets)
    assert not tb["top"][200:260, 250:350].any()


def test_cut_box_near_a_known_microwave_starts_no_second_one():
    # close up, a box cut by the image side lifts to a biased centre that can miss the track's gate
    # (bag 2026-12-05_113842: 0.67 m off, a second microwave). It is that microwave seen in part.
    tr, _ = run([MICROWAVE], ["microwave"], params={"table_source": "detector"})
    assert [x.id for x in tr.tracks if x.group == "microwave" and x.confirmed] == [1]
    # where the microwave's biased centre landed: 0.7 m beside it, cut by the image's left side. Without the rule this
    # is confirmed as microwave 2 (cut_birth_hits)
    ghost = (MICROWAVE[0] + [0, 0.7, 0], MICROWAVE[1] + [0, 0.7, 0])
    t0 = 10.0
    for n in range(30):
        T = T_odom_cam(-0.7)
        D, objs = render_scene(T, [ghost])
        assert objs[0] is not None and objs[0][0][0] == 0  # cut by the left side
        tr.update(
            t0 + n / 5,
            T,
            D,
            [dict(kind="microwave", score=0.9, box=objs[0][0], mask=objs[0][1])],
        )
    assert sorted(x.id for x in tr.tracks if x.group == "microwave") == [1]


# --------------------------------------------------------------------------- turned boxes
YAW30 = np.radians(30)
# a 0.8 x 1.2 m desk turned 30 deg, and a cup and a bowl on it turned with it
DESK30 = (DESK2[0], DESK2[1], YAW30)


def _on_desk30(du, dv, sx, sy, h):
    """A box standing on DESK30 at (du, dv) from its centre along the desk's own axes, size sx x sy x h."""
    c = (DESK2[0][:2] + DESK2[1][:2]) / 2
    ca, sa = np.cos(YAW30), np.sin(YAW30)
    x, y = c[0] + ca * du - sa * dv, c[1] + sa * du + ca * dv
    return (
        np.array([x - sx / 2, y - sy / 2, DESK_TOP]),
        np.array([x + sx / 2, y + sy / 2, DESK_TOP + h]),
        YAW30,
    )


CUP30 = _on_desk30(
    -0.1, -0.25, 0.08, 0.14, 0.10
)  # a mug seen long side on: its box is not square


def test_a_turned_table_gets_its_yaw_and_size():
    """The desk's box is turned as the desk lies (from its top in the depth), at the desk's size: axis-aligned it was
    1.3 x 1.4 m round a 0.8 x 1.2 m desk."""
    tr, (T, D, dets, objs) = _desk_tracker([DESK30], ["dining table"])
    (tb,) = [x for x in tr.tracks if x.group == "table" and x.confirmed]
    c, size, yaw = tr.box(tb)
    assert abs(np.degrees(wrap90(yaw - YAW30))) < 3
    # the size along the box's axes: 0.8 x 1.2 (or the same turned by 90 deg)
    assert sorted(np.round(size[:2], 1)) == pytest.approx([0.8, 1.2], abs=0.11)
    assert np.hypot(*(c[:2] - (DESK2[0][:2] + DESK2[1][:2]) / 2)) < 0.1
    (o,) = [
        o for o in tr.render(0.0, T, D, include_out_of_view=True) if o["tid"] == tb.id
    ]
    assert o["yaw"] == pytest.approx(yaw) and np.allclose(o["size"], size)


def test_things_on_a_turned_table_are_turned_with_it():
    """A cup on the turned desk takes the desk's yaw, and its box is the cup's own size along the desk's axes (axis-
    aligned it was the cup's turned footprint's bounding box)."""
    tr, _ = _desk_tracker([DESK30, CUP30], ["dining table", "cup"])
    (tb,) = [x for x in tr.tracks if x.group == "table" and x.confirmed]
    (cup,) = [x for x in tr.tracks if x.group == "small" and x.confirmed]
    _, size, yaw = tr.box(cup)
    assert yaw == tr.box(tb)[2]
    # its long side along the desk's axis it lies along (0.14 m), its short side 0.08 m; the depth sees the front faces
    ca, sa = np.cos(yaw - YAW30), np.sin(yaw - YAW30)
    want = np.abs(np.array([[ca, sa], [sa, ca]])) @ np.array([0.08, 0.14])
    assert np.all(np.abs(size[:2] - want) < 0.03), (size, want)


def test_an_object_off_the_table_stays_axis_aligned():
    """A box on the floor beside the turned desk is not on it: yaw 0."""
    floor_box = (np.array([1.7, 0.9, 0.0]), np.array([1.9, 1.1, 0.3]))
    tr, _ = _desk_tracker([DESK30, floor_box], ["dining table", "microwave"])
    for x in tr.tracks:
        if x.group == "microwave":
            assert x.yaw == 0.0


def test_a_turned_counter_and_its_microwave_share_the_counter_yaw():
    """The counter (from the depth under the microwave) is turned as it lies, and the microwave on it with it."""
    yaw = np.radians(20)
    counter = (np.array([1.6, -1.0, 0.0]), np.array([2.4, 0.1, 0.75]), yaw)
    c = (counter[0][:2] + counter[1][:2]) / 2
    mw_c = c + 0.15 * np.array([np.cos(yaw), np.sin(yaw)])
    mw = (
        np.r_[mw_c - [0.15, 0.22], 0.75],
        np.r_[mw_c + [0.15, 0.22], 1.05],
        yaw,
    )
    tr, _ = run(
        [counter, mw],
        ["dining table", "microwave"],
        params={"table_source": "under_microwave"},
    )
    (tb,) = [x for x in tr.tracks if x.surface is not None]
    (m,) = [x for x in tr.tracks if x.group == "microwave" and x.confirmed]
    assert abs(np.degrees(wrap90(tr.box(tb)[2] - yaw))) < 4
    assert tr.box(m)[2] == tr.box(tb)[2]


def test_table_clear_covers_the_turned_top_and_nothing_beside_it():
    """table_clear's footprint is the turned desk: its top is found, and no top pixel lies off the desk -- not even on a
    stool top at the desk's height beside it, inside the desk's axis-aligned box (which counted it as the desk)."""
    stool = (np.array([1.39, -0.68, 0.0]), np.array([1.55, -0.52, DESK_TOP]))
    tr, (T, D, dets, objs) = _desk_tracker([DESK30, stool], ["dining table", None])
    (tb,) = [x for x in tr.tracks if x.group == "table" and x.confirmed]
    assert (
        abs(np.degrees(wrap90(tr.box(tb)[2] - YAW30))) < 3
    )  # the stool does not turn the desk's box
    (tb,) = tr.table_clear(T, D, dets)
    v, u = np.nonzero(tb["top"])
    z = D[v, u] / 1000.0
    P = (
        np.stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z], 1)
        @ T[:3, :3].T
        + T[:3, 3]
    )
    c = (DESK2[0][:2] + DESK2[1][:2]) / 2
    ca, sa = np.cos(YAW30), np.sin(YAW30)
    du = (P[:, 0] - c[0]) * ca + (P[:, 1] - c[1]) * sa
    dv = -(P[:, 0] - c[0]) * sa + (P[:, 1] - c[1]) * ca
    assert len(P) > 1000
    assert np.all((np.abs(du) < 0.4 + 0.03) & (np.abs(dv) < 0.6 + 0.03))


def _strip_desk(at=(0.0, 0.0)):
    """The turned desk (a top on legs) with the support grid showing only its near 0.2 m, the camera at `at`."""
    c0 = (DESK2[0][:2] + DESK2[1][:2]) / 2 + np.asarray(at)

    def strip_only(tr):
        real = tr.support.surface_at

        def surface_at(*a, **k):
            s = real(*a, **k)
            if s is None:
                return None
            ca, sa = np.cos(YAW30), np.sin(YAW30)
            du = (s["cells"][:, 0] - c0[0]) * ca + (s["cells"][:, 1] - c0[1]) * sa
            cells = s["cells"][du < -0.2]  # the near 0.2 m of the 0.8 m desk
            if len(cells) < 20:
                return None
            return dict(
                s,
                cells=cells,
                lo=cells.min(0),
                hi=cells.max(0),
                area=len(cells) * 0.03**2,
            )

        tr.support.surface_at = surface_at

    # a top on legs (a solid block shows mostly its front face): the detection's depth spans the top
    top = (np.r_[DESK2[0][:2], DESK_TOP - 0.04], DESK2[1], YAW30)
    tr, _ = _desk_tracker([top], ["dining table"], setup=strip_only, at=at)
    (tb,) = [x for x in tr.tracks if x.group == "table" and x.confirmed]
    return tr, tb


def test_a_far_table_seen_as_a_strip_of_top_keeps_its_detected_extent():
    """From across the room the depth shows only a strip of a table's top (2026-12-05_110543: 0.38 m of a ~0.7 m
    table); the box spans the detections' extent in the top's frame too, so it does not shrink to the strip."""
    tr, tb = _strip_desk()
    _, size, yaw = tr.box(tb)
    assert abs(np.degrees(wrap90(yaw - YAW30))) < 4
    assert min(tb.ground["uhi"] - tb.ground["ulo"]) < 0.35  # the strip
    assert (
        sorted(size[:2])[0] > 0.5
    )  # the box: well past the strip, toward the 0.8 m (0.29 m without the extent)


def test_the_detected_extent_does_not_grow_far_from_the_odom_origin():
    """The detections' extent is kept about a point on the table: about the odom origin, each refit's small turn of
    the yaw moved it by the table's distance from there, and the box grew (the same desk 12 m out)."""
    sizes = {}
    for at in ((0.0, 0.0), (12.0, -9.0)):
        tr, tb = _strip_desk(at)
        sizes[at] = np.sort(tr.box(tb)[1][:2])
    assert np.all(np.abs(sizes[(12.0, -9.0)] - sizes[(0.0, 0.0)]) < 0.05), sizes


def test_a_table_near_45_degrees_keeps_its_yaw_and_size():
    """Refits either side of 45 deg: wrapped into [-45, 45) each time, the yaw flipped by 90 deg, and the kept
    detected extent (in the old frame) made the box ~3 m."""
    tr = Odom3DTracker(K, W, H)
    old = np.radians(44.0)
    cells = np.array(
        [[x, y] for x in np.arange(-0.6, 0.6, 0.03) for y in np.arange(-0.4, 0.4, 0.03)]
    )
    a = np.radians(
        46
    )  # the rectangle turned 46 deg: the fit reads -44 deg, the same rectangle
    turned = cells @ np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]).T
    new = tr._refit_yaw(
        old, turned
    )  # the fit says -44 deg (= 46 deg); the yaw moves half way: 45 deg, not -45
    assert np.degrees(new) == pytest.approx(45.0, abs=0.6)
    desk45 = (DESK2[0], DESK2[1], np.radians(45))
    tr, _ = _desk_tracker([desk45], ["dining table"])
    (tb,) = [x for x in tr.tracks if x.group == "table" and x.confirmed]
    assert sorted(np.round(tr.box(tb)[1][:2], 1)) == pytest.approx([0.8, 1.2], abs=0.11)


def test_main_blob_joins_what_the_support_grid_joins():
    """A top with 1-cell gaps (a parked camera's) is one table, as the support grid joined it; a stool 3 cells away
    is not."""
    from rammp_odom3d.core import main_blob

    res = 0.03
    top = (
        np.array([[i, j] for i in range(30) for j in range(20) if i % 5 != 4]) * res
        + res / 2
    )  # a gap every 5 cells
    assert len(main_blob(top, res, bridge=2)) == len(top)
    stool = (
        np.array([[i, j] for i in range(33, 36) for j in range(3)]) * res + res / 2
    )  # 3 empty cells between
    assert len(main_blob(np.vstack([top, stool]), res, bridge=2)) == len(top)


def test_an_object_on_a_table_is_axis_aligned_until_measured_along_it():
    """An object on a turned table whose size along the table's axes is not measured yet (only seen cut by the image
    side) keeps its axis-aligned size and yaw 0: never the odom-axis size turned by the table's yaw."""
    tr, _ = _desk_tracker([DESK30, CUP30], ["dining table", "cup"])
    (cup,) = [x for x in tr.tracks if x.group == "small" and x.confirmed]
    cup.osize = None
    c, size, yaw = tr.box(cup)
    assert yaw == 0.0 and np.allclose(size, cup.size)


def test_a_strip_of_an_object_at_the_image_side_is_no_miss():
    """With a third of the microwave left at the image side and no detection, it is shown, and the missed detections
    do not wear it out: only an object mostly in view counts a miss."""
    tr = Odom3DTracker(K, W, H)
    yaws = [0.0] * 45 + list(np.linspace(0.0, 0.55, 15)) + [0.55] * 60
    for k, yaw in enumerate(yaws):
        t = k / 15.0
        T = T_odom_cam(yaw, x=1.0)
        D, objs = render_scene(T, [MICROWAVE])
        dets = [
            dict(kind="microwave", score=0.8, box=o[0], mask=o[1])
            for o in objs
            if o is not None
        ]
        if k % 3 == 0:
            tr.update(t, T, D, dets if k < 60 else [])  # not detected once cut
    (mw,) = [x for x in tr.tracks if x.group == "microwave"]
    assert mw.p_exist >= 0.8
    assert any(o["label"] == "microwave" for o in tr.render(t, T, D))


def test_table_clear_skips_a_table_render_hides():
    """A confirmed table whose p_exist fell below show_p (not shown) gets no masks."""
    tr, (T, D, dets, objs) = _desk_tracker([DESK2], ["dining table"])
    (tb,) = [x for x in tr.tracks if x.group == "table" and x.confirmed]
    assert tr.table_clear(T, D, dets)
    tb.p_exist = tr.p["show_p"] / 2
    assert not tr.table_clear(T, D, dets)


# ----------------------------------------------------------------------------- the fork holder (YOLO supplement)
HOLDER = (
    np.array([1.95, -0.32, DESK_TOP]),
    np.array([2.05, -0.25, DESK_TOP + 0.15]),
)  # 10 x 7 cm, its lip 15 cm over the table, 15 cm beside the bowl


def test_a_fork_holder_beside_the_bowl_and_cup_is_its_own_track():
    def dets(objs):
        out = bowl_and_cup([objs[0], objs[1], objs[2]])
        if objs[3] is not None:
            out.append(
                dict(kind="fork holder", score=0.7, box=objs[3][0], mask=objs[3][1])
            )
        return out

    _, shown = run_dets([DESK2, BOWL, CUP, HOLDER], dets)
    ids = ids_by_label(shown)
    assert {k: len(v) for k, v in ids.items() if k != "table"} == {
        "food container": 1,
        "drink cup": 1,
        "fork holder": 1,
    }


def test_a_cup_detection_on_the_fork_holder_is_the_holder():
    """A COCO detector calls the holder, or the fork block in its top half, a cup: no drink cup track there, from the
    frames the holder is also detected in and, once its track is confirmed, from the frames it is not."""

    def dets_at(k):
        def dets(objs):
            h = objs[1]
            if h is None:
                return []
            box, m = h
            top = box.copy()
            top[3] = box[1] + 0.5 * (box[3] - box[1])
            tm = np.zeros_like(m)
            tm[int(top[1]) : int(top[3]) + 1, int(top[0]) : int(top[2]) + 1] = True
            out = [dict(kind="cup", score=0.5, box=top, mask=tm & m)]
            if (
                k[0] % 2 == 0
            ):  # the high-threshold holder detection misses every other frame
                out.append(dict(kind="fork holder", score=0.7, box=box, mask=m))
            k[0] += 1
            return out

        return dets

    _, shown = run_dets([DESK2, HOLDER], dets_at([0]))
    ids = ids_by_label(shown)
    assert len(ids.get("fork holder", ())) == 1 and "drink cup" not in ids


def test_without_holder_detections_a_cup_there_is_still_a_cup():
    """The supplement off: the same cup detections make a drink cup track, as before."""

    def dets(objs):
        h = objs[1]
        return [] if h is None else [dict(kind="cup", score=0.5, box=h[0], mask=h[1])]

    _, shown = run_dets([DESK2, HOLDER], dets)
    assert len(ids_by_label(shown).get("drink cup", ())) == 1


def test_one_cup_from_two_detectors_in_one_frame_is_one_track():
    """The YOLO supplement drops the primary's box when they overlap; odom3d's own per-group NMS covers a pair that
    slips through (two boxes of one cup, a few pixels apart)."""

    def dets(objs):
        c = objs[1]
        if c is None:
            return []
        shifted = c[0] + np.array([2.0, -2.0, 2.0, -2.0])
        return [
            dict(kind="cup", score=0.9, box=c[0], mask=c[1]),
            dict(kind="cup", score=0.2, box=shifted, mask=c[1]),
        ]

    _, shown = run_dets([DESK2, CUP], dets)
    assert len(ids_by_label(shown).get("drink cup", ())) == 1


def test_a_cup_2_cm_beside_the_fork_holder_stays_a_cup():
    cup = (
        np.array([1.96, -0.23, DESK_TOP]),
        np.array([2.03, -0.16, DESK_TOP + 0.10]),
    )  # 2 cm from the holder's side

    def dets(objs):
        out = []
        if objs[1] is not None:
            out.append(
                dict(kind="fork holder", score=0.7, box=objs[1][0], mask=objs[1][1])
            )
        if objs[2] is not None:
            out.append(dict(kind="cup", score=0.5, box=objs[2][0], mask=objs[2][1]))
        return out

    _, shown = run_dets([DESK2, HOLDER, cup], dets)
    ids = ids_by_label(shown)
    assert len(ids.get("fork holder", ())) == 1 and len(ids.get("drink cup", ())) == 1


def test_holder_wins_drops_a_cup_on_the_holder_never_a_bowl_round_it():
    """_holder_wins on measurements at one depth: the cup inside the holder's box goes; a bowl whose box holds the
    holder's (the holder in front of it) stays, and so does a cup nearer the camera than the holder."""
    tr = Odom3DTracker(K, W, H)

    def m(group, kind, box, z):
        c = np.array([2.0, 0.0, 0.8])
        return dict(
            group=group,
            kind=kind,
            box=np.array(box, float),
            z=z,
            c=c,
            lo=c - 0.05,
            hi=c + 0.05,
        )

    holder = m("holder", "fork holder", [300, 100, 340, 180], 1.0)
    on = m("small", "cup", [305, 100, 335, 140], 1.0)
    bowl = m("small", "bowl", [280, 90, 400, 200], 1.0)
    front = m("small", "cup", [305, 100, 335, 140], 0.8)
    front["c"] = np.array([1.8, 0.0, 0.8])
    kept = tr._holder_wins([holder, on, bowl, front])
    assert [x["kind"] for x in kept] == ["fork holder", "bowl", "cup"] and kept[
        2
    ] is front
