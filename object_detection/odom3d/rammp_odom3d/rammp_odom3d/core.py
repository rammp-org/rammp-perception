"""odom3d: world-anchored 3D object tracking from 2D detections + aligned depth + odometry (no ROS, numpy/scipy only).

The demo objects (fridge, microwave, table, cups/containers) are static or nearly so. Instead of tracking boxes in
pixels (which breaks under camera rotation), each object is tracked in the odom frame and re-projected into every
camera frame from the current camera pose. The detector only confirms and corrects tracks, so:
  * ids are stable through rotations, missed detections, label flips and the object leaving view (tracks go
    dormant instead of being deleted, and a later detection revives the same id),
  * boxes are drawn at camera rate even when the detector runs slower, and detector latency is compensated,
  * label noise inside a class group (bowl<->cup, refrigerator<->tv) never changes an id.

Inputs per detector result (update) and per camera frame (render):
  t            stamp [s]
  T_odom_cam   4x4, camera optical frame -> odom (z up, z = 0 on the floor)
  depth_mm     HxW uint16 depth registered to color, millimetres (0 = invalid); may be None in render()
  dets         list of dict(kind, score, box[x0,y0,x1,y1], mask HxW bool or callable -> mask)
               kind: COCO name: refrigerator | tv | microwave | dining table | bowl | cup | wine glass, or
                     "fork holder" (no COCO class: only a fine-tuned detector reports it)

Tables (table_source "both", the default) come two ways:
  * the counter a confirmed microwave stands on: the horizontal surface under it, found in the depth
    (support.SupportGrid) and grown as more of it comes into view. Its track never decays, since no detection keeps it
    alive. A detector "table" on that counter is the counter, never a second table.
  * any other table the detector sees (a dining table across the room): tracked from its detections like any object,
    then grounded: its top is the support surface under its footprint where the depth has one, and its 3D box runs
    from the floor to that top. The mask's own depth (top, legs and the floor between them) put it in mid-air.
"under_microwave" keeps only the first, "detector" only the detector's tables, ungrounded.

Boxes are gravity-aligned and turned about z by a yaw: a table's from the rectangle of its top in the depth (the
counter's surface cells, a detector table's ground surface), and an object standing on a table takes that table's yaw,
its size measured in that frame. Anything else is axis-aligned in odom (yaw 0). The image box stays the detection's
box carried as a card at the object's depth (the counter's: its visible surface cells): on the Dec 4-5 bags it matched
the next detection better than the 3D box projected (median IoU 0.98 vs 0.89), since the depth sees only the front.

Cups and food containers share one class group, and a food container wins over a cup on it: a box mostly inside a
food container's box (the detector boxes a bowl's rim again, and calls it a cup too) is that container, and a cup
track on a container track is merged into the container.

The fork holder (reported only by the optional fine-tuned YOLO supplement) is a group of its own, so it never trades
ids or labels with a cup or a food container, and it wins over a cup on it: a cup or container box on a holder box at
the same depth, or one whose 3D centre is inside a confirmed holder track's box, is the holder.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion, label
from scipy.optimize import linear_sum_assignment

from .support import SupportGrid

# kind -> class group. A label flip inside a group never changes a track's id.
GROUP = {
    "refrigerator": "fridge",
    "tv": "fridge",
    "microwave": "microwave",
    "dining table": "table",
    "bowl": "small",
    "cup": "small",
    "wine glass": "small",
    # its own group: never merged with, nor relabelled as, a cup or a food container
    "fork holder": "holder",
}
LARGE = ("fridge", "microwave", "table")
# kind -> published label (rammp classes.yaml). 'tv' is only ever evidence for a fridge.
KIND_LABEL = {
    "refrigerator": "fridge",
    "tv": "fridge",
    "microwave": "microwave",
    "dining table": "table",
    "bowl": "food container",
    "cup": "drink cup",
    "wine glass": "drink cup",
    "fork holder": "fork holder",
}
GROUP_LABEL = {
    "fridge": "fridge",
    "microwave": "microwave",
    "table": "table",
    "holder": "fork holder",
}  # "small": by vote

DEFAULTS = dict(
    min_det_score=0.10,  # detections below this are ignored entirely
    # starting a track: a score above the class threshold, a plausible 3D shape, 3 hits over >= 0.3 s within
    # 1.5 s, and at least one confident hit (CONFIRM_SCORE). Keeping a track needs much less (ByteTrack idea).
    birth_score={
        "fridge": 0.25,
        "microwave": 0.25,
        "table": 0.15,
        "small": 0.25,
        "tv": 0.40,
        "holder": 0.5,  # only a fine-tuned detector reports it, and only above its own high threshold (0.6)
    },
    confirm_score={
        "fridge": 0.5,
        "microwave": 0.5,
        "table": 0.3,
        "small": 0.35,
        "holder": 0.6,
    },
    birth_hits=3,
    cut_birth_hits=6,  # a track started from a detection cut by the image side needs this many hits instead
    birth_min_span_s=0.3,
    birth_window_s=1.5,
    gate_m={
        "fridge": 0.25,
        "microwave": 0.2,
        "table": 0.3,
        "small": 0.12,
        "holder": 0.12,
    },
    show_p=0.35,
    dormant_p=0.05,
    decay={
        "fridge": 0.93,
        "microwave": 0.93,
        "table": 0.95,
        "small": 0.85,
        # seen only above a high threshold, so missed more often than a cup: decays more slowly
        "holder": 0.9,
    },  # per missed-while-visible update
    q_pos={
        "fridge": 0.002,
        "microwave": 0.003,
        "table": 0.002,
        "small": 0.02,
        "holder": 0.02,
    },  # m^2/s random walk
    billboard_alpha=0.5,
    # the holder: about 0.10 x 0.07 m, its lip ~0.15 m over the table
    depth_band={
        "fridge": 0.6,
        "microwave": 0.35,
        "table": 1.0,
        "small": 0.12,
        "holder": 0.15,
    },
    max_size={
        "fridge": 1.4,
        "microwave": 0.8,
        "table": 2.5,
        "small": 0.45,
        "holder": 0.4,
    },
    max_range_m=5.0,
    # small objects: a box at least this much inside another's (smaller over larger) is that object again; the
    # larger box is kept, a food container if either says so (bag cheese-stab-20261205-175030: the bowl's rim, boxed
    # again and called a cup too, became the container track at 8 cm, and the whole bowl a new container every few s)
    small_contain=0.6,
    small_contain_dz_m=0.05,  # ... and only at the same depth: a cup in front of the bowl is a cup
    small_merge_m=0.10,  # a small track this close to a food container (or half its size) in the floor plane is part of it
    # tables: "both" (the counter under a confirmed microwave, from depth, and the detector's other tables, grounded),
    # "under_microwave" (the counter only) or "detector" (the detector's tables only, ungrounded)
    table_source="both",
    table_margin_m=0.30,  # around the microwave's footprint, where its counter is looked for (wide enough to reach past
    # the stereo shadow beside it: with 0.10 the counter beside the microwave joined only after 13 s, bag 2026-12-05_111343)
    table_z_tol_m=0.08,  # the counter's height near the microwave's bottom
    table_thickness_m=0.04,  # drawn box: the top surface and this much below it
    table_min_area_m2=0.04,  # smaller flat patches are noise, not a counter
    table_period_s=1.0,  # a found table is regrown at most this often, a missing one looked for 4x as often
    # the counter must agree with the depth: its surface reaches the microwave's footprint (within table_touch_m), and
    # it keeps only the cells within table_reach_m of that footprint (a fridge cabinet's top, an open
    # door's edge or the arm at counter height joined it before, and a counter 2.2 m long was published)
    table_touch_m=0.06,
    table_reach_m=0.6,
    # a microwave detection or track on a fridge is that fridge: the detector calls the black fridge a microwave, never
    # the other way round (snorlax 2026-12-05: microwave_6748 on fridge_6620's box, and a counter grown under it)
    fridge_wins_contain=0.7,
    fridge_wins_dz_m=0.15,  # ... at the same depth: a microwave on a counter in front of a fridge is a microwave
    table_top_m=(
        0.45,
        1.15,
    ),  # odom z a detector table's top may have; its surface is looked for in this range
    table_on_counter_m=0.15,  # a detector table this close to a counter's height and touching it is that counter
    # table_clear(): which part of each table's top is clear, per depth frame. A depth point is on the top within a
    # tolerance that grows with range (the scene camera's depth on a bare table bands -3..+3 cm at 1 m, seen from the
    # chair: a fixed 1.5 cm called 12 % of an empty table an obstacle); an obstacle is a detected object, a tracked
    # object's box, or a point clearly taller than that noise
    clear_tol_m=0.012,  # on-the-top tolerance near the camera ...
    clear_tol_growth=0.1,  # ... plus this times (range - clear_tol_from_m)^2
    clear_tol_from_m=0.6,
    clear_tol_max_m=0.05,  # ... at most (farther, the legs and the floor under a table would pass)
    clear_min_up=0.8,  # a top point faces up: |normal z| (from the depth) at least this (~37 deg); not a wall's foot
    clear_obstacle_m=0.04,  # a point this far above the top (or 1.5x the tolerance) is something on it
    clear_margin_m=0.02,  # clear = at least this far from any obstacle (consumers add their own footprint)
    clear_cell_m=0.01,
    # the robot's own body (table_clear's `robot`: its links as segments) is not something on the table: a depth point
    # within clear_robot_m of a segment and at least clear_robot_above_m above the top is not an obstacle. gen_1_5: the
    # parked Gen3's wrist, with the ring and cabling round it, stands 12-23 cm off the line through its link origins,
    # 30-50 cm above the table, and marked a patch of the empty table under it not clear. Lower down (the gripper
    # beside a cup) everything still counts
    clear_robot_m=0.25,
    clear_robot_above_m=0.20,
    # oriented boxes: a table's yaw is the smallest rectangle round its top's cells, with this fraction of them trimmed
    # off each side (stray cells, smear); each refit moves the yaw this far toward the new one
    rect_trim=0.01,
    yaw_alpha=0.5,
    draw_trim=0.02,  # an object on a table: its size is its points' extent with this fraction cut off each side
    on_table_m=0.10,  # an object whose bottom is this close to a table's top, over its footprint, stands on it
    support={},  # support.SUPPORT_DEFAULTS overrides
)


# ----------------------------------------------------------------------------- geometry helpers
def transform(T, P):
    return P @ T[:3, :3].T + T[:3, 3]


def iou(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def containment(a, b):
    """Fraction of the smaller box inside the larger."""
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    sa = (a[2] - a[0]) * (a[3] - a[1])
    sb = (b[2] - b[0]) * (b[3] - b[1])
    return inter / max(1e-9, min(sa, sb))


def _area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def aabb_gap(alo, ahi, blo, bhi):
    """Euclidean gap between two axis-aligned boxes (0 if they overlap)."""
    return float(np.linalg.norm(np.maximum(0.0, np.maximum(alo - bhi, blo - ahi))))


def aabb_iou2d(alo, ahi, blo, bhi):
    w = np.maximum(0.0, np.minimum(ahi[:2], bhi[:2]) - np.maximum(alo[:2], blo[:2]))
    inter = w[0] * w[1]
    a = np.prod(np.maximum(ahi[:2] - alo[:2], 1e-3))
    b = np.prod(np.maximum(bhi[:2] - blo[:2], 1e-3))
    return float(inter / (a + b - inter))


def _cells_near(cells, lo, hi, r):
    """Cells (N, 2) within r of the box [lo, hi] (2D)."""
    d = np.maximum(np.maximum(lo - cells, cells - hi), 0.0)
    return np.hypot(d[:, 0], d[:, 1]) <= r


def _inside(p, lo, hi, m=0.05):
    return bool(np.all(p[:2] >= lo[:2] - m) and np.all(p[:2] <= hi[:2] + m))


def _inside3d(p, lo, hi, m=0.05):
    """_inside, and between lo and hi in z too (_inside is the footprint test, 2D on purpose)."""
    return _inside(p, lo, hi, m) and bool(lo[2] - m <= p[2] <= hi[2] + m)


def rot_z(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def wrap90(a):
    """An angle as a rectangle's yaw, in [-45, 45) deg: a rectangle turned by 90 deg is the same rectangle."""
    return (a + np.pi / 4) % (np.pi / 2) - np.pi / 4


def to_yaw_frame(xy, yaw):
    """2D points (N, 2) in the frame turned by yaw: R(yaw)^T xy."""
    c, s = np.cos(yaw), np.sin(yaw)
    return np.column_stack([xy[:, 0] * c + xy[:, 1] * s, -xy[:, 0] * s + xy[:, 1] * c])


def rect_extent(xy, yaw, trim):
    """lo, hi (2,) of points in the yaw frame, trim of them cut off each side."""
    u = to_yaw_frame(xy, yaw)
    return np.percentile(u, 100 * trim, axis=0), np.percentile(
        u, 100 * (1 - trim), axis=0
    )


def rect_fit(xy, trim=0.01):
    """Yaw (in [-45, 45) deg) of the smallest rectangle round 2D points, trim of them cut off each side (a few
    stray cells do not turn it): a 1-degree search, refined to 0.1 degree."""
    xy = np.asarray(xy, dtype=np.float64)
    if len(xy) > 3000:
        xy = xy[:: len(xy) // 3000 + 1]
    xy = xy - xy.mean(0)

    def best(angles):
        c, s = np.cos(angles)[:, None], np.sin(angles)[:, None]
        u = np.stack([xy[:, 0] * c + xy[:, 1] * s, -xy[:, 0] * s + xy[:, 1] * c], -1)
        lo = np.percentile(u, 100 * trim, axis=1)
        hi = np.percentile(u, 100 * (1 - trim), axis=1)
        return angles[int(np.argmin(np.prod(hi - lo, -1)))]

    a = best(np.radians(np.arange(-45.0, 45.0, 1.0)))
    return float(wrap90(best(a + np.radians(np.arange(-1.0, 1.01, 0.1)))))


def main_blob(cells, res, bridge=2):
    """The largest group of grid cells (N, 2 cell centres), joined across gaps up to bridge - 1 cells wide as the
    support grid joins them (a parked camera's top has such gaps): a stool top beside the table at its height is not
    the table."""
    ij = np.floor(cells / res).astype(np.int64)
    ij -= ij.min(0)
    G = np.zeros(ij.max(0) + 1, bool)
    G[ij[:, 0], ij[:, 1]] = True
    r = max(int(bridge) - 1, 0)
    # a gap of r cells closes when each side grows by ceil(r / 2)
    J = binary_dilation(G, np.ones((2 * ((r + 1) // 2) + 1,) * 2, bool)) if r else G
    lab, n = label(J, structure=np.ones((3, 3), bool))
    if n <= 1:
        return cells
    k = lab[ij[:, 0], ij[:, 1]]
    return cells[k == np.argmax(np.bincount(k)[1:]) + 1]


def in_box_xy(x, y, c, size, yaw, m=0.0):
    """Points (x, y) inside a box's footprint (turned by yaw), m margin."""
    u = to_yaw_frame(np.column_stack([x - c[0], y - c[1]]), yaw)
    return (np.abs(u[:, 0]) <= size[0] / 2 + m) & (np.abs(u[:, 1]) <= size[1] / 2 + m)


def lift_points(mask, depth_mm, K, box=None, erode=2, step=2, zmax=5.0):
    """3D points (optical frame) of a mask from registered depth. Reads only the box crop if box is given."""
    x0 = y0 = 0
    if box is not None:
        H, W = mask.shape
        x0, y0 = max(int(box[0]) // step * step, 0), max(int(box[1]) // step * step, 0)
        x1, y1 = min(int(np.ceil(box[2])) + 1, W), min(int(np.ceil(box[3])) + 1, H)
        mask, depth_mm = mask[y0:y1, x0:x1], depth_mm[y0:y1, x0:x1]
    if erode > 0:
        # border_value=1: pixels past the crop do not erode the mask (what cv2.erode does)
        mask = binary_erosion(
            mask, np.ones((2 * erode + 1, 2 * erode + 1), bool), border_value=1
        )
    m = mask[::step, ::step]
    z = depth_mm[::step, ::step][m].astype(np.float64) / 1000.0
    vv, uu = np.nonzero(m)
    ok = (z > 0.15) & (z < zmax)
    if ok.sum() < 20:
        return None
    z, vv, uu = z[ok], vv[ok] * step + y0, uu[ok] * step + x0
    lo, hi = np.percentile(
        z, [5, 70]
    )  # near (front) surface; background leaking into the mask is far
    keep = (z >= lo) & (z <= max(hi, np.median(z)) + 0.25)
    z, vv, uu = z[keep], vv[keep], uu[keep]
    if len(z) < 20:
        return None
    return np.stack([(uu - K[0, 2]) * z / K[0, 0], (vv - K[1, 2]) * z / K[1, 1], z], 1)


# ----------------------------------------------------------------------------- tracker
class Track:
    __slots__ = (
        "id",
        "group",
        "c",
        "P",
        "size",
        "lo",
        "hi",
        "bb",
        "p_exist",
        "hits",
        "first_t",
        "last_hit_t",
        "hist",
        "confirmed",
        "score",
        "max_score",
        "label_shown",
        "cut_born",  # started from a detection cut by the image side: confirmed on more evidence
        "surface",  # table from a support surface: dict(z, area, cells, microwave); None for detector tracks
        "ground",  # a detector table's top from the support surface: dict(z, lo, hi, yaw, ulo, uhi); None until found
        "yaw",  # the box's turn about z (rad): a table's from its top, an object's from the table it stands on, else 0
        "osize",  # an object's size in the yaw frame (smoothed like size); a table's size is already in its frame
        "on_table",  # id of the table an object stands on (its box is then turned and sized in the table's frame), or None
    )

    @property
    def dormant(self):
        return self.confirmed and self.p_exist <= 0.0


class Odom3DTracker:
    def __init__(self, K, width, height, params: dict | None = None):
        self.K = np.asarray(K, dtype=np.float64).reshape(3, 3)
        self.W, self.H = int(width), int(height)
        # each pixel's ray (x/z, y/z), for table_clear, which lifts the whole depth frame
        v, u = np.mgrid[0 : self.H, 0 : self.W]
        self.rays = (
            (u - self.K[0, 2]) / self.K[0, 0],
            (v - self.K[1, 2]) / self.K[1, 1],
        )
        self.p = {
            k: (dict(v) if isinstance(v, dict) else v) for k, v in DEFAULTS.items()
        }
        for k, v in (params or {}).items():
            if isinstance(self.p.get(k), dict) and isinstance(v, dict):
                self.p[k].update(v)
            else:
                self.p[k] = v
        self.tracks: list[Track] = []
        self.next_id = 1
        # microwave id -> when its table was last looked for; detector table id -> when its top was last looked for
        self._table_t: dict[int, float] = {}
        self._ground_t: dict[int, float] = {}
        if self.p["table_source"] not in ("both", "under_microwave", "detector"):
            raise ValueError(
                "table_source %r: 'both', 'under_microwave' or 'detector'"
                % self.p["table_source"]
            )
        self.support = (
            SupportGrid(self.K, self.p["support"])
            if self.p["table_source"] != "detector"
            else None
        )

    # ------------------------------------------------------------ measurements
    def _measure(self, d, depth_mm, T_oc):
        g = GROUP.get(d["kind"])
        if g is None:
            return None
        mask = d.get("mask")
        if callable(mask):
            mask = mask()
        b = np.asarray(d["box"], dtype=np.float64)
        if (
            mask is not None and _area(b) > 0
        ):  # any class: overlapping detections share one label image
            x0, y0 = max(int(b[0]), 0), max(int(b[1]), 0)
            if mask[y0 : int(b[3]) + 1, x0 : int(b[2]) + 1].sum() < 0.25 * _area(b):
                # mostly overwritten in a shared label image (e.g. a jar's pixels given to the table under it):
                # the central part of the box stands in for the mask
                mask = np.zeros(mask.shape, bool)
                w, h = b[2] - b[0], b[3] - b[1]
                mask[
                    int(b[1] + 0.25 * h) : int(b[3] - 0.25 * h) + 1,
                    int(b[0] + 0.25 * w) : int(b[2] - 0.25 * w) + 1,
                ] = True
        P = (
            lift_points(mask, depth_mm, self.K, box=b)
            if (mask is not None and depth_mm is not None)
            else None
        )
        e = 4
        border = dict(
            l=b[0] <= e, t=b[1] <= e, r=b[2] >= self.W - 1 - e, b=b[3] >= self.H - 1 - e
        )
        m = dict(
            group=g,
            box=b,
            score=float(d["score"]),
            kind=d["kind"],
            c=None,
            size=None,
            z=None,
            lo=None,
            hi=None,
            border=border,
            partial=any(border.values()),
        )
        if P is not None:
            # class-sized depth band around the front surface (glass doors / mask bleed)
            P = P[
                np.abs(P[:, 2] - np.percentile(P[:, 2], 30)) < self.p["depth_band"][g]
            ]
            if len(P) < 15:
                P = None
        if P is not None:
            Po = transform(T_oc, P)
            lo, hi = np.percentile(Po, [8, 92], axis=0)
            m.update(
                lo=lo,
                hi=hi,
                c=(lo + hi) / 2,
                size=np.maximum(hi - lo, 0.03),
                z=float(np.median(P[:, 2])),
                bottom=float(lo[2]),
                pts=Po[:: max(1, len(Po) // 400)],  # for the size in a yaw frame
            )
            if (
                np.max(m["size"]) > self.p["max_size"][g]
            ):  # gross lift failure -> 2D-only measurement
                m.update(c=None, size=None, lo=None, hi=None, pts=None)
        m["birth_ok"] = m["c"] is not None and self._plausible(m)
        if m["c"] is None and d["kind"] == "tv":
            return None  # a tv we cannot place in 3D is never evidence for a fridge
        return m

    def _plausible(self, m):
        """Shape prior for *starting* a track (odom z = 0 is the floor). Rejects COCO false positives on
        whiteboards / wall cabinets / monitors / boxes, and lets a 'tv' start a fridge only if it stands like one."""
        bottom, top, s = m["bottom"], m["bottom"] + m["size"][2], m["size"]
        if m["group"] == "fridge":
            floor_ok = (
                bottom < 0.6 or m["border"]["b"]
            )  # floor or a low base (the bench fridge is on ~0.4 m mats)
            tall = (s[2] > 0.45 and top < 2.1) or m["border"]["t"] or m["border"]["b"]
            wide = max(s[0], s[1]) > (0.3 if m["kind"] == "tv" else 0.2)
            return floor_ok and tall and wide and max(s[:2]) < 1.3 and m["z"] < 4.0
        if m["group"] == "table":
            return 0.35 < top < 1.25
        if m["group"] == "microwave":
            return (
                0.2 < bottom < 1.6 and max(s[:2]) < 0.9 and s[2] < 0.7 and m["z"] < 4.0
            )
        return -0.1 < bottom < 1.6 and max(s) < 0.5

    def _sigma2(self, m):
        z = m["z"] if m["z"] is not None else 2.0
        return (0.05 + 0.03 * z * z) ** 2

    # ------------------------------------------------------------ projection
    def _billboard(self, box, z, T_oc):
        """Box corners back-projected at depth z, in odom: a camera-facing card that re-projects as the camera moves."""
        K = self.K
        u = np.array([box[0], box[2], box[0], box[2]])
        v = np.array([box[1], box[1], box[3], box[3]])
        return transform(
            T_oc,
            np.stack(
                [
                    (u - K[0, 2]) * z / K[0, 0],
                    (v - K[1, 2]) * z / K[1, 1],
                    np.full(4, z),
                ],
                1,
            ),
        )

    def _project_bb(self, bb, T_co):
        P = transform(T_co, bb)
        if (P[:, 2] < 0.1).any():
            return None, None
        u = self.K[0, 0] * P[:, 0] / P[:, 2] + self.K[0, 2]
        v = self.K[1, 1] * P[:, 1] / P[:, 2] + self.K[1, 2]
        return np.array([u.min(), v.min(), u.max(), v.max()]), float(P[:, 2].mean())

    def _clip(self, b):
        return np.array(
            [max(b[0], 0), max(b[1], 0), min(b[2], self.W - 1), min(b[3], self.H - 1)]
        )

    def _project_surface(self, tr, T_co, depth_mm=None):
        """Box of a surface track's visible part: its cells (top and bottom of the drawn slab) in front of the camera,
        inside the image and, with depth, not hidden behind something nearer. A long counter seen from close by gets
        the box of what is in view; (None, None) when nothing of it is. Returns (box, median depth, occluded)."""
        c = tr.surface["cells"]
        top = np.column_stack([c, np.full(len(c), tr.hi[2])])
        P = transform(T_co, np.vstack([top, top - [0, 0, self.p["table_thickness_m"]]]))
        P = P[P[:, 2] > 0.2]
        if len(P) < 4:
            return None, None, False
        u = self.K[0, 0] * P[:, 0] / P[:, 2] + self.K[0, 2]
        v = self.K[1, 1] * P[:, 1] / P[:, 2] + self.K[1, 2]
        inside = (u >= 0) & (u < self.W) & (v >= 0) & (v < self.H)
        if inside.sum() < 4:
            return None, None, False
        u, v, z = u[inside], v[inside], P[inside, 2]
        if depth_mm is not None:
            seen = depth_mm[v.astype(int), u.astype(int)] / 1000.0
            vis = (seen > 0) & (
                seen > z - np.maximum(0.1, 0.05 * z)
            )  # nothing nearer than the surface there
            if vis.sum() < 4:
                return (
                    np.array([u.min(), v.min(), u.max(), v.max()]),
                    float(np.median(z)),
                    True,
                )
            u, v, z = u[vis], v[vis], z[vis]
        return (
            np.array([u.min(), v.min(), u.max(), v.max()]),
            float(np.median(z)),
            False,
        )

    def _visibility(self, tr, T_co, depth_mm):
        """(unclipped box, in_view, occluded, depth, mostly): in_view = shown (most of the box in the image, or 2 % of the
        image); mostly = most of it in the image, so a missed detection counts against the track."""
        if getattr(tr, "surface", None) is not None:
            box, z, occ = self._project_surface(tr, T_co, depth_mm)
            if box is None:
                return None, False, False, None, False
            in_view = 0.2 < z < self.p["max_range_m"] and _area(box) > 100
            return box, in_view, occ, z, in_view
        box, z = self._project_bb(tr.bb, T_co)
        if box is None:
            return None, False, False, None, False
        cb = self._clip(box)
        area, carea = _area(box), _area(cb)
        frac = carea / area if area > 0 else 0
        # in view: most of the box, or a fair part of the image (an object half out of the side is still there)
        in_view = (
            (frac > 0.5 or carea > 0.02 * self.W * self.H)
            and 0.2 < z < self.p["max_range_m"]
            and carea > 100
        )
        occluded = False
        if in_view and depth_mm is not None:
            x0, y0, x1, y1 = cb.astype(int)
            v = depth_mm[y0:y1:4, x0:x1:4]
            v = v[v > 0]
            if len(v) > 10:
                occluded = (v / 1000.0 < z - 0.35).mean() > 0.6
        return box, in_view, occluded, z, in_view and frac > 0.5

    # ------------------------------------------------------------ update
    def update(self, t, T_odom_cam, depth_mm, dets):
        p = self.p
        T_oc = np.asarray(T_odom_cam, dtype=np.float64)
        T_co = np.linalg.inv(T_oc)
        if self.p["table_source"] == "under_microwave":
            # the table comes from the surface under the microwave, never from the detector's "table"
            dets = [d for d in dets if GROUP.get(d["kind"]) != "table"]
        if self.support is not None and depth_mm is not None:
            self.support.add(depth_mm, T_oc)
        # 2D NMS per class group before the 3D lift (table top + whole table, microwave window + microwave)
        cand = sorted(
            (
                d
                for d in dets
                if d["score"] >= p["min_det_score"] and d["kind"] in GROUP
            ),
            key=lambda d: -d["score"],
        )
        kept = []
        for d in cand:
            g = GROUP[d["kind"]]
            if not any(
                GROUP[k["kind"]] == g
                and (
                    iou(d["box"], k["box"]) > 0.5
                    or (g in LARGE and containment(d["box"], k["box"]) > 0.8)
                )
                for k in kept
            ):
                kept.append(d)
        meas = self._small_containment(
            self._holder_wins(
                self._fridge_wins(
                    [
                        m
                        for m in (self._measure(d, depth_mm, T_oc) for d in kept)
                        if m is not None
                    ]
                )
            )
        )
        # a detector table on the counter under a microwave is that counter (its surface track), never a second table
        meas = [
            m
            for m in meas
            if not (
                m["group"] == "table"
                and m["lo"] is not None
                and self._on_counter(m["lo"], m["hi"])
            )
        ]
        meas = [
            m
            for m in meas
            if not (m["group"] == "microwave" and self._on_fridge(m["c"]))
        ]
        meas = [
            m for m in meas if not (m["group"] == "small" and self._on_holder(m["c"]))
        ]
        vis = {tr.id: self._visibility(tr, T_co, depth_mm) for tr in self.tracks}

        # association: Hungarian, gated per class group
        C = np.full((len(self.tracks), len(meas)), 1e6)
        for a, tr in enumerate(self.tracks):
            pbox = vis[tr.id][0]
            for b, m in enumerate(meas):
                if m["group"] != tr.group or tr.surface is not None:
                    continue  # a surface table's box comes from the depth, never from a detection
                io = iou(self._clip(pbox), m["box"]) if pbox is not None else 0.0
                cost = None
                if m["c"] is not None:
                    gate = p["gate_m"][tr.group]
                    if (
                        tr.group in LARGE
                    ):  # gap to the accumulated extent: invariant to which face is seen
                        d3 = aabb_gap(m["lo"][:2], m["hi"][:2], tr.lo[:2], tr.hi[:2])
                    else:
                        gate += 0.3 * float(np.max(tr.size[:2]))
                        d3 = float(np.linalg.norm((m["c"] - tr.c)[:2]))
                    if d3 < gate and abs(m["c"][2] - tr.c[2]) < 0.6:
                        cost = 0.6 * d3 / gate + 0.4 * (1 - io)
                    elif io > 0.5:
                        cost = 0.9
                elif io > 0.3:
                    cost = 1 - io
                if cost is not None:
                    cost += (0.2 if m["kind"] == "tv" and not tr.confirmed else 0.0) + (
                        0.1 if tr.dormant else 0.0
                    )
                    C[a, b] = cost
        matched_t, matched_m = set(), set()
        if C.size:
            for a, b in zip(*linear_sum_assignment(C)):
                if C[a, b] < 1e5:
                    self._update_track(self.tracks[a], meas[b], t, T_oc, T_co)
                    matched_t.add(a)
                    matched_m.add(b)

        # misses count only when the track should have been seen (in view, not occluded)
        for a, tr in enumerate(self.tracks):
            if a in matched_t:
                continue
            if not tr.confirmed:
                if t - tr.first_t > p["birth_window_s"]:
                    tr.p_exist = 0.0
                continue
            if tr.surface is not None:
                continue  # kept by its microwave and the depth, not by detections
            _, in_view, occ, _, mostly = vis[tr.id]
            if (
                mostly and not occ
            ):  # a strip at the image side is shown, but a miss there is no evidence
                tr.p_exist *= p["decay"][tr.group]

        # births
        for b, m in enumerate(meas):
            if b in matched_m or not m["birth_ok"]:
                continue
            side_cut = (m["border"]["l"] or m["border"]["r"]) and m[
                "group"
            ] != "table"  # tables are usually cut
            # truncated at the side: the centroid is biased, so such a track must earn cut_birth_hits to be confirmed
            cut = bool(side_cut and _area(m["box"]) < 0.4 * self.W * self.H)
            thr = (
                p["birth_score"]["tv"]
                if m["kind"] == "tv"
                else p["birth_score"][m["group"]]
            )
            if m["score"] < thr or self._in_shadow(m, vis):
                continue
            if cut and self._near_track(m, vis):
                continue  # a cut box over a known object is that object seen in part, not a new one
            self._birth(m, t, T_oc, cut)

        # confirmed tracks are never forgotten: they go dormant (hidden) and a matching detection revives the id
        for tr in self.tracks:
            if tr.confirmed and tr.p_exist <= p["dormant_p"]:
                tr.p_exist = 0.0
        self.tracks = [
            tr for tr in self.tracks if tr.confirmed or tr.p_exist > p["dormant_p"]
        ]
        self._merge()
        if self.support is not None:
            self._tables_under_microwaves(t)
            if self.p["table_source"] == "both":
                self._ground_tables(t)
        self._align_to_tables()

    def _tables_under_microwaves(self, t):
        """One table track per counter a confirmed microwave stands on: the connected surface at the microwave's
        bottom height that the depth shows reaching the microwave's footprint, cut to table_reach_m around it. Two
        microwaves on one counter share it. A counter whose microwave is gone (merged, or dropped as a fridge) moves to
        a microwave still standing on it, or goes; two counter tables over one counter are one."""
        p = self.p
        mws = {
            x.id: x
            for x in self.tracks
            if x.confirmed and x.group == "microwave" and x.lo is not None
        }
        self._table_t = {k: v for k, v in self._table_t.items() if k in mws}
        drop = set()
        for tr in self.tracks:
            if tr.surface is None or tr.surface["microwave"] in mws:
                continue
            new = next((mw for mw in mws.values() if self._stands_on(mw, tr)), None)
            if new is None:
                drop.add(tr.id)
            else:
                tr.surface["microwave"] = new.id
        for mw in mws.values():
            has = any(
                x.surface is not None
                and x.id not in drop
                and (x.surface["microwave"] == mw.id or self._stands_on(mw, x))
                for x in self.tracks
            )
            # regrow a found table every table_period_s; look for a missing one 4x as often, so it shows up soon
            # without a microwave on no counter (an oven taken for one) costing a search every update
            wait = p["table_period_s"] / (1 if has else 4)
            if t - self._table_t.get(mw.id, -1e9) < wait:
                continue
            self._table_t[mw.id] = t
            s = self._counter_surface(mw, mws.values())
            if s is None:
                continue
            lo = np.array([s["lo"][0], s["lo"][1], s["z"] - p["table_thickness_m"]])
            hi = np.array([s["hi"][0], s["hi"][1], s["z"]])
            tr = next(
                (
                    x
                    for x in self.tracks
                    if x.surface is not None
                    and x.id not in drop
                    and (
                        x.surface["microwave"] == mw.id
                        or (
                            aabb_iou2d(x.lo, x.hi, lo, hi) > 0.1
                            and abs(x.hi[2] - hi[2]) < 2 * p["table_z_tol_m"]
                        )
                    )
                ),
                None,
            )
            if tr is None:
                tr = Track()
                tr.id, self.next_id = self.next_id, self.next_id + 1
                tr.group, tr.first_t, tr.hits = "table", t, 0
                tr.P = np.full(3, 1e-4)
                tr.hist, tr.label_shown, tr.bb = {}, None, None
                tr.cut_born = False
                tr.ground = None
                tr.yaw, tr.osize, tr.on_table = None, None, None
                tr.score = tr.max_score = 0.0
                self.tracks.append(tr)
            tr.lo, tr.hi = lo, hi
            # its box: the rectangle round its cells, turned as they lie
            h = self.support.p["res"] / 2
            blob = main_blob(s["cells"], 2 * h, self.support.p["bridge"])
            tr.yaw = self._refit_yaw(tr.yaw, blob)
            ulo, uhi = rect_extent(blob, tr.yaw, p["rect_trim"])
            ulo, uhi = ulo - h, uhi + h
            tr.c = np.r_[rot_z(tr.yaw)[:2, :2] @ ((ulo + uhi) / 2), (lo[2] + hi[2]) / 2]
            tr.size = np.maximum(np.r_[uhi - ulo, hi[2] - lo[2]], 0.03)
            tr.surface = dict(
                z=s["z"], area=s["area"], cells=s["cells"], microwave=mw.id
            )
            tr.confirmed, tr.p_exist = True, 1.0
            tr.hits += 1
            tr.last_hit_t = t
            tr.score = tr.max_score = max(tr.max_score, float(mw.max_score))
        # two counter tables over one counter (one grown before a microwave's id changed): the older stays
        tabs = sorted(
            (x for x in self.tracks if x.surface is not None and x.id not in drop),
            key=lambda x: x.id,
        )
        for i, A in enumerate(tabs):
            for B in tabs[i + 1 :]:
                if A.id in drop or B.id in drop:
                    continue
                if (
                    aabb_iou2d(A.lo, A.hi, B.lo, B.hi) > 0.1
                    and abs(A.hi[2] - B.hi[2]) < 2 * p["table_z_tol_m"]
                ):
                    drop.add(B.id)
        if drop:
            self.tracks = [x for x in self.tracks if x.id not in drop]

    def _stands_on(self, mw, tr):
        """Does a microwave stand on a counter table: its bottom near the top, the surface reaching its footprint?"""
        p = self.p
        return abs(float(mw.lo[2]) - tr.hi[2]) < p["table_z_tol_m"] and bool(
            _cells_near(
                tr.surface["cells"], mw.lo[:2], mw.hi[:2], p["table_touch_m"]
            ).any()
        )

    def _counter_surface(self, mw, mws=()):
        """The surface a microwave stands on, as the depth shows it: at its bottom height, reaching its footprint
        (within table_touch_m), cut to the cells within table_reach_m of the footprint -- of any microwave in mws
        standing on the same surface too, so two microwaves on one counter grow the same counter. None when
        the depth shows no such surface (a microwave seen on a shelf edge-on, an oven in a wall)."""
        p = self.p
        m = p["table_margin_m"]
        s = self.support.surface_at(
            mw.lo[:2] - m, mw.hi[:2] + m, float(mw.lo[2]), p["table_z_tol_m"]
        )
        if s is None:
            return None
        cells = s["cells"]
        touch = _cells_near(cells, mw.lo[:2], mw.hi[:2], p["table_touch_m"])
        if not touch.any():
            return (
                None  # a surface nearby, but not under the microwave: not its counter
            )
        keep = _cells_near(cells, mw.lo[:2], mw.hi[:2], p["table_reach_m"])
        for o in mws:
            if (
                o is not mw
                and abs(float(o.lo[2]) - s["z"]) < p["table_z_tol_m"]
                and _cells_near(cells, o.lo[:2], o.hi[:2], p["table_touch_m"]).any()
            ):
                keep |= _cells_near(cells, o.lo[:2], o.hi[:2], p["table_reach_m"])
        cells = cells[keep]
        res = self.support.p["res"]
        area = len(cells) * res * res
        if area < p["table_min_area_m2"]:
            return None
        h = res / 2
        return dict(
            z=s["z"], cells=cells, area=area, lo=cells.min(0) - h, hi=cells.max(0) + h
        )

    def _ground_tables(self, t):
        """The detector's tables (not the counter): the top is the support surface under the track's footprint, and
        the 3D box runs from the floor (odom z = 0) to it, over the footprint and the surface. The surface is looked
        for every table_period_s per track and applied after every update, since each detection moves the extent. A
        table whose top is a counter's surface is that counter and is dropped."""
        p = self.p
        zlo, zhi = p["table_top_m"]
        live = {tr.id for tr in self.tracks}
        self._ground_t = {k: v for k, v in self._ground_t.items() if k in live}
        drop = set()
        for tr in self.tracks:
            if tr.group != "table" or tr.surface is not None or tr.lo is None:
                continue
            if t - self._ground_t.get(tr.id, -1e9) >= p["table_period_s"]:
                self._ground_t[tr.id] = t
                # the strongest surface under the footprint at any table height (surface_at picks the layer)
                s = self.support.surface_at(
                    tr.lo[:2], tr.hi[:2], (zlo + zhi) / 2, (zhi - zlo) / 2
                )
                if s is not None and s["area"] >= p["table_min_area_m2"]:
                    old = tr.ground["yaw"] if tr.ground is not None else None
                    h = self.support.p["res"] / 2
                    blob = main_blob(s["cells"], 2 * h, self.support.p["bridge"])
                    yaw = self._refit_yaw(old, blob)
                    ulo, uhi = rect_extent(blob, yaw, p["rect_trim"])
                    tr.ground = dict(
                        z=float(s["z"]),
                        lo=s["lo"][:2].copy(),
                        hi=s["hi"][:2].copy(),
                        yaw=yaw,
                        ulo=ulo - h,
                        uhi=uhi + h,
                        # the detections' extent in the top's frame (see _update_track), kept across refits
                        ext=tr.ground.get("ext") if tr.ground is not None else None,
                    )
            g = tr.ground
            if g is not None:
                if self._on_counter(
                    np.r_[g["lo"], g["z"]], np.r_[g["hi"], g["z"]], tr.confirmed
                ):
                    drop.add(tr.id)
                    continue
                lo_xy, hi_xy = (
                    np.minimum(tr.lo[:2], g["lo"]),
                    np.maximum(tr.hi[:2], g["hi"]),
                )
                top = g["z"]
            else:  # no surface yet: the detection's own top, kept to a table's height
                if self._on_counter(tr.lo, tr.hi, tr.confirmed):
                    drop.add(tr.id)
                    continue
                lo_xy, hi_xy = tr.lo[:2], tr.hi[:2]
                top = float(np.clip(tr.hi[2], zlo, zhi))
            tr.lo, tr.hi = np.r_[lo_xy, 0.0], np.r_[hi_xy, top]
            if g is not None:
                # the box, turned as the top lies, from the floor to the top: over the top's rectangle and the
                # detections' extent in that frame (from across the room the depth shows only a strip of the top)
                tr.yaw = g["yaw"]
                ulo, uhi = g["ulo"], g["uhi"]
                e = g.get("ext")
                if e is not None and abs(e["yaw"] - tr.yaw) < np.radians(5):
                    off = to_yaw_frame(e["c"][None], tr.yaw)[
                        0
                    ]  # its anchor, in the top's frame
                    ulo, uhi = (
                        np.minimum(ulo, off + e["lo"]),
                        np.maximum(uhi, off + e["hi"]),
                    )
                tr.c = np.r_[rot_z(tr.yaw)[:2, :2] @ ((ulo + uhi) / 2), top / 2]
                tr.size = np.maximum(np.r_[uhi - ulo, top], 0.03)
            else:
                tr.yaw = 0.0
                tr.c, tr.size = (tr.lo + tr.hi) / 2, np.maximum(tr.hi - tr.lo, 0.03)
        if drop:
            self.tracks = [tr for tr in self.tracks if tr.id not in drop]

    def _refit_yaw(self, old, cells):
        """A table's yaw from its top's cells, moved yaw_alpha of the way from the old one (None: taken as is)."""
        new = rect_fit(cells, self.p["rect_trim"])
        if old is None:
            return new
        # not wrapped again: near 45 deg that flipped the yaw by 90 deg, and the box with it
        return float(old + self.p["yaw_alpha"] * wrap90(new - old))

    def _align_to_tables(self):
        """An object standing on a table (its bottom near the top, its centre over the footprint) takes the table's yaw;
        anything else is axis-aligned. Its size in the new frame comes from its next measurement (a large turn), or is
        kept (a table's yaw refit by a degree or two)."""
        tables = [
            x
            for x in self.tracks
            if x.group == "table"
            and x.confirmed
            and x.yaw is not None
            and x.lo is not None
        ]
        for tr in self.tracks:
            if tr.group == "table" or tr.lo is None:
                continue
            on = next(
                (
                    tb
                    for tb in tables
                    if abs(float(tr.lo[2]) - float(tb.hi[2])) < self.p["on_table_m"]
                    and bool(
                        in_box_xy(
                            np.r_[tr.c[0]], np.r_[tr.c[1]], tb.c, tb.size, tb.yaw, 0.05
                        )[0]
                    )
                ),
                None,
            )
            yaw = on.yaw if on is not None else 0.0
            if (
                on is None
                or tr.on_table != on.id
                or abs(wrap90(yaw - tr.yaw)) > np.radians(10)
            ):
                tr.osize = None  # measured afresh in the new frame
            tr.yaw, tr.on_table = yaw, (on.id if on is not None else None)

    def box(self, tr):
        """A track's 3D box in odom: (centre, size along its own axes, yaw about z). An object on a table is turned and
        sized along the table's axes; anything else is as before, axis-aligned."""
        if tr.group == "table":
            return tr.c, tr.size, (tr.yaw or 0.0)
        if (
            tr.osize is None or tr.on_table is None
        ):  # not measured along the table's axes (yet): axis-aligned
            return tr.c, tr.size, 0.0
        return tr.c, tr.osize, tr.yaw

    def _fridge_wins(self, meas):
        """A microwave detection over a fridge detection in the same frame is that fridge: its box mostly inside the
        fridge's (or the two boxes the same) and at the same depth (within fridge_wins_dz_m). A microwave on a counter
        in front of a fridge is nearer than it and stays, and so does one without depth."""
        p = self.p
        fridges = [
            m
            for m in meas
            if m["group"] == "fridge" and m["kind"] != "tv" and m["z"] is not None
        ]
        return [
            m
            for m in meas
            if not (
                m["kind"] == "microwave"
                and m["z"] is not None
                and any(
                    (
                        containment(m["box"], f["box"]) > p["fridge_wins_contain"]
                        or iou(m["box"], f["box"]) > 0.5
                    )
                    and abs(m["z"] - f["z"]) < p["fridge_wins_dz_m"]
                    for f in fridges
                )
            )
        ]

    def _holder_wins(self, meas):
        """A cup or food container detection on a fork holder detection in the same frame is that holder (a COCO
        detector calls the holder, or the fork block in it, a cup): its box mostly inside the holder's (small_contain)
        or the two boxes the same, and the same object by depth as in _same_small_object. A cup in front of or beside
        the holder stays. No holder detection (the YOLO supplement off): nothing changes."""
        holders = [m for m in meas if m["group"] == "holder" and m["z"] is not None]
        if not holders:
            return meas
        return [
            m
            for m in meas
            if not (
                m["group"] == "small"
                and any(
                    (
                        # the cup's box inside the holder's, not the holder inside a larger box (a bowl behind it)
                        (
                            containment(m["box"], h["box"]) > self.p["small_contain"]
                            and _area(m["box"]) <= _area(h["box"])
                        )
                        or iou(m["box"], h["box"]) > 0.5
                    )
                    and self._same_small_object(m, h)
                    for h in holders
                )
            )
        ]

    def _on_holder(self, c):
        """Is a 3D point inside a confirmed, live fork holder track's box, with a 2 cm margin (the box can be as thin as
        the holder's front face)? A cup standing beside the holder has its centre a cup's radius out: its own object."""
        if c is None:
            return False
        return any(
            tr.group == "holder"
            and tr.confirmed
            and tr.p_exist > 0
            and tr.lo is not None
            and _inside3d(c, tr.lo, tr.hi, 0.02)
            for tr in self.tracks
        )

    def _small_containment(self, meas):
        """Small objects: a box mostly inside a larger one, at the same depth or with its centre inside it in 3D, is that
        object again (a bowl's rim boxed a second time, often as a cup; a glass in a bowl). The larger is kept, and it is a food container if either says so. A box nearer
        or farther than the larger one's (a cup in front of the bowl) is its own object, and so is one without depth."""
        small = sorted(
            (m for m in meas if m["group"] == "small"), key=lambda m: -_area(m["box"])
        )
        kept = []
        for m in small:
            big = next(
                (
                    k
                    for k in kept
                    if containment(m["box"], k["box"]) > self.p["small_contain"]
                    and self._same_small_object(m, k)
                ),
                None,
            )
            if big is None:
                kept.append(m)
            elif m["kind"] == "bowl" and big["kind"] != "bowl":
                big["kind"], big["score"] = "bowl", max(big["score"], m["score"])
        return [m for m in meas if m["group"] != "small"] + kept

    def _same_small_object(self, m, k):
        """A small box nested in a larger one's image box is that object when they are at the same depth, or when its
        3D centre is inside the larger one's 3D box (a glass standing in a deep bowl). A cup in front of or beside the
        bowl is neither, and one without depth is never merged."""
        if m["z"] is None or k["z"] is None:
            return False
        if abs(m["z"] - k["z"]) < self.p["small_contain_dz_m"]:
            return True
        return (
            m["c"] is not None
            and k["lo"] is not None
            and bool(np.all(m["c"] >= k["lo"]) and np.all(m["c"] <= k["hi"]))
        )

    @staticmethod
    def _overlaps_fridge(mw, fr):
        """A microwave track on a fridge track: its centre inside the fridge's box (in 3D), or their footprints
        overlapping and most of the microwave's height inside the fridge's. A microwave standing on top of a fridge
        is neither."""
        if mw.lo is None or fr.lo is None:
            return False
        if _inside3d(mw.c, fr.lo, fr.hi):
            return True
        dz = min(mw.hi[2], fr.hi[2]) - max(mw.lo[2], fr.lo[2])
        return aabb_iou2d(mw.lo, mw.hi, fr.lo, fr.hi) > 0.2 and dz > 0.5 * (
            mw.hi[2] - mw.lo[2]
        )

    def _on_fridge(self, c):
        """Is a 3D point inside a confirmed, live fridge track's box (5 cm margin, in 3D: not on top of it)? An
        unconfirmed fridge track (one false detection) never drops a microwave's detections."""
        if c is None:
            return False
        return any(
            tr.group == "fridge"
            and tr.confirmed
            and tr.p_exist > 0
            and tr.lo is not None
            and _inside3d(c, tr.lo, tr.hi)
            for tr in self.tracks
        )

    def _on_counter(self, lo, hi, confirmed_only=False):
        """Is a table with this extent (odom) the counter under a microwave? It is when it touches a counter (surface)
        table near its height, or a microwave track's footprint near the microwave's bottom (before the counter's
        surface is found: a microwave is detected and its counter grown over the first second or so). confirmed_only:
        only confirmed microwaves count, so one false microwave detection never removes a confirmed table."""
        tol = self.p["table_on_counter_m"]
        for tr in self.tracks:
            if tr.lo is None or tr.p_exist <= 0:
                continue
            if tr.surface is not None:
                ref = tr.hi[2]
            elif tr.group == "microwave" and (tr.confirmed or not confirmed_only):
                ref = tr.lo[2]
            else:
                continue
            if (
                aabb_gap(lo[:2], hi[:2], tr.lo[:2], tr.hi[:2]) == 0.0
                and abs(hi[2] - ref) < tol
            ):
                return True
        return False

    def _in_shadow(self, m, vis):
        """A same-group box inside a live track's projection is that object again (e.g. depth through a glass door)."""
        for tr in self.tracks:
            v = vis.get(tr.id)
            if tr.group != m["group"] or tr.p_exist <= 0 or v is None or v[0] is None:
                continue
            pb = self._clip(v[0])
            if containment(m["box"], pb) > 0.7 and _area(m["box"]) <= 1.2 * _area(pb):
                return True
        return False

    def _near_track(self, m, vis, frac=0.2):
        """A same-group confirmed track near a box cut by the image side: within the group's max object size in 3D, or
        its projection overlapping the box by frac of the smaller one. A cut box's 3D centre is biased toward the visible
        part (and so may the track's be, if it too was born cut), so it can miss the track's gate though it is that object.
        Close up the track can even project wholly outside the image (2026-12-05_113842: 0.67 m off)."""
        lim = self.p["max_size"][m["group"]]
        for tr in self.tracks:
            if tr.group != m["group"] or not tr.confirmed:
                continue
            if (
                tr.c is not None
                and m["c"] is not None
                and np.linalg.norm(tr.c - m["c"]) < lim
            ):
                return True
            v = vis.get(tr.id)
            if (
                v is not None
                and v[0] is not None
                and containment(m["box"], self._clip(v[0])) > frac
            ):
                return True
        return False

    def _birth(self, m, t, T_oc, cut=False):
        tr = Track()
        tr.id = self.next_id
        self.next_id += 1
        tr.group = m["group"]
        tr.c, tr.P = m["c"].copy(), np.full(3, self._sigma2(m))
        tr.lo, tr.hi, tr.size = m["lo"].copy(), m["hi"].copy(), m["size"].copy()
        tr.bb = self._billboard(m["box"], m["z"], T_oc)
        tr.p_exist, tr.hits, tr.first_t, tr.last_hit_t = 0.5, 1, t, t
        tr.hist = {}
        self._vote(tr, m)
        tr.confirmed, tr.score, tr.label_shown = False, m["score"], None
        tr.surface = None
        tr.ground = None
        tr.yaw, tr.osize, tr.on_table = 0.0, None, None
        tr.cut_born = cut
        tr.max_score = m["score"] if m["kind"] != "tv" else 0.0
        self.tracks.append(tr)

    def _vote(self, tr, m):
        """One detection's vote for its label. Every vote fades all of the track's votes, so old evidence wears off:
        before, only the label voted for faded, and a bowl that once had cup votes (from a merge, or while it was
        carried past the cups) stayed a drink cup however long it was then seen as a food container."""
        lab = KIND_LABEL[m["kind"]]
        for k in tr.hist:
            tr.hist[k] *= 0.98
        tr.hist[lab] = tr.hist.get(lab, 0.0) + m["score"] * (
            0.5 if m["kind"] == "tv" else 1.0
        )

    def _update_track(self, tr, m, t, T_oc, T_co):
        p = self.p
        if m["c"] is not None:
            P = tr.P + p["q_pos"][tr.group] * max(1e-3, t - tr.last_hit_t)
            R = self._sigma2(m) * (
                25.0 if m["partial"] else 1.0
            )  # truncated view -> biased centroid
            Kg = P / (P + R)
            tr.c = tr.c + Kg * (m["c"] - tr.c)
            tr.P = (1 - Kg) * P
            if not m["partial"]:
                tr.size = 0.8 * tr.size + 0.2 * m["size"]
                if tr.on_table is not None and m.get("pts") is not None:
                    # the drawn size, in the box's own (yaw) frame: the 2-98 % extent of the points (the 8-92 % one
                    # above is for matching; drawn, it fell 16 % short of the object on each axis)
                    ulo, uhi = rect_extent(m["pts"][:, :2], tr.yaw, p["draw_trim"])
                    zlo, zhi = np.percentile(
                        m["pts"][:, 2],
                        [100 * p["draw_trim"], 100 * (1 - p["draw_trim"])],
                    )
                    ms = np.maximum(np.r_[uhi - ulo, zhi - zlo], 0.03)
                    tr.osize = ms if tr.osize is None else 0.8 * tr.osize + 0.2 * ms
            # accumulated extent: grow quickly toward new surface evidence, shrink slowly
            for arr, new, outward in (
                (tr.lo, m["lo"], m["lo"] < tr.lo),
                (tr.hi, m["hi"], m["hi"] > tr.hi),
            ):
                arr += np.where(outward, 0.1 if m["partial"] else 0.3, 0.03) * (
                    new - arr
                )
            g = tr.ground
            if tr.group == "table" and g is not None and m.get("pts") is not None:
                # a detector table's footprint in its top's frame, about a point on the table (about the odom origin,
                # a small turn of the yaw moved it by the table's distance from there), grown and shrunk like lo/hi
                xy, e = m["pts"][:, :2], g.get("ext")
                if e is None or abs(e["yaw"] - g["yaw"]) >= np.radians(5):
                    c0 = xy.mean(0)
                    ulo, uhi = rect_extent(xy - c0, g["yaw"], 0.08)
                    g["ext"] = dict(yaw=g["yaw"], c=c0, lo=ulo, hi=uhi)
                else:
                    e["yaw"] = g[
                        "yaw"
                    ]  # a small turn: the same rectangle about the same point, turned with the top
                    ulo, uhi = rect_extent(xy - e["c"], e["yaw"], 0.08)
                    for arr, new, outward in (
                        (e["lo"], ulo, ulo < e["lo"]),
                        (e["hi"], uhi, uhi > e["hi"]),
                    ):
                        arr += np.where(outward, 0.1 if m["partial"] else 0.3, 0.03) * (
                            new - arr
                        )
            z = m["z"]
        else:
            z = float(transform(T_co, tr.c[None])[0, 2])
        # billboard: smoothed in odom; sides cut by the image border keep their previous (projected) extent
        new_box = m["box"].copy()
        old_box, _ = self._project_bb(tr.bb, T_co)
        if old_box is not None:
            e = 3
            if new_box[0] <= e:
                new_box[0] = min(new_box[0], old_box[0])  # noqa: E701
            if new_box[1] <= e:
                new_box[1] = min(new_box[1], old_box[1])  # noqa: E701
            if new_box[2] >= self.W - 1 - e:
                new_box[2] = max(new_box[2], old_box[2])  # noqa: E701
            if new_box[3] >= self.H - 1 - e:
                new_box[3] = max(new_box[3], old_box[3])  # noqa: E701
            a = p["billboard_alpha"]
            tr.bb = a * self._billboard(new_box, z, T_oc) + (1 - a) * self._billboard(
                old_box, z, T_oc
            )
        else:
            tr.bb = self._billboard(new_box, z, T_oc)
        tr.hits += 1
        tr.last_hit_t = t
        tr.score = 0.7 * tr.score + 0.3 * m["score"]
        tr.p_exist = min(1.0, tr.p_exist + 0.35 * m["score"] + 0.1)
        self._vote(tr, m)
        if m["kind"] != "tv":
            tr.max_score = max(tr.max_score, m["score"])
        need = p["confirm_score"][tr.group] - (
            0.1 if tr.group == "fridge" and "fridge" in tr.hist else 0.0
        )
        if (
            not tr.confirmed
            and tr.hits >= (p["cut_birth_hits"] if tr.cut_born else p["birth_hits"])
            and t - tr.first_t >= p["birth_min_span_s"]
            and tr.max_score >= need
        ):
            tr.confirmed = True
            tr.p_exist = max(tr.p_exist, 0.8)

    def _merge(self):
        conf = [t for t in self.tracks if t.confirmed]
        drop = set()
        for a in range(len(conf)):
            for b in range(a + 1, len(conf)):
                A, B = conf[a], conf[b]
                if A.id in drop or B.id in drop:
                    continue
                if {A.group, B.group} == {"fridge", "microwave"}:
                    mw, fr = (A, B) if A.group == "microwave" else (B, A)
                    if self._overlaps_fridge(mw, fr):
                        drop.add(
                            mw.id
                        )  # the fridge wins; its counter table is let go in _tables_under_microwaves
                    continue
                if A.group != B.group:
                    continue
                if A.surface is not None or B.surface is not None:
                    continue  # the counter is kept by its microwave; a detector table on it is dropped in _ground_tables
                if A.group in LARGE:
                    same = aabb_iou2d(A.lo, A.hi, B.lo, B.hi) > 0.2 or (
                        aabb_gap(A.lo[:2], A.hi[:2], B.lo[:2], B.hi[:2]) == 0.0
                        and (_inside(A.c, B.lo, B.hi) or _inside(B.c, A.lo, A.hi))
                    )
                elif self._has_container(
                    A, B
                ):  # a cup on or in a food container is part of it
                    same = aabb_gap(
                        A.lo[:2], A.hi[:2], B.lo[:2], B.hi[:2]
                    ) == 0.0 or np.linalg.norm((A.c - B.c)[:2]) < self._small_r(A, B)
                else:  # two cups: one object only when nearly coincident
                    same = np.linalg.norm((A.c - B.c)[:2]) < 0.5 * max(
                        np.max(A.size[:2]), np.max(B.size[:2]), 0.1
                    )
                if same and abs(A.c[2] - B.c[2]) < 0.5 * max(
                    A.size[2], B.size[2], 0.15
                ):
                    keep, rm = (
                        (A, B) if A.id < B.id else (B, A)
                    )  # the older id survives
                    # a cup merged into a food container is part of it: its cup votes are not the container's
                    small = keep.group == "small"
                    ck, cr = (
                        small and self._is_container(keep),
                        small and self._is_container(rm),
                    )
                    for k, v in rm.hist.items():
                        if not (k == "drink cup" and ck and not cr):
                            keep.hist[k] = keep.hist.get(k, 0) + v
                    if cr and not ck:
                        keep.hist.pop("drink cup", None)
                    if "food container" in (keep.label_shown, rm.label_shown):
                        # a cup on a food container is the container: it stays one unless cups clearly outvote it
                        keep.label_shown = "food container"
                    keep.p_exist = max(keep.p_exist, rm.p_exist)
                    keep.lo, keep.hi = (
                        np.minimum(keep.lo, rm.lo),
                        np.maximum(keep.hi, rm.hi),
                    )
                    drop.add(rm.id)
        for t_ in self.tracks:  # tentative tracks sitting on a confirmed one
            if t_.confirmed or t_.id in drop:
                continue
            if any(
                c.group == t_.group
                and c.id not in drop
                and np.linalg.norm((c.c - t_.c)[:2])
                < (
                    self._small_r(c, t_)
                    if c.group == "small" and self._has_container(c, t_)
                    else 0.5 * max(np.max(c.size[:2]), 0.1)
                )
                for c in conf
            ):
                drop.add(t_.id)
        if drop:
            self.tracks = [t for t in self.tracks if t.id not in drop]

    @staticmethod
    def _is_container(tr):
        if tr.label_shown is not None:
            return tr.label_shown == "food container"
        return tr.hist.get("food container", 0.0) >= tr.hist.get("drink cup", 0.0)

    def _has_container(self, A, B):
        return self._is_container(A) or self._is_container(B)

    def _small_r(self, A, B):
        """Floor-plane distance within which two small tracks are one object."""
        return max(
            self.p["small_merge_m"], 0.5 * max(np.max(A.size[:2]), np.max(B.size[:2]))
        )

    def label(self, tr):
        if tr.group in GROUP_LABEL:
            return GROUP_LABEL[tr.group]
        best = max(tr.hist, key=tr.hist.get)
        if tr.label_shown is None or (
            best != tr.label_shown
            and tr.hist[best] > 1.5 * tr.hist.get(tr.label_shown, 0)
        ):
            tr.label_shown = best  # hysteresis: a new label must clearly win
        return tr.label_shown

    # ------------------------------------------------------------ the tables' clear part
    def table_clear(self, T_odom_cam, depth_mm, dets=(), robot=()):
        """Which part of each shown table's top (confirmed, p_exist >= show_p) is clear, in this depth frame: a list of dict(tid, top, clear,
        pos_odom, size, yaw) with `top` and `clear` HxW bool masks (clear is part of top). `top`: depth points on the top
        (inside its footprint, within the range-dependent tolerance of its height); `clear`: those at least
        clear_margin_m from anything on it -- a detection's mask (dets as for update()), a tracked object's box, or a
        point clearly taller than the depth noise. Pixels without depth are in neither. `robot`: the robot's links as
        segments (A, B) in odom; a point within clear_robot_m of one and at least clear_robot_above_m above the top is
        the robot's own, not an obstacle, so the arm over the table does not hide it. Pure: changes no track."""
        p = self.p
        if depth_mm is None:
            return []
        tables = [  # the tables render() shows
            tr
            for tr in self.tracks
            if tr.group == "table"
            and tr.confirmed
            and tr.p_exist >= p["show_p"]
            and tr.lo is not None
        ]
        if not tables:
            return []
        T_oc = np.asarray(T_odom_cam, dtype=np.float64)
        H, W = depth_mm.shape
        z = depth_mm.astype(np.float64) / 1000.0
        ok = (z > 0.2) & (z < p["max_range_m"])
        # the points in the camera (xc, yc, z) and in odom (X, Y, Z), a plane per coordinate: an (H, W, 3) array and
        # numpy's norm/cross on it cost several times as much
        xc, yc = self.rays[0] * z, self.rays[1] * z
        X, Y, Z = (
            T_oc[k, 0] * xc + T_oc[k, 1] * yc + T_oc[k, 2] * z + T_oc[k, 3]
            for k in range(3)
        )
        segs = (
            np.asarray(robot, dtype=np.float64)
            if len(robot) and p["clear_robot_m"] > 0
            else None
        )
        # the pixels of detections of what stands on a table (small objects, a microwave), at a score that could
        # start a track: a weak detection's mask can cover half the image (a 0.10 "refrigerator" over the whole
        # counter, bag 2026-12-04_175006). A fridge beside a table shows through its depth and its track's box.
        det_px = np.zeros((H, W), bool)
        for d in dets:
            g = GROUP.get(d["kind"])
            if (
                g not in ("small", "microwave", "holder")
                or d["score"] < p["birth_score"][g]
            ):
                continue
            m = d.get("mask")
            m = m() if callable(m) else m
            if m is not None:
                det_px |= m
        objs = [
            x
            for x in self.tracks
            if x.group != "table" and x.p_exist > 0 and x.lo is not None
        ]
        res, margin = p["clear_cell_m"], p["clear_margin_m"]
        out = []
        for tr in tables:
            top_z = float(tr.hi[2])
            lo = tr.lo[:2] - margin - res
            shape = tuple(
                np.ceil((tr.hi[:2] + margin + res - lo) / res).astype(int) + 1
            )
            hi = lo + np.array(shape) * res
            # the pixels over the table's footprint (plus the margin), and the image window round them: the work below
            # runs on that window only
            near = ok & (X > lo[0]) & (Y > lo[1]) & (X < hi[0]) & (Y < hi[1])
            near &= np.abs(Z - top_z) < 1.5
            if not near.any():
                continue
            ys, xs = np.nonzero(near.any(1))[0], np.nonzero(near.any(0))[0]
            r0, r1, c0, c1 = (
                max(ys[0] - 2, 0),
                min(ys[-1] + 3, H),
                max(xs[0] - 2, 0),
                min(xs[-1] + 3, W),
            )
            w = (slice(r0, r1), slice(c0, c1))
            Xw, Yw, Zw, okw, nearw, detw = X[w], Y[w], Z[w], ok[w], near[w], det_px[w]
            rng = np.sqrt(xc[w] ** 2 + yc[w] ** 2 + z[w] ** 2)
            tol = (
                p["clear_tol_m"]
                + p["clear_tol_growth"]
                * np.clip(rng - p["clear_tol_from_m"], 0, None) ** 2
            )
            tol = np.minimum(tol, p["clear_tol_max_m"])
            h = Zw - top_z
            cand = (
                nearw & (np.abs(h) < tol) & ~detw
            )  # a detected object's base is the object, not the top
            cand[cand] = self._footprint(tr, Xw[cand], Yw[cand])
            top = cand & self._facing_up(Xw, Yw, Zw, okw, cand)
            if not top.any():
                continue
            tall = np.maximum(p["clear_obstacle_m"], 1.5 * tol)
            obst_px = nearw & (((h > tall) & (h < 1.5)) | (detw & (h > -tol)))
            if (
                segs is not None
            ):  # the arm over the top: only the obstacles well above it are tested
                arm = obst_px & (h > p["clear_robot_above_m"])
                if arm.any():
                    arm[arm] = self._near_robot(
                        np.stack([Xw[arm], Yw[arm], Zw[arm]], 1),
                        segs,
                        p["clear_robot_m"],
                    )
                    obst_px &= ~arm
            g = np.zeros(shape, bool)
            ij = np.clip(
                np.floor((np.stack([Xw[obst_px], Yw[obst_px]], 1) - lo) / res).astype(
                    int
                ),
                0,
                np.array(shape) - 1,
            )
            g[ij[:, 0], ij[:, 1]] = True
            for o in objs:  # tracked objects standing on the top, also where this frame does not see them
                if o.lo[2] > top_z + 0.3 or o.hi[2] < top_z - 0.02:
                    continue
                # the cells under the object's (turned) box, in the window of its axis-aligned extent
                oc, osz, oyaw = self.box(o)
                half = np.abs(rot_z(oyaw)[:2, :2]) @ (np.asarray(osz[:2]) / 2)
                a = np.clip(
                    np.floor((oc[:2] - half - lo) / res).astype(int),
                    0,
                    np.array(shape) - 1,
                )
                b = np.clip(
                    np.ceil((oc[:2] + half - lo) / res).astype(int),
                    0,
                    np.array(shape) - 1,
                )
                ii, jj = np.mgrid[a[0] : b[0] + 1, a[1] : b[1] + 1]
                inside = in_box_xy(
                    lo[0] + (ii.ravel() + 0.5) * res,
                    lo[1] + (jj.ravel() + 0.5) * res,
                    oc,
                    osz,
                    oyaw,
                    res,
                )
                g[ii.ravel()[inside], jj.ravel()[inside]] = True
            r = int(np.ceil(margin / res))
            if r > 0 and g.any():
                yy, xx = np.mgrid[-r : r + 1, -r : r + 1]
                g = binary_dilation(g, yy * yy + xx * xx <= r * r)
            ij = np.clip(
                np.floor((np.stack([Xw[top], Yw[top]], 1) - lo) / res).astype(int),
                0,
                np.array(shape) - 1,
            )
            clear_w = np.zeros(top.shape, bool)
            clear_w[top] = ~g[ij[:, 0], ij[:, 1]]
            top_f, clear_f = np.zeros((H, W), bool), np.zeros((H, W), bool)
            top_f[w], clear_f[w] = top, clear_w
            c, size, yaw = self.box(tr)
            out.append(
                dict(
                    tid=tr.id,
                    top=top_f,
                    clear=clear_f,
                    pos_odom=c.copy(),
                    size=size.copy(),
                    yaw=float(yaw),
                )
            )
        return out

    @staticmethod
    def _near_robot(Q, segs, radius):
        """(N,) bool: the points Q (N, 3) within `radius` of a segment of `segs` (M, 2, 3)."""
        near = np.zeros(len(Q), bool)
        # only a point in the box round all the segments can be near one: most tall points over a table are not the
        # robot's (a wall, a shelf), and are dropped here
        ends = segs.reshape(-1, 3)
        box = np.flatnonzero(
            ((Q > ends.min(0) - radius) & (Q < ends.max(0) + radius)).all(1)
        )
        Q, hit = Q[box], np.zeros(len(box), bool)
        for A, B in segs:
            AB = B - A
            d = Q - A
            t = np.clip(d @ AB / max(float(AB @ AB), 1e-12), 0.0, 1.0)
            d -= t[:, None] * AB
            hit |= np.einsum("ij,ij->i", d, d) < radius * radius
        near[box] = hit
        return near

    def _facing_up(self, X, Y, Z, ok, where):
        """Of the pixels `where`, those whose surface faces up: the normal from the neighbours 2 px away (central
        differences, odom) within acos(clear_min_up) of vertical. Border pixels are not."""
        H, W = where.shape
        out = np.zeros((H, W), bool)
        if H < 5 or W < 5:
            return out
        ax, ay, az = (C[2:-2, 4:] - C[2:-2, :-4] for C in (X, Y, Z))
        bx, by, bz = (C[4:, 2:-2] - C[:-4, 2:-2] for C in (X, Y, Z))
        nz = ax * by - ay * bx  # the normal a x b: its z, and its length squared
        nn = (ay * bz - az * by) ** 2 + (az * bx - ax * bz) ** 2 + nz**2
        good = ok[2:-2, 4:] & ok[2:-2, :-4] & ok[4:, 2:-2] & ok[:-4, 2:-2] & (nn > 0)
        out[2:-2, 2:-2] = good & (nz**2 >= self.p["clear_min_up"] ** 2 * nn)
        return out & where

    def _footprint(self, tr, x, y):
        """Inside a table's footprint: a counter's surface cells, a detector table's (turned) box."""
        if tr.surface is not None:
            res = self.support.p["res"]
            cells = np.floor(tr.surface["cells"] / res).astype(np.int64)
            key = lambda i, j: i * (1 << 32) + j  # noqa: E731
            have = np.unique(key(cells[:, 0], cells[:, 1]))
            k = key(
                np.floor(x / res).astype(np.int64), np.floor(y / res).astype(np.int64)
            )
            return np.isin(k, have)
        c, size, yaw = self.box(tr)
        return in_box_xy(x, y, c, size, yaw)

    # ------------------------------------------------------------ output
    def render(self, t, T_odom_cam, depth_mm=None, include_out_of_view=False):
        """Objects to show in the camera frame at stamp t: list of dict(tid, label, box, score, state,
        pos_odom, size, yaw, pos_cam): the 3D box is centred at pos_odom, size along its own axes, turned by yaw about z.
        state is "visible" (in view; box valid), "occluded" (in view behind something) or, with include_out_of_view,
        "out_of_view" (remembered, live, not in the image; box meaningless)."""
        T_co = np.linalg.inv(np.asarray(T_odom_cam, dtype=np.float64))
        out = []
        for tr in self.tracks:
            if not tr.confirmed or tr.p_exist < self.p["show_p"]:
                continue
            box, in_view, occ, _, _ = self._visibility(tr, T_co, depth_mm)
            c, size, yaw = self.box(tr)
            if box is None or not in_view:
                if include_out_of_view:
                    out.append(
                        dict(
                            tid=tr.id,
                            label=self.label(tr),
                            box=np.zeros(4),
                            score=float(tr.score),
                            state="out_of_view",
                            pos_odom=c.copy(),
                            pos_cam=transform(T_co, c[None])[0],
                            size=size.copy(),
                            yaw=float(yaw),
                        )
                    )
                continue
            out.append(
                dict(
                    tid=tr.id,
                    label=self.label(tr),
                    box=self._clip(box),
                    score=float(tr.score),
                    state="occluded" if occ else "visible",
                    pos_odom=c.copy(),
                    pos_cam=transform(T_co, c[None])[0],
                    size=size.copy(),
                    yaw=float(yaw),
                )
            )
        return out
