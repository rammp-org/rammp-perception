#!/usr/bin/env bash
# Record what the UI integration needs into one ROS 2 bag, on the robot. Ctrl+C to stop.
#
#   scripts/record_ui_bag.sh [out dir] [--duration S] [--no-depth] [--raw-color] [--no-tf-check] [--topic T ...]
#
# Recorded (about 36 MB/s, ~2.2 GB a minute):
#   fisheyes     the six /fisheye_*/image_raw/compressed (30 fps) and their camera_info
#   scene        /scene_camera/color/image_raw/compressed, /scene_camera/depth/image_rect_raw (16-bit mm,
#                registered to the colour image), both camera_info (15 fps); --raw-color adds the
#                uncompressed colour (+12 MB/s)
#   depth        the fisheye depth node's outputs: each fisheye's metric depth (/fisheye_depth/<camera>/
#                depth/image, 16-bit mm, and its camera_info, every frame; the view's frame is on /tf_static),
#                the surround view, zone, obstacles, nearest, clearance, and each camera's colourised depth
#                and view image (--no-depth: without them)
#   calibration  /tf_static (every camera's mount), /tf, /base/odom, /joint_states
#
# Bag: <out dir, default ~/bags/ui>/<YYYY-MM-DD_HHMMSS>/, MCAP. Before recording it listens 5 s and stops on
# a failure:
#   - a fisheye below 20 fps, or the scene camera's colour or depth silent;
#   - the depth node not publishing (start it: /var/tmp/fisheye_depth/run.sh, or pass --no-depth);
#   - /tf_static's fisheye mounts not those in the deployment's transforms/cameras.yaml (ROBOT, default
#     rammp-deployments december_2026/config/robots/current): static_tf reads that file once, at start-up,
#     so after a pull it keeps publishing the old mounts until it is restarted (--no-tf-check: record anyway);
#   - too little disk for --duration (default: 10 min).
# After Ctrl+C (or --duration) it prints each topic's message count.
set -euo pipefail
out="$HOME/bags/ui"
duration=0 depth=1 raw_color=0 tf_check=1 extra=()
if [ $# -gt 0 ] && [ "${1#--}" = "$1" ]; then
	out=$1
	shift
fi
while [ $# -gt 0 ]; do
	case "$1" in
	--duration) duration=$2; shift 2 ;;
	--no-depth) depth=0; shift ;;
	--raw-color) raw_color=1; shift ;;
	--no-tf-check) tf_check=0; shift ;;
	--topic) shift; while [ $# -gt 0 ] && [ "${1#--}" = "$1" ]; do extra+=("$1"); shift; done ;;
	-h | --help) sed -n '2,25p' "$0"; exit 0 ;;
	*) echo "unknown option $1" >&2; exit 2 ;;
	esac
done
ROBOT=${ROBOT:-$HOME/rammp-deployments/december_2026/config/robots/current}
set +u # ROS setup scripts read unset variables
source "${ROS_SETUP:-/opt/ros/${ROS_DISTRO:-humble}/setup.bash}"
set -u
# The DDS settings are the robot shell's (rammp-base owns them); unset, the topics may be invisible
[ "${RMW_IMPLEMENTATION:-}" = rmw_cyclonedds_cpp ] && [ -n "${CYCLONEDDS_URI:-}" ] ||
	echo "WARN RMW_IMPLEMENTATION / CYCLONEDDS_URI not set as on the robot's shell: topics may be invisible" >&2
ros2 pkg prefix rosbag2_storage_mcap >/dev/null 2>&1 ||
	{ echo "no rosbag2_storage_mcap: sudo apt install ros-humble-rosbag2-storage-mcap" >&2; exit 1; }

cams=(fisheye_front_left fisheye_front_right fisheye_side_left fisheye_side_right fisheye_rear_left fisheye_rear_right)
topics=()
for c in "${cams[@]}"; do topics+=("/$c/image_raw/compressed" "/$c/camera_info"); done
topics+=(/scene_camera/color/image_raw/compressed /scene_camera/color/camera_info
	/scene_camera/depth/image_rect_raw /scene_camera/depth/camera_info)
[ "$raw_color" = 0 ] || topics+=(/scene_camera/color/image_raw)
if [ "$depth" = 1 ]; then
	topics+=(/fisheye_depth/surround/compressed /fisheye_depth/zone /fisheye_depth/obstacles
		/fisheye_depth/nearest /fisheye_depth/clearance)
	for c in "${cams[@]}"; do
		topics+=("/fisheye_depth/$c/depth/image" "/fisheye_depth/$c/depth/camera_info"
			"/fisheye_depth/$c/depth/compressed" "/fisheye_depth/$c/view/compressed")
	done
fi
topics+=(/tf /tf_static /base/odom /joint_states)
topics+=(${extra[@]+"${extra[@]}"})

# ---- the 5 s check
mkdir -p "$out"
need_gb=$(((${duration/#0/600} * 38 + 1023) / 1024 + 5))
free_gb=$(df -BG --output=avail "$out" | tail -1 | tr -dc 0-9)
echo "== checking topics for 5 s (disk: $free_gb GB free, ~$need_gb GB needed)"
# python3 -s: skip ~/.local site-packages (numpy 2 / OpenCV builds there clash with ROS 2 Humble's)
TF_CHECK=$tf_check DEPTH=$depth CAMERAS="${cams[*]}" CAMERAS_YAML="$ROBOT/transforms/cameras.yaml" python3 -s - <<'EOF' || { echo "== not recording: fix the FAIL lines above" >&2; exit 1; }
import os, sys, time
import rclpy, yaml
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CompressedImage, Image
from std_msgs.msg import Float32

cams = os.environ["CAMERAS"].split()
watch = {f"/{c}/image_raw/compressed": (CompressedImage, 20.0) for c in cams}
watch["/scene_camera/color/image_raw/compressed"] = (CompressedImage, 5.0)
watch["/scene_camera/depth/image_rect_raw"] = (Image, 5.0)
if os.environ["DEPTH"] == "1":
    watch["/fisheye_depth/nearest"] = (Float32, 1.0)
    for c in cams:
        watch[f"/fisheye_depth/{c}/depth/image"] = (Image, 1.0)
rclpy.init()
node = rclpy.create_node("ui_bag_check")
count = {t: 0 for t in watch}
def counter(t):
    def f(_):
        count[t] += 1
    return f
for t, (typ, _) in watch.items():
    node.create_subscription(typ, t, counter(t), qos_profile_sensor_data, raw=True)
from tf2_ros import Buffer, TransformListener
tf = Buffer()
listener = TransformListener(tf, node)
t0 = time.monotonic()
while time.monotonic() - t0 < 5.0:
    rclpy.spin_once(node, timeout_sec=0.1)
fail = 0
for t, (_, min_hz) in watch.items():
    hz = count[t] / 5.0
    bad = hz < min_hz
    hint = "  (start the depth node: /var/tmp/fisheye_depth/run.sh, or --no-depth)" if bad and t.startswith("/fisheye_depth") else ""
    print(f"  {'FAIL' if bad else 'ok  '} {t:45s} {hz:5.1f} Hz (want >= {min_hz:g}){hint}")
    fail += bad
# the mounts on /tf_static against the deployment's cameras.yaml
path = os.environ["CAMERAS_YAML"]
if os.environ["TF_CHECK"] != "1":
    print("  skip /tf_static's mounts not checked (--no-tf-check)")
    sys.exit(1 if fail else 0)
try:
    conf = yaml.safe_load(open(path))
    entries = {}
    def walk(d):
        if isinstance(d, dict):
            if "child" in d and "xyz" in d:
                entries[d["child"]] = d
            for v in d.values():
                walk(v)
    walk(conf)
except OSError as e:
    print(f"  WARN cannot read {path} ({e}): /tf_static's mounts not checked")
    entries = {}
for c in cams:
    e = entries.get(c)
    if e is None:
        continue
    try:
        x = tf.lookup_transform(e["parent"], c, rclpy.time.Time()).transform.translation
    except Exception as ex:
        print(f"  FAIL /tf_static has no {e['parent']} -> {c} ({type(ex).__name__})")
        fail += 1
        continue
    d = sum((a - b) ** 2 for a, b in zip((x.x, x.y, x.z), e["xyz"])) ** 0.5
    if d > 0.01:
        print(f"  FAIL /tf_static puts {c} {d:.2f} m from cameras.yaml: restart static_tf (it read an older file)")
        fail += 1
    else:
        print(f"  ok   /tf_static {c} mount matches cameras.yaml")
sys.exit(1 if fail else 0)
EOF
[ "$free_gb" -ge "$need_gb" ] || { echo "FAIL $free_gb GB free, ~$need_gb GB needed" >&2; exit 1; }

# ---- record
qos=$(mktemp --suffix=.yaml)
cat >"$qos" <<'EOF'
/tf_static:
  durability: transient_local
  reliability: reliable
  history: keep_all
/tf:
  durability: volatile
  reliability: reliable
  history: keep_last
  depth: 100
EOF
bag="$out/$(date +%F_%H%M%S)"
# --duration: SIGINT after that long, as Ctrl+C would. --foreground keeps the recorder in the terminal's
# foreground (in a background process group Ctrl+C never reaches it, and it stops on touching the tty).
limit=()
[ "$duration" = 0 ] || limit=(timeout --foreground -s INT "$duration")
echo "== recording ${#topics[@]} topics into $bag (Ctrl+C to stop)"
# Ctrl+C reaches the recorder too, which closes the bag; the trap only keeps this script alive to report.
trap ':' INT
${limit[@]+"${limit[@]}"} ros2 bag record -s mcap --qos-profile-overrides-path "$qos" -o "$bag" "${topics[@]}" >"$out/.record.log" 2>&1 || true
trap - INT
rm -f "$qos"
info=$(ros2 bag info "$bag")
sed -n 's/^.*Topic: \([^ ]*\) .*Count: \([0-9]*\).*/  \2\t\1/p' <<<"$info" | sort -k2
missing=0
for t in "${topics[@]}"; do
	[[ $info == *"Topic: $t "* ]] || { echo "  MISSING $t"; missing=1; }
done
du -sh "$bag" | sed 's/^/== done: /'
[ "$missing" = 0 ] || echo "== some topics never published (above); see $out/.record.log" >&2
