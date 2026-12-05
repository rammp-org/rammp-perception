#!/usr/bin/env bash
# Record the scene and wrist cameras (and what odom3d reads and writes) into one ROS 2 bag, to replay
# object detection / odom3d offline. Ctrl+C to stop, or --duration S.
#
#   object_detection/odom3d/scripts/record_bag.sh [out dir (default ~/bags/odom3d)] [--duration S] [--no-wrist] [--no-perception] [--no-check] [--topic T ...]
#
# Topics (the set of ~/bags/perception/nov_19_perception_bag):
#   scene camera   /scene_camera/color/image_raw + camera_info, /scene_camera/depth/image_rect_raw + camera_info
#                  (raw, not compressed: odom3d and the segmenter subscribe to these directly on replay)
#   wrist camera   the same under /wrist_camera (--no-wrist leaves it out)
#   perception     /perception/object_detections_raw (detector), /perception/object_detections (odom3d),
#                  /perception/odom3d/markers, /perception/scene_segmenter/overlay/compressed  (optional: recorded
#                  if publishing; --no-perception leaves them out, e.g. to rerun the detector on the bag)
#   robot          /base/odom, /tf, /tf_static, /joint_states (required with the wrist camera), /arm/robot_description
# Raw colour + depth of both cameras is ~40 MB/s: ~12 GB for 5 min.
#
# ROS_OVERLAY (default ~/ros2_ws/install/setup.bash) is sourced for rammp_perception_interfaces.
# Before recording it listens 5 s and stops if a camera stream, the odometry or the joint states are silent, or
# the disk is short. --no-check skips that and records every topic as it appears: start the recorder first, then
# (re)start the stack, and the bag has its startup too. Bag: <out dir>/<YYYY-MM-DD_HHMMSS>/ (MCAP; BAG_STORAGE=sqlite3 for rosbag2's default).
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
out="$HOME/bags/odom3d"
[ $# -gt 0 ] && [ "${1#--}" = "$1" ] && { out=$1; shift; }
duration=0 wrist=1 perception=1 check=1 extra=()
while [ $# -gt 0 ]; do
	case "$1" in
	--duration) duration=$2; shift 2 ;;
	--no-wrist) wrist=0; shift ;;
	--no-perception) perception=0; shift ;;
	--no-check) check=0; shift ;;
	--topic) shift; while [ $# -gt 0 ] && [ "${1#--}" = "$1" ]; do extra+=("$1"); shift; done ;;
	*) echo "unknown option $1" >&2; exit 2 ;;
	esac
done
cam() { echo "/$1/color/image_raw /$1/color/camera_info /$1/depth/image_rect_raw /$1/depth/camera_info"; }
required="$(cam scene_camera) /base/odom /tf /tf_static"
optional="/arm/robot_description ${extra[*]:-}"
# the wrist camera rides on the arm: its pose needs the joint states (the scene camera's mount is fixed)
if [ $wrist = 1 ]; then required="$required $(cam wrist_camera) /joint_states"; else optional="$optional /joint_states"; fi
[ $perception = 1 ] && optional="$optional /perception/object_detections_raw /perception/object_detections /perception/odom3d/markers /perception/scene_segmenter/overlay/compressed"

set +u  # ROS setup scripts read unset variables
source "${ROS_SETUP:-/opt/ros/${ROS_DISTRO:-humble}/setup.bash}"
# the workspace with rammp_perception_interfaces (the detections' message type), or rosbag2 can't record them
overlay=${ROS_OVERLAY:-$HOME/ros2_ws/install/setup.bash}
[ -f "$overlay" ] && source "$overlay" || echo "WARN no $overlay: perception topics can't be recorded (set ROS_OVERLAY)" >&2
set -u
[ "${RMW_IMPLEMENTATION:-}" = rmw_cyclonedds_cpp ] && [ -n "${CYCLONEDDS_URI:-}" ] ||
	echo "WARN RMW_IMPLEMENTATION / CYCLONEDDS_URI not set as on the robot's shell: topics may be invisible" >&2
storage=${BAG_STORAGE:-mcap}
[ "$storage" != mcap ] || ros2 pkg prefix rosbag2_storage_mcap >/dev/null 2>&1 ||
	{ echo "no rosbag2_storage_mcap: sudo apt install ros-humble-rosbag2-storage-mcap" >&2; exit 1; }
mkdir -p "$out"
if [ $check = 1 ]; then
	echo "== listening 5 s"
	# python3 -s: skip ~/.local site-packages (numpy 2 builds there clash with ROS 2 Humble's)
	line=$(python3 -s "$here/check_topics.py" --seconds 5 --out "$out" \
		--duration "$([ "$duration" = 0 ] && echo 300 || echo "$duration")" --required $required --optional $optional | tail -1) ||
		{ echo "== not recording: fix the FAIL lines above" >&2; exit 1; }
	read -r -a topics <<<"${line#== }"
else
	# no listening: the recorder subscribes to each topic once it is published (e.g. while the stack restarts)
	free_gb=$(df -BG --output=avail "$out" | tail -1 | tr -dc 0-9)
	[ "$free_gb" -ge 20 ] || { echo "== not recording: only ${free_gb} GB free in $out" >&2; exit 1; }
	read -r -a topics <<<"$required $optional"
	echo "== not checking topics (--no-check): ${#topics[@]} topics are recorded as they appear"
fi
bag="$out/$(date +%F_%H%M%S)"
# --foreground: without it timeout runs the recorder in a background process group, where Ctrl+C never reaches
# it and the kernel stops it the moment it touches the terminal.
limit=()
[ "$duration" = 0 ] || limit=(timeout --foreground -s INT "$duration")
# fixed QoS for TF: rosbag2 otherwise copies the durability of the publishers it sees first, and a transient-local
# /tf publisher (or one seen first while the stack starts) makes it ignore every volatile /tf publisher.
# Volatile accepts both; /tf_static stays transient-local so the latched transforms arrive.
qos=$(mktemp --suffix .yaml)
cat >"$qos" <<'YAML'
/tf:
  history: keep_last
  depth: 1000
  reliability: reliable
  durability: volatile
/tf_static:
  history: keep_last
  depth: 1000
  reliability: reliable
  durability: transient_local
YAML
echo "== recording ${#topics[@]} topics into $bag (Ctrl+C to stop)"
trap ':' INT  # Ctrl+C reaches the recorder, which closes the bag; this script then lists what it got
${limit[@]+"${limit[@]}"} ros2 bag record -s "$storage" --qos-profile-overrides-path "$qos" -o "$bag" "${topics[@]}" || true
rm -f "$qos"
trap - INT
echo "== $bag"
ros2 bag info "$bag" 2>/dev/null | sed -n '/Duration/p;/Topic information/,$p' | sed -E 's/ +Serialization Format: cdr//'
