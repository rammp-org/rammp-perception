# odom3d recording scripts

`record_bag.sh` records what odom3d and the detector read and write into one ROS 2 bag (MCAP), to replay them
offline. Run it on the robot, from its shell (`RMW_IMPLEMENTATION` and `CYCLONEDDS_URI` set as usual):

```bash
object_detection/odom3d/scripts/record_bag.sh                    # scene + wrist + perception -> ~/bags/odom3d/<date>_<time>/
object_detection/odom3d/scripts/record_bag.sh --duration 120     # stops by itself after 2 min
object_detection/odom3d/scripts/record_bag.sh --no-wrist         # scene camera only
object_detection/odom3d/scripts/record_bag.sh --no-perception    # cameras only, to rerun the detector on the bag
object_detection/odom3d/scripts/record_bag.sh --no-check         # no 5 s topic check: start it, then (re)start the stack
```

Ctrl+C stops it; it then prints each topic's count.

| Group        | Topics                                                                                                                                               |                              |
| ------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------- |
| Scene camera | `/scene_camera/color/image_raw`, `/scene_camera/depth/image_rect_raw`, both `camera_info`                                                            | required                     |
| Wrist camera | the same under `/wrist_camera`, plus `/joint_states` (its pose comes from the arm)                                                                   | required unless `--no-wrist` |
| Robot        | `/base/odom`, `/tf`, `/tf_static`; `/arm/robot_description`                                                                                          | required; optional           |
| Perception   | `/perception/object_detections_raw`, `/perception/object_detections`, `/perception/odom3d/markers`, `/perception/scene_segmenter/overlay/compressed` | recorded if publishing       |

Colour and depth are recorded raw, not compressed: odom3d and the segmenter subscribe to them directly on
replay. `--topic T ...` adds any other topic.

Before recording, `check_topics.py` listens for 5 s and prints each topic's rate and data rate. It stops if a
required topic is silent or not advertised, or if the disk can't hold `--duration` (default estimate 5 min).
`--no-check` skips this (it only checks for 20 GB free) and records every topic as soon as it is published, so a
recording started before the stack (re)starts also has its startup; a topic that never comes up is just missing
from the bag.
On snorlax the scene camera and perception are ~23 MB/s; the wrist camera adds about as much again.

The detections' message type comes from `rammp_perception_interfaces`. The base ROS install lacks it, so the
script sources `ROS_OVERLAY` (default `~/ros2_ws/install/setup.bash`). Without it, those topics show as
"type not installed" and are left out. `BAG_STORAGE=sqlite3` uses rosbag2's default storage instead of MCAP.
