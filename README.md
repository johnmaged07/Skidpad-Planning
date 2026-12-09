# `skidpad_icp` — ROS 2 Skidpad ICP Prior-Map Registration & Path Tracking

ROS 2 (`ament_python`) node implementing pure 2D ICP prior-map registration and monotonic figure-8 path slicing for the ASURT Formula Student AI stack.

Defaults to the **`Simulation-27` (`Competition2027` / FS-UK D4.1)** skidpad template (`R = 9.125 m`, `16` inner / `13` outer cones, `layout:="fs27"`), with `layout:="eufs"` kept as a fallback preset.

## Package Contents

- `skidpad_node.py` — ROS 2 node wrapper (`SkidpadNode`)
- `skidpad_pipeline.py` — 4-phase state machine (`UNINITIALISED -> INITIALISED -> REGISTERING -> VALIDATED -> TRACKING -> COMPLETE`)
- `skidpad_template.py` — Canonical FSG skidpad cones & figure-8 path generator
- `skidpad_icp.py` — Two-stage registration (Circle-centre relocalization + Kabsch-Umeyama SVD ICP refinement)
- `skidpad_slicer.py` — Monotonic forward-window lookahead path slicer
- `launch/skidpad_launch.py` — Launch file with CLI-overridable parameters

## ROS 2 Topics

### Subscribed
| Topic | Type | Notes |
|---|---|---|
| `/odom` | `nav_msgs/msg/Odometry` | `frame_id='map'`, `qos_profile_sensor_data` |
| `/map/global_cones` | `asurt_msgs/msg/LandmarkArray` | `frame_id='map'`, QoS `10` (preferred when `input_source='auto'`) |
| `/perception_landmarks` | `asurt_msgs/msg/LandmarkArray` | `frame_id='base_link'`, QoS `10` (transformed via timestamped odom history) |

### Published
| Topic | Type | Notes |
|---|---|---|
| `/planning/skidpad/path` | `nav_msgs/msg/Path` | Lookahead waypoints (`pose.position.(x, y)`, heading in `pose.orientation`, curvature in `pose.position.z`). Cleared to empty when complete. |
| `/planning/skidpad/markers` | `visualization_msgs/msg/MarkerArray` | RViz `LINE_STRIP` preview |
| `/planning/skidpad/status` | `std_msgs/msg/String` | JSON status (`mode`, `phase`, `source`, `progress`, `finished`, `points`, `message`) |
| `/skidpad/progress` | `std_msgs/msg/Float64` | Completion fraction `0.0` to `1.0` |
| `/skidpad/finished` | `std_msgs/msg/Bool` | `true` once the figure-8 finishes (stop signal) |

## Build & Run
```bash
cp -r skidpad_icp ~/ros2_ws/src/
cd ~/ros2_ws
colcon build --packages-select skidpad_icp
source install/setup.bash

ros2 launch skidpad_icp skidpad_launch.py