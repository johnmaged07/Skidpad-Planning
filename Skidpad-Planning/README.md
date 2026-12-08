[README.md](https://github.com/user-attachments/files/35685808/README.md)
# `skidpad_icp` — ROS 2 Skidpad ICP Prior-Map Registration & Path Tracking

ROS 2 (`ament_python`) wrapper around the 4-phase Skidpad ICP pipeline for Formula Student AI (`eufs_sim` compatible).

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
| `/slam/cones` (or `/ground_truth/cones` if `use_ground_truth:=true`) | `eufs_msgs/msg/ConeArrayWithCovariance` | Auto-transforms from `base_link`/`base_footprint` to `map` if needed |
| `/odometry/filtered` | `nav_msgs/msg/Odometry` | Vehicle pose `(x, y, yaw)` |

### Published
| Topic | Type | Notes |
|---|---|---|
| `/skidpad/path` | `nav_msgs/msg/Path` | Lookahead waypoints: `pose.position.(x, y)`, heading $\psi$ in `pose.orientation`, curvature $\kappa$ in `pose.position.z` |
| `/skidpad/status` | `std_msgs/msg/String` | `[phase] message` |
| `/skidpad/progress` | `std_msgs/msg/Float64` | Completion fraction `0.0` to `1.0` |

## Parameters

| Parameter | Default | Description |
|---|---|---|
| `use_ground_truth` | `false` | Subscribe to `/ground_truth/cones` instead of `/slam/cones` |
| `cones_topic` | `""` | Explicit cone topic override (empty = auto) |
| `odom_topic` | `"/odometry/filtered"` | Odometry topic |
| `path_topic` | `"/skidpad/path"` | Output waypoint path topic |
| `cones_in_vehicle_frame` | `"auto"` | `"auto"`, `"true"`, or `"false"` |
| `min_cones` | `8` | Minimum cones before running ICP |
| `validation_count` | `3` | Consecutive valid ICP passes before locking & tracking |
| `lookahead_distance` | `25.0` | Lookahead distance (m) for sliced path |
| `publish_rate` | `20.0` | Node loop frequency (Hz) |
| `frame_id` | `"map"` | Header `frame_id` for `/skidpad/path` |

## Build & Run in Simulation

1. Copy the `skidpad_icp` folder into your ROS 2 workspace `src/`:
   ```bash
   cp -r skidpad_icp ~/ros2_ws/src/
   cd ~/ros2_ws
   colcon build --packages-select skidpad_icp
   source install/setup.bash
   ```
2. Launch `eufs_sim` on the `skidpad` track.
3. Run with ground truth cones first to verify control tracking:
   ```bash
   ros2 launch skidpad_icp skidpad_launch.py use_ground_truth:=true
   ```
4. Switch to your SLAM cones once verified:
   ```bash
   ros2 launch skidpad_icp skidpad_launch.py cones_topic:=/slam/cones odom_topic:=/odometry/filtered
   ```
5. Monitor topics:
   ```bash
   ros2 topic echo /skidpad/status
   ros2 topic echo /skidpad/progress
   ros2 topic hz /skidpad/path
   ```
