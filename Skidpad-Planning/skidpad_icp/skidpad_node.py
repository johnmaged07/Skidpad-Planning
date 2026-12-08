#!/usr/bin/env python3
"""
skidpad_node.py — ROS 2 Node Wrapper for the Skidpad ICP Pipeline
==================================================================

Subscribes
----------
  /slam/cones        ConeArrayWithCovariance   — SLAM-detected cones (from eufs_msgs)
  /odometry/filtered Odometry                  — Vehicle pose (position + heading)

Publishes
---------
  /skidpad/path      Path          — Lookahead waypoint segment for the controller
  /skidpad/status    String        — Pipeline status text (phase, residual, progress)
  /skidpad/progress  Float64       — Completion fraction 0.0 → 1.0

Parameters (all overridable via launch / CLI)
----------
  use_ground_truth     bool   — Subscribe to /ground_truth/cones instead (default: false)
  min_cones            int    — Min cones before attempting registration (default: 8)
  validation_count     int    — Consecutive ICP passes to accept (default: 3)
  lookahead_distance   float  — Metres of path published ahead (default: 25.0)
  publish_rate         float  — Hz at which pipeline.update() is called (default: 20.0)

Coordinate frames
-----------------
  'map'   — The SLAM / odometry frame
  'base_link' — The vehicle frame (for path transforms if needed)

Usage
-----
  ros2 run skidpad_icp skidpad_node
  ros2 run skidpad_icp skidpad_node --ros-args -p use_ground_truth:=true

With eufs_sim
-------------
  1. Launch the simulator:
       ros2 launch eufs_launcher eufs_launcher.launch.py
  2. Set the track to 'skidpad'
  3. Launch this node:
       ros2 run skidpad_icp skidpad_node --ros-args -p use_ground_truth:=true
"""

from __future__ import annotations

import math
from typing import Dict, Optional

import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy

from nav_msgs.msg import Odometry, Path
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import String, Float64, Bool

# eufs_msgs — the standard FS-AI simulator message types
# If eufs_msgs is not installed, fall back to a lightweight shim (see below)
try:
    from eufs_msgs.msg import ConeArrayWithCovariance
    HAS_EUFS_MSGS = True
except ImportError:
    HAS_EUFS_MSGS = False

# Our pipeline modules (must be on PYTHONPATH or in the same package)
from skidpad_pipeline import SkidpadPipeline, PipelineConfig, PipelinePhase
from skidpad_template import SkidpadConfig
from skidpad_icp import ICPConfig
from skidpad_slicer import SlicerConfig


def yaw_from_quaternion(q) -> float:
    """Extract yaw from a geometry_msgs Quaternion."""
    siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny_cosp, cosy_cosp)


def cone_msg_to_dict(msg) -> Dict[str, np.ndarray]:
    """
    Convert a ConeArrayWithCovariance message to the dict format
    expected by SkidpadPipeline.update():
        {"blue": (N,2), "yellow": (M,2), "orange_big": (K,2), "all": (N+M+K,2)}
    """
    result: Dict[str, np.ndarray] = {}
    parts = []

    for field_name, key in [
        ("blue_cones", "blue"),
        ("yellow_cones", "yellow"),
        ("orange_cones", "orange_small"),
        ("big_orange_cones", "orange_big"),
        ("unknown_color_cones", "unknown"),
    ]:
        cones = getattr(msg, field_name, [])
        if cones:
            arr = np.array([[c.point.x, c.point.y] for c in cones])
            result[key] = arr
            parts.append(arr)

    if parts:
        result["all"] = np.vstack(parts)
    else:
        result["all"] = np.zeros((0, 2))

    return result


def transform_cones_to_map(
    cones_dict: Dict[str, np.ndarray],
    vehicle_xy: np.ndarray,
    vehicle_heading: float,
) -> Dict[str, np.ndarray]:
    """Transform 2D cone coordinates from vehicle frame (base_link) to map frame."""
    c = math.cos(vehicle_heading)
    s = math.sin(vehicle_heading)
    R = np.array([[c, -s], [s, c]])
    transformed: Dict[str, np.ndarray] = {}
    for key, pts in cones_dict.items():
        if isinstance(pts, np.ndarray) and pts.ndim == 2 and len(pts) > 0:
            transformed[key] = (R @ pts.T).T + vehicle_xy
        else:
            transformed[key] = pts
    return transformed


class SkidpadNode(Node):
    """ROS 2 wrapper around SkidpadPipeline."""

    def __init__(self):
        super().__init__("skidpad_node")

        # ---- Declare parameters ----
        self.declare_parameter("use_ground_truth", False)
        self.declare_parameter("cones_topic", "")
        self.declare_parameter("odom_topic", "/odometry/filtered")
        self.declare_parameter("path_topic", "/skidpad/path")
        self.declare_parameter("cones_in_vehicle_frame", "auto")
        self.declare_parameter("min_cones", 8)
        self.declare_parameter("validation_count", 3)
        self.declare_parameter("lookahead_distance", 25.0)
        self.declare_parameter("publish_rate", 20.0)
        self.declare_parameter("frame_id", "map")

        use_gt = self.get_parameter("use_ground_truth").value
        cones_topic_param = self.get_parameter("cones_topic").value
        odom_topic = self.get_parameter("odom_topic").value
        path_topic = self.get_parameter("path_topic").value
        self.cones_in_vehicle_frame = str(
            self.get_parameter("cones_in_vehicle_frame").value
        ).lower()
        min_cones = self.get_parameter("min_cones").value
        val_count = self.get_parameter("validation_count").value
        lookahead = self.get_parameter("lookahead_distance").value
        rate_hz = self.get_parameter("publish_rate").value
        self.frame_id = self.get_parameter("frame_id").value

        # ---- Build pipeline ----
        cfg = PipelineConfig(
            skidpad=SkidpadConfig(),
            icp=ICPConfig(),
            slicer=SlicerConfig(lookahead_distance=lookahead),
            min_cones_for_registration=min_cones,
            validation_count=val_count,
        )
        self.pipeline = SkidpadPipeline(cfg)
        self.get_logger().info(
            f"Pipeline created: {len(self.pipeline.cone_map['all'])} template cones, "
            f"{self.pipeline.template_path.shape[0]} path waypoints"
        )

        # ---- Latest data cache ----
        self._latest_cones: Optional[Dict[str, np.ndarray]] = None
        self._latest_cones_frame: str = ""
        self._vehicle_xy: Optional[np.ndarray] = None
        self._vehicle_heading: float = 0.0
        self._initialised = False
        self._last_logged_pct: int = -1
        self._logged_complete: bool = False

        # ---- QoS: best-effort for high-rate sensor data ----
        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        # ---- Subscribers ----
        # Cone topic
        if HAS_EUFS_MSGS:
            cone_topic = cones_topic_param or (
                "/ground_truth/cones" if use_gt else "/slam/cones"
            )
            self.cone_sub = self.create_subscription(
                ConeArrayWithCovariance, cone_topic,
                self._cone_callback, sensor_qos,
            )
            self.get_logger().info(f"Subscribed to {cone_topic} (ConeArrayWithCovariance)")
        else:
            self.get_logger().warn(
                "eufs_msgs not found — cone subscriber NOT created. "
                "Install eufs_msgs or publish cones manually."
            )

        # Odometry
        self.odom_sub = self.create_subscription(
            Odometry, odom_topic,
            self._odom_callback, sensor_qos,
        )
        self.get_logger().info(f"Subscribed to {odom_topic} (Odometry)")

        # ---- Publishers ----
        self.path_pub = self.create_publisher(Path, path_topic, 10)
        self.status_pub = self.create_publisher(String, "/skidpad/status", 10)
        self.progress_pub = self.create_publisher(Float64, "/skidpad/progress", 10)
        self.finished_pub = self.create_publisher(Bool, "/skidpad/finished", 10)

        # ---- Timer-driven main loop ----
        period = 1.0 / rate_hz
        self.timer = self.create_timer(period, self._timer_callback)
        self.get_logger().info(f"Pipeline loop running at {rate_hz} Hz")

    # ------------------------------------------------------------------
    # Callbacks
    # ------------------------------------------------------------------

    def _cone_callback(self, msg):
        """Cache the latest cone observation and its source frame."""
        self._latest_cones_frame = getattr(msg.header, "frame_id", "")
        self._latest_cones = cone_msg_to_dict(msg)

    def _odom_callback(self, msg: Odometry):
        """Cache the latest vehicle pose."""
        p = msg.pose.pose.position
        self._vehicle_xy = np.array([p.x, p.y])
        self._vehicle_heading = yaw_from_quaternion(msg.pose.pose.orientation)

    def _cones_need_vehicle_to_map(self) -> bool:
        if self.cones_in_vehicle_frame in ("true", "1", "yes"):
            return True
        if self.cones_in_vehicle_frame in ("false", "0", "no"):
            return False
        frame = self._latest_cones_frame.lower()
        return frame.endswith("base_link") or frame.endswith("base_footprint")

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    def _timer_callback(self):
        """Called at publish_rate Hz — runs one pipeline tick."""
        # Need pose at minimum
        if self._vehicle_xy is None:
            return

        # --- Phase 1: initialise on first odom ---
        if not self._initialised:
            self.pipeline.initialise(self._vehicle_xy, self._vehicle_heading)
            self._initialised = True
            self.get_logger().info(
                f"Pipeline initialised at ({self._vehicle_xy[0]:.1f}, "
                f"{self._vehicle_xy[1]:.1f}), heading "
                f"{math.degrees(self._vehicle_heading):.1f}°"
            )

        # Need cones for registration (tracking/complete do not need cones)
        if self._latest_cones is None and self.pipeline.phase not in (
            PipelinePhase.TRACKING,
            PipelinePhase.COMPLETE,
        ):
            return

        # --- Run one pipeline update ---
        cones = self._latest_cones if self._latest_cones is not None else {"all": np.zeros((0, 2))}
        if self._latest_cones is not None and self._cones_need_vehicle_to_map():
            cones = transform_cones_to_map(cones, self._vehicle_xy, self._vehicle_heading)

        output = self.pipeline.update(
            slam_cones=cones,
            vehicle_xy=self._vehicle_xy,
            vehicle_heading=self._vehicle_heading,
        )

        # --- Publish status ---
        status_msg = String()
        status_msg.data = f"[{output.phase.value}] {output.message}"
        self.status_pub.publish(status_msg)

        progress_msg = Float64()
        progress_msg.data = output.progress
        self.progress_pub.publish(progress_msg)

        finished_msg = Bool()
        finished_msg.data = (output.phase == PipelinePhase.COMPLETE)
        self.finished_pub.publish(finished_msg)

        # --- Publish path segment (or empty Path when complete so controller stops) ---
        if output.phase == PipelinePhase.COMPLETE:
            self.path_pub.publish(self._segment_to_path_msg(np.zeros((0, 4))))
        elif output.segment is not None and len(output.segment) > 0:
            path_msg = self._segment_to_path_msg(output.segment)
            self.path_pub.publish(path_msg)

        # --- Log phase transitions ---
        if output.phase == PipelinePhase.VALIDATED:
            self.get_logger().info(f"✓ ICP VALIDATED — {output.message}")
        elif output.phase == PipelinePhase.COMPLETE:
            if not self._logged_complete:
                self._logged_complete = True
                self.get_logger().info("✓ FIGURE-8 COMPLETE — skidpad finished! Stopping.")
        elif output.phase == PipelinePhase.TRACKING and output.segment is not None:
            pct = int(output.progress * 100)
            if pct % 5 == 0 and pct != self._last_logged_pct:
                self._last_logged_pct = pct
                self.get_logger().info(
                    f"Tracking: {output.progress:.1%} | "
                    f"segment: {len(output.segment)} pts"
                )

    def _segment_to_path_msg(self, segment: np.ndarray) -> Path:
        """
        Convert an (L, 4) [x, y, ψ, κ] segment to a nav_msgs/Path.

        The heading ψ is encoded into the pose orientation quaternion.
        The curvature κ is stored in pose.position.z (convention shared
        with the controller node — zero altitude plane).
        """
        path_msg = Path()
        path_msg.header.stamp = self.get_clock().now().to_msg()
        path_msg.header.frame_id = self.frame_id

        for wp in segment:
            ps = PoseStamped()
            ps.header = path_msg.header
            ps.pose.position.x = float(wp[0])
            ps.pose.position.y = float(wp[1])
            ps.pose.position.z = float(wp[3])  # curvature κ in z

            # Encode heading ψ as a 2D quaternion (rotation about z)
            half_yaw = float(wp[2]) / 2.0
            ps.pose.orientation.z = math.sin(half_yaw)
            ps.pose.orientation.w = math.cos(half_yaw)

            path_msg.poses.append(ps)

        return path_msg


# -----------------------------------------------------------------------
# Entry point
# -----------------------------------------------------------------------

def main(args=None):
    rclpy.init(args=args)
    node = SkidpadNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("Shutting down skidpad_node…")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
