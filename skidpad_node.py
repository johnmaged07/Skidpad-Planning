#!/usr/bin/env python3
"""
skidpad_node.py — ROS 2 Node Wrapper for the Skidpad ICP Pipeline
==================================================================

Matches the ASURT planning ROS 2 contract:

Subscribes
----------
  /odom                  nav_msgs/Odometry           (frame_id='map', sensor_data QoS)
  /map/global_cones      asurt_msgs/LandmarkArray    (frame_id='map', QoS 10)
  /perception_landmarks  asurt_msgs/LandmarkArray    (frame_id='base_link', QoS 10)

Publishes
---------
  /planning/skidpad/path     nav_msgs/Path               — Lookahead waypoints for control
  /planning/skidpad/markers  visualization_msgs/MarkerArray — RViz LINE_STRIP preview
  /planning/skidpad/status   std_msgs/String             — JSON status (phase, residual, progress)
  /skidpad/progress          std_msgs/Float64            — Completion fraction 0.0 -> 1.0
  /skidpad/finished          std_msgs/Bool               — True once figure-8 finishes (stop)
"""

from __future__ import annotations

from collections import deque
import json
import math
import time
from typing import Deque, Dict, Optional, Tuple

import numpy as np

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from asurt_msgs.msg import LandmarkArray
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry, Path
from std_msgs.msg import Bool, Float64, String
from visualization_msgs.msg import Marker, MarkerArray

from skidpad_pipeline import PipelineConfig, PipelinePhase, SkidpadPipeline
from skidpad_template import SkidpadConfig
from skidpad_icp import ICPConfig
from skidpad_slicer import SlicerConfig


def stamp_ns(stamp) -> int:
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


def yaw_from_quaternion(q) -> float:
    """Extract yaw from a geometry_msgs Quaternion."""
    siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny_cosp, cosy_cosp)


def landmarks_to_dict(msg: LandmarkArray, min_probability: float = 0.0) -> Dict[str, np.ndarray]:
    """
    Convert an asurt_msgs/LandmarkArray into the dict expected by SkidpadPipeline:
        {"all": (N, 2)}
    Filters out non-finite coordinates and landmarks below min_probability.
    """
    pts = []
    for lm in msg.landmarks:
        x = float(lm.position.x)
        y = float(lm.position.y)
        if not (math.isfinite(x) and math.isfinite(y)):
            continue
        prob = getattr(lm, "probability", 1.0)
        if not math.isfinite(prob) or prob < min_probability:
            continue
        pts.append((x, y))

    if pts:
        return {"all": np.asarray(pts, dtype=float)}
    return {"all": np.zeros((0, 2), dtype=float)}


def transform_cones_to_map(
    cones_dict: Dict[str, np.ndarray],
    pose_xy_yaw: Tuple[float, float, float],
) -> Dict[str, np.ndarray]:
    """Transform 2D cone coordinates from base_link to map frame."""
    vx, vy, yaw = pose_xy_yaw
    c = math.cos(yaw)
    s = math.sin(yaw)
    R = np.array([[c, -s], [s, c]], dtype=float)
    t = np.array([vx, vy], dtype=float)
    transformed: Dict[str, np.ndarray] = {}
    for key, pts in cones_dict.items():
        if isinstance(pts, np.ndarray) and pts.ndim == 2 and len(pts) > 0:
            transformed[key] = (R @ pts.T).T + t
        else:
            transformed[key] = pts
    return transformed


class SkidpadNode(Node):
    """ROS 2 wrapper around SkidpadPipeline using the ASURT topic contract."""

    def __init__(self):
        super().__init__("asurt_skidpad_planner")

        # ---- Declare parameters ----
        self.declare_parameter("input_source", "auto")  # auto | map | perception
        self.declare_parameter("global_cones_topic", "/map/global_cones")
        self.declare_parameter("perception_topic", "/perception_landmarks")
        self.declare_parameter("odometry_topic", "/odom")
        self.declare_parameter("path_topic", "/planning/skidpad/path")
        self.declare_parameter("markers_topic", "/planning/skidpad/markers")
        self.declare_parameter("status_topic", "/planning/skidpad/status")
        self.declare_parameter("min_probability", 0.0)
        self.declare_parameter("max_age_s", 1.5)
        self.declare_parameter("teleport_distance_m", 8.0)
        self.declare_parameter("min_cones", 14)
        self.declare_parameter("validation_count", 3)
        self.declare_parameter("lookahead_distance", 25.0)
        self.declare_parameter("publish_rate", 20.0)
        self.declare_parameter("frame_id", "map")

        self.source = str(self.get_parameter("input_source").value)
        if self.source not in ("auto", "map", "perception"):
            raise ValueError("input_source must be auto, map or perception")

        global_cones_topic = str(self.get_parameter("global_cones_topic").value)
        perception_topic = str(self.get_parameter("perception_topic").value)
        odom_topic = str(self.get_parameter("odometry_topic").value)
        path_topic = str(self.get_parameter("path_topic").value)
        markers_topic = str(self.get_parameter("markers_topic").value)
        status_topic = str(self.get_parameter("status_topic").value)

        self.min_probability = float(self.get_parameter("min_probability").value)
        self.max_age_ns = int(max(0.1, float(self.get_parameter("max_age_s").value)) * 1e9)
        self.teleport_distance = max(1.0, float(self.get_parameter("teleport_distance_m").value))
        min_cones = int(self.get_parameter("min_cones").value)
        val_count = int(self.get_parameter("validation_count").value)
        lookahead = float(self.get_parameter("lookahead_distance").value)
        rate_hz = float(self.get_parameter("publish_rate").value)
        self.frame_id = str(self.get_parameter("frame_id").value)

        # ---- Build pipeline ----
        self.pipeline_cfg = PipelineConfig(
            skidpad=SkidpadConfig(),
            icp=ICPConfig(),
            slicer=SlicerConfig(lookahead_distance=lookahead),
            min_cones_for_registration=min_cones,
            validation_count=val_count,
        )
        self.pipeline = SkidpadPipeline(self.pipeline_cfg)
        self.get_logger().info(
            f"Pipeline created: {len(self.pipeline.cone_map['all'])} template cones, "
            f"{self.pipeline.template_path.shape[0]} path waypoints"
        )

        # ---- State ----
        self.pose: Optional[Tuple[float, float, float]] = None
        self.odom_stamp: int = 0
        self.odom_recv_ns: int = 0
        self.odom_history: Deque[Tuple[int, Tuple[float, float, float]]] = deque(maxlen=96)
        self.cones: Dict[str, Tuple[int, int, Dict[str, np.ndarray]]] = {}
        self.last_clock: int = 0
        self.had_path: bool = False
        self._initialised: bool = False
        self._last_logged_pct: int = -1
        self._logged_complete: bool = False
        self._warned_clock_mismatch: bool = False

        # ---- Subscribers ----
        self.odom_sub = self.create_subscription(
            Odometry, odom_topic, self._on_odom, qos_profile_sensor_data
        )
        self.get_logger().info(f"Subscribed to {odom_topic} (Odometry)")

        if self.source in ("auto", "map"):
            self.map_sub = self.create_subscription(
                LandmarkArray,
                global_cones_topic,
                lambda msg: self._on_cones(msg, "map"),
                10,
            )
            self.get_logger().info(f"Subscribed to {global_cones_topic} (LandmarkArray)")

        if self.source in ("auto", "perception"):
            self.perception_sub = self.create_subscription(
                LandmarkArray,
                perception_topic,
                lambda msg: self._on_cones(msg, "perception"),
                10,
            )
            self.get_logger().info(f"Subscribed to {perception_topic} (LandmarkArray)")

        # ---- Publishers ----
        self.path_pub = self.create_publisher(Path, path_topic, 10)
        self.marker_pub = self.create_publisher(MarkerArray, markers_topic, 10)
        self.status_pub = self.create_publisher(String, status_topic, 10)
        self.progress_pub = self.create_publisher(Float64, "/skidpad/progress", 10)
        self.finished_pub = self.create_publisher(Bool, "/skidpad/finished", 10)

        # ---- Timer loop ----
        self.timer = self.create_timer(1.0 / rate_hz, self._tick)
        self.get_logger().info(
            f"Skidpad ICP node running at {rate_hz} Hz -> publishing {path_topic}"
        )

    # ------------------------------------------------------------------
    # Callbacks
    # ------------------------------------------------------------------

    def _on_odom(self, msg: Odometry):
        if msg.header.frame_id and msg.header.frame_id != self.frame_id:
            self.pose = None
            return
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        norm = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w
        if not (0.5 <= norm <= 1.5):
            self.pose = None
            return
        yaw = yaw_from_quaternion(q)
        pose = (float(p.x), float(p.y), yaw)
        if not all(math.isfinite(v) for v in pose):
            self.pose = None
            return

        timestamp = stamp_ns(msg.header.stamp)
        if self.odom_stamp and timestamp and timestamp < self.odom_stamp - 100_000_000:
            self._reset()
        if self.pose and math.hypot(pose[0] - self.pose[0], pose[1] - self.pose[1]) > self.teleport_distance:
            self._reset()

        self.pose = pose
        self.odom_stamp = timestamp or self.get_clock().now().nanoseconds
        self.odom_recv_ns = time.monotonic_ns()
        self.odom_history.append((self.odom_stamp, pose))

    def _on_cones(self, msg: LandmarkArray, source: str):
        expected_frame = self.frame_id if source == "map" else "base_link"
        if msg.header.frame_id and msg.header.frame_id != expected_frame:
            self.cones.pop(source, None)
            return
        cones_dict = landmarks_to_dict(msg, min_probability=self.min_probability)
        t = stamp_ns(msg.header.stamp) or self.get_clock().now().nanoseconds
        self.cones[source] = (t, time.monotonic_ns(), cones_dict)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _reset(self):
        self.pose = None
        self.odom_stamp = 0
        self.odom_recv_ns = 0
        self.odom_history.clear()
        self.cones.clear()
        self.pipeline = SkidpadPipeline(self.pipeline_cfg)
        self._initialised = False
        self._last_logged_pct = -1
        self._logged_complete = False
        self._clear_path()

    def _recent(self, now: int, timestamp: int, recv_ns: int = 0) -> bool:
        if timestamp <= 0:
            return recv_ns > 0 and (time.monotonic_ns() - recv_ns) <= self.max_age_ns
        # If node clock (e.g. wall time) and message header.stamp (e.g. /clock sim time)
        # are in completely different epochs (>60 s apart), check arrival freshness instead.
        if now > 0 and abs(now - timestamp) > 60_000_000_000:
            if not self._warned_clock_mismatch:
                self._warned_clock_mismatch = True
                self.get_logger().warn(
                    "Clock epoch mismatch between node clock and message stamp "
                    "(check use_sim_time). Falling back to arrival-time freshness."
                )
            return recv_ns > 0 and (time.monotonic_ns() - recv_ns) <= self.max_age_ns
        return -200_000_000 <= (now - timestamp) <= self.max_age_ns

    def _clear_path(self):
        if not self.had_path:
            return
        now = self.get_clock().now().to_msg()
        msg = Path()
        msg.header.frame_id = self.frame_id
        msg.header.stamp = now
        self.path_pub.publish(msg)

        marker = Marker()
        marker.header.frame_id = self.frame_id
        marker.header.stamp = now
        marker.ns = "asurt_skidpad_planner"
        marker.id = 0
        marker.action = Marker.DELETE
        self.marker_pub.publish(MarkerArray(markers=[marker]))
        self.had_path = False

    def _get_fresh_cones(self, now: int) -> Tuple[Optional[str], Optional[Dict[str, np.ndarray]]]:
        sources = ["map", "perception"] if self.source == "auto" else [self.source]
        for name in sources:
            snapshot = self.cones.get(name)
            if snapshot is None or not self._recent(now, snapshot[0], snapshot[1]):
                continue
            cones_dict = snapshot[2]
            if name == "perception":
                nearest = min(
                    self.odom_history,
                    key=lambda sample: abs(sample[0] - snapshot[0]),
                    default=None,
                )
                if nearest is None or abs(nearest[0] - snapshot[0]) > 180_000_000:
                    continue
                cones_dict = transform_cones_to_map(cones_dict, nearest[1])
            return name, cones_dict
        return None, None

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    def _tick(self):
        now = self.get_clock().now().nanoseconds
        if self.last_clock and now < self.last_clock - 100_000_000:
            self._reset()
        self.last_clock = now

        if self.pose is None or not self._recent(now, self.odom_stamp, self.odom_recv_ns):
            self.status_pub.publish(String(data=json.dumps({
                "mode": "skidpad",
                "phase": self.pipeline.phase.value,
                "source": None,
                "progress": 0.0,
                "finished": False,
                "points": 0,
                "message": "waiting_for_fresh_map_odometry",
            }, sort_keys=True)))
            return

        vehicle_xy = np.array([self.pose[0], self.pose[1]], dtype=float)
        vehicle_heading = self.pose[2]

        # Phase 1: initialise coarse seed T0 on first valid odom
        if not self._initialised:
            self.pipeline.initialise(vehicle_xy, vehicle_heading)
            self._initialised = True
            self.get_logger().info(
                f"Pipeline initialised at ({vehicle_xy[0]:.1f}, {vehicle_xy[1]:.1f}), "
                f"heading {math.degrees(vehicle_heading):.1f}°"
            )

        chosen_source, cones = self._get_fresh_cones(now)
        if cones is None and self.pipeline.phase not in (
            PipelinePhase.TRACKING,
            PipelinePhase.COMPLETE,
        ):
            self.status_pub.publish(String(data=json.dumps({
                "mode": "skidpad",
                "phase": self.pipeline.phase.value,
                "source": None,
                "progress": 0.0,
                "finished": False,
                "points": 0,
                "message": "waiting_for_fresh_cones",
            }, sort_keys=True)))
            return

        if cones is None:
            cones = {"all": np.zeros((0, 2), dtype=float)}

        output = self.pipeline.update(
            slam_cones=cones,
            vehicle_xy=vehicle_xy,
            vehicle_heading=vehicle_heading,
        )

        # ---- Publish status & completion topics ----
        finished = output.phase == PipelinePhase.COMPLETE
        self.progress_pub.publish(Float64(data=float(output.progress)))
        self.finished_pub.publish(Bool(data=finished))

        status_payload = {
            "mode": "skidpad",
            "phase": output.phase.value,
            "source": chosen_source,
            "progress": round(float(output.progress), 4),
            "finished": finished,
            "points": int(len(output.segment)) if output.segment is not None else 0,
            "message": output.message,
        }
        self.status_pub.publish(String(data=json.dumps(status_payload, sort_keys=True)))

        # ---- Publish Path + RViz MarkerArray ----
        if finished:
            self._clear_path()
            if not self._logged_complete:
                self._logged_complete = True
                self.get_logger().info("✓ FIGURE-8 COMPLETE — skidpad finished! Stopping.")
            return

        if output.segment is not None and len(output.segment) > 0:
            path_msg = self._segment_to_path_msg(output.segment)
            self.path_pub.publish(path_msg)
            self._publish_marker(path_msg)
            self.had_path = True

        # ---- Log milestones ----
        if output.phase == PipelinePhase.VALIDATED:
            self.get_logger().info(f"✓ ICP VALIDATED — {output.message}")
        elif output.phase == PipelinePhase.TRACKING and output.segment is not None:
            pct = int(output.progress * 100)
            if pct % 5 == 0 and pct != self._last_logged_pct:
                self._last_logged_pct = pct
                self.get_logger().info(
                    f"Tracking: {output.progress:.1%} | segment: {len(output.segment)} pts"
                )

    def _segment_to_path_msg(self, segment: np.ndarray) -> Path:
        """
        Convert an (L, 4) [x, y, psi, kappa] segment to nav_msgs/Path.
        Heading psi is encoded in pose.orientation; curvature kappa is in pose.position.z.
        """
        path_msg = Path()
        path_msg.header.stamp = self.get_clock().now().to_msg()
        path_msg.header.frame_id = self.frame_id

        for wp in segment:
            ps = PoseStamped()
            ps.header = path_msg.header
            ps.pose.position.x = float(wp[0])
            ps.pose.position.y = float(wp[1])
            ps.pose.position.z = float(wp[3])  # curvature kappa in z

            half_yaw = float(wp[2]) / 2.0
            ps.pose.orientation.z = math.sin(half_yaw)
            ps.pose.orientation.w = math.cos(half_yaw)
            path_msg.poses.append(ps)

        return path_msg

    def _publish_marker(self, path_msg: Path):
        marker = Marker()
        marker.header = path_msg.header
        marker.ns = "asurt_skidpad_planner"
        marker.id = 0
        marker.type = Marker.LINE_STRIP
        marker.action = Marker.ADD
        marker.pose.orientation.w = 1.0
        marker.scale.x = 0.16
        marker.color.r = 0.2
        marker.color.g = 0.9
        marker.color.b = 0.95
        marker.color.a = 0.95
        marker.points = [pose.pose.position for pose in path_msg.poses]
        marker.lifetime.sec = 1
        self.marker_pub.publish(MarkerArray(markers=[marker]))


def main(args=None):
    rclpy.init(args=args)
    node = SkidpadNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
