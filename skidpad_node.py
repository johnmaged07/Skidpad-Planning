#!/usr/bin/env python3
"""
skidpad_node.py — ROS 2 Node Wrapper for the Skidpad ICP Pipeline
==================================================================

Matches the ASURT CARLA v0.1.69-flat topic contract:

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
  <shared_path_topic>        nav_msgs/Path               — Optional shared topic (e.g. /planning/path)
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
from skidpad_icp import ICPConfig, apply_transform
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
    """ROS 2 wrapper around SkidpadPipeline using the ASURT CARLA topic contract."""

    def __init__(self):
        super().__init__("asurt_skidpad_planner")

        # ---- Declare parameters ----
        self.declare_parameter("input_source", "auto")  # auto | map | perception
        self.declare_parameter("global_cones_topic", "/map/global_cones")
        self.declare_parameter("perception_topic", "/perception_landmarks")
        self.declare_parameter("odometry_topic", "/odom")
        self.declare_parameter("path_topic", "/planning/skidpad/path")
        self.declare_parameter("shared_path_topic", "")
        self.declare_parameter("markers_topic", "/planning/skidpad/markers")
        self.declare_parameter("status_topic", "/planning/skidpad/status")
        self.declare_parameter("min_probability", 0.0)
        self.declare_parameter("max_age_s", 1.5)
        self.declare_parameter("teleport_distance_m", 10.0)
        self.declare_parameter("min_cones", 14)
        self.declare_parameter("validation_count", 3)
        self.declare_parameter("lookahead_distance", 25.0)
        self.declare_parameter("publish_rate", 40.0)
        self.declare_parameter("publish_stride", 5)
        self.declare_parameter("marker_rate_hz", 10.0)
        self.declare_parameter("publish_on_odom", True)
        self.declare_parameter("publish_without_cones", True)
        self.declare_parameter("encode_curvature_in_z", False)
        self.declare_parameter("layout", "fs27")
        self.declare_parameter("frame_id", "map")
        self.declare_parameter("base_frame", "base_link")

        self.source = str(self.get_parameter("input_source").value)
        if self.source not in ("auto", "map", "perception"):
            raise ValueError("input_source must be auto, map or perception")

        global_cones_topic = str(self.get_parameter("global_cones_topic").value)
        perception_topic = str(self.get_parameter("perception_topic").value)
        odom_topic = str(self.get_parameter("odometry_topic").value)
        path_topic = str(self.get_parameter("path_topic").value)
        shared_path_topic = str(self.get_parameter("shared_path_topic").value)
        markers_topic = str(self.get_parameter("markers_topic").value)
        status_topic = str(self.get_parameter("status_topic").value)

        self.min_probability = float(self.get_parameter("min_probability").value)
        self.max_age_ns = int(max(0.1, float(self.get_parameter("max_age_s").value)) * 1e9)
        self.teleport_distance = max(1.0, float(self.get_parameter("teleport_distance_m").value))
        min_cones = int(self.get_parameter("min_cones").value)
        val_count = int(self.get_parameter("validation_count").value)
        lookahead = float(self.get_parameter("lookahead_distance").value)
        rate_hz = float(self.get_parameter("publish_rate").value)
        self.publish_stride = max(1, int(self.get_parameter("publish_stride").value))
        marker_rate = max(1.0, float(self.get_parameter("marker_rate_hz").value))
        self.marker_period_ns = int(1e9 / marker_rate)
        self.publish_on_odom = bool(self.get_parameter("publish_on_odom").value)
        self.min_publish_period_ns = int(1e9 / max(rate_hz, 1.0))
        self.publish_without_cones = bool(self.get_parameter("publish_without_cones").value)
        self.encode_curvature_in_z = bool(self.get_parameter("encode_curvature_in_z").value)
        layout = str(self.get_parameter("layout").value).lower()
        self.frame_id = str(self.get_parameter("frame_id").value).lstrip("/")
        self.base_frame = str(self.get_parameter("base_frame").value).lstrip("/")

        if layout not in ("fs27", "eufs"):
            raise ValueError(f"layout must be 'fs27' or 'eufs', got {layout!r}")
        skid_cfg = SkidpadConfig.eufs() if layout == "eufs" else SkidpadConfig()

        # ---- Build skidpad pipeline ----
        self.pipeline_cfg = PipelineConfig(
            skidpad=skid_cfg,
            icp=ICPConfig(entry_length=skid_cfg.entry_length),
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
        self.odom_msg: Optional[Odometry] = None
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
        self._last_reg_log_ns: int = 0
        self._last_path_pub_ns: int = 0
        self._last_marker_pub_ns: int = 0
        self._last_reg_cone_token: Tuple[Optional[str], int, int] = (None, -1, -1)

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
        self.shared_path_pub = (
            self.create_publisher(Path, shared_path_topic, 10) if shared_path_topic else None
        )
        self.marker_pub = self.create_publisher(MarkerArray, markers_topic, 10)
        self.status_pub = self.create_publisher(String, status_topic, 10)
        self.progress_pub = self.create_publisher(Float64, "/skidpad/progress", 10)
        self.finished_pub = self.create_publisher(Bool, "/skidpad/finished", 10)

        # ---- Timer loop ----
        self.timer = self.create_timer(
            1.0 / max(rate_hz, 1.0), lambda: self._tick(from_timer=True)
        )
        self.get_logger().info(
            f"Skidpad ICP node running at {rate_hz} Hz -> publishing {path_topic}"
        )

    # ------------------------------------------------------------------
    # Callbacks
    # ------------------------------------------------------------------

    def _on_odom(self, msg: Odometry):
        clean_frame = msg.header.frame_id.lstrip("/")
        if clean_frame and clean_frame != self.frame_id:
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
        elif (
            self.pose
            and math.hypot(pose[0] - self.pose[0], pose[1] - self.pose[1]) > self.teleport_distance
        ):
            self._reset()

        self.odom_msg = msg
        self.pose = pose
        self.odom_stamp = timestamp or self.get_clock().now().nanoseconds
        self.odom_recv_ns = time.monotonic_ns()
        self.odom_history.append((self.odom_stamp, pose))

        # Trigger immediate path slicing on new /odom during TRACKING to eliminate timer lag
        if self.publish_on_odom and self.pipeline.phase == PipelinePhase.TRACKING:
            if (self.odom_recv_ns - self._last_path_pub_ns) >= self.min_publish_period_ns:
                self._tick(from_timer=False)

    def _on_cones(self, msg: LandmarkArray, source: str):
        clean_frame = msg.header.frame_id.lstrip("/")
        child_frame = self.odom_msg.child_frame_id.lstrip("/") if self.odom_msg is not None else ""
        if clean_frame in ("", self.frame_id):
            target_source = "map"
        elif clean_frame in (self.base_frame, child_frame):
            target_source = "perception"
        else:
            self.cones.pop(source, None)
            return

        cones_dict = landmarks_to_dict(msg, min_probability=self.min_probability)
        t = stamp_ns(msg.header.stamp) or self.get_clock().now().nanoseconds
        self.cones[target_source] = (t, time.monotonic_ns(), cones_dict)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _current_stamp(self):
        """Return a sim-time-compatible stamp matching CARLA /clock and /odom."""
        if self.has_parameter("use_sim_time") and bool(self.get_parameter("use_sim_time").value):
            now = self.get_clock().now()
            if now.nanoseconds > 0:
                return now.to_msg()
        if self.odom_msg is not None:
            st = self.odom_msg.header.stamp
            if st.sec != 0 or st.nanosec != 0:
                return st
        return self.get_clock().now().to_msg()

    def _reset(self):
        self.odom_msg = None
        self.pose = None
        self.odom_stamp = 0
        self.odom_recv_ns = 0
        self.odom_history.clear()
        self.cones.clear()
        self.pipeline = SkidpadPipeline(self.pipeline_cfg)
        self._initialised = False
        self._last_logged_pct = -1
        self._logged_complete = False
        self._last_reg_log_ns = 0
        self._last_path_pub_ns = 0
        self._last_marker_pub_ns = 0
        self._last_reg_cone_token = (None, -1, -1)
        self._clear_path()

    def _recent(self, now: int, timestamp: int, recv_ns: int = 0) -> bool:
        if timestamp <= 0:
            return recv_ns > 0 and (time.monotonic_ns() - recv_ns) <= self.max_age_ns
        # Cross-clock guard: if node clock (wall time) and message stamp (/clock sim time)
        # are >60 s apart, fall back to arrival-time freshness instead of dropping data.
        if now > 0 and abs(now - timestamp) > 60_000_000_000:
            if not self._warned_clock_mismatch:
                self._warned_clock_mismatch = True
                self.get_logger().warn(
                    "Clock epoch mismatch between node clock and message stamp "
                    "(check use_sim_time). Falling back to arrival-time freshness."
                )
            return recv_ns > 0 and (time.monotonic_ns() - recv_ns) <= self.max_age_ns
        return -200_000_000 <= (now - timestamp) <= self.max_age_ns

    def _publish_path_msg(self, path_msg: Path) -> None:
        self.path_pub.publish(path_msg)
        if self.shared_path_pub is not None:
            self.shared_path_pub.publish(path_msg)

    def _clear_path(self):
        if not self.had_path:
            return
        stamp = self._current_stamp()
        msg = Path()
        msg.header.frame_id = self.frame_id
        msg.header.stamp = stamp
        self._publish_path_msg(msg)

        marker = Marker()
        marker.header.frame_id = self.frame_id
        marker.header.stamp = stamp
        marker.ns = "asurt_skidpad_planner"
        marker.id = 0
        marker.action = Marker.DELETE
        self.marker_pub.publish(MarkerArray(markers=[marker]))
        self.had_path = False

    def _get_fresh_cones(
        self, now: int
    ) -> Tuple[Optional[str], Optional[Dict[str, np.ndarray]], Tuple[Optional[str], int, int]]:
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
            return name, cones_dict, (name, snapshot[0], snapshot[1])
        return None, None, (None, -1, -1)

    def _initial_seed_segment(self) -> Optional[np.ndarray]:
        """Return entry straight waypoints from coarse seed T0 before ICP locks."""
        if self.pipeline.R is None or self.pipeline.t is None:
            return None
        n_entry = max(int(round(self.pipeline_cfg.skidpad.entry_length / self.pipeline_cfg.skidpad.path_step)), 2)
        entry_tpl = self.pipeline.template_path[:n_entry]
        xy = apply_transform(entry_tpl[:, :2], self.pipeline.R, self.pipeline.t)
        theta = float(np.arctan2(self.pipeline.R[1, 0], self.pipeline.R[0, 0]))
        psi = entry_tpl[:, 2] + theta
        kappa = entry_tpl[:, 3]
        return np.column_stack([xy, psi, kappa])

    def _publish_status(self, phase: str, source: Optional[str], progress: float,
                        finished: bool, points: int, message: str) -> None:
        payload = {
            "mode": "skidpad",
            "phase": phase,
            "source": source,
            "progress": round(float(progress), 4),
            "finished": finished,
            "points": points,
            "message": message,
        }
        self.status_pub.publish(String(data=json.dumps(payload, sort_keys=True)))

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    def _tick(self, from_timer: bool = False):
        if (
            from_timer
            and self.publish_on_odom
            and self.pipeline.phase == PipelinePhase.TRACKING
            and (time.monotonic_ns() - self._last_path_pub_ns) < self.min_publish_period_ns
        ):
            return

        now = self.get_clock().now().nanoseconds
        if self.last_clock and now < self.last_clock - 100_000_000:
            self._reset()
        self.last_clock = now

        if self.pose is None or not self._recent(now, self.odom_stamp, self.odom_recv_ns):
            self._publish_status(
                self.pipeline.phase.value, None, 0.0, False, 0,
                "waiting_for_fresh_map_odometry",
            )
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

        chosen_source, cones, cone_token = self._get_fresh_cones(now)
        if cones is None and self.pipeline.phase not in (
            PipelinePhase.TRACKING,
            PipelinePhase.COMPLETE,
        ):
            if self.publish_without_cones:
                seed_seg = self._initial_seed_segment()
                if seed_seg is not None and len(seed_seg) > 0:
                    path_msg = self._segment_to_path_msg(seed_seg)
                    self._publish_path_msg(path_msg)
                    self._last_path_pub_ns = time.monotonic_ns()
                    self._publish_marker(path_msg)
                    self.had_path = True
                    self._publish_status(
                        self.pipeline.phase.value, None, 0.0, False, len(seed_seg),
                        "waiting_for_fresh_cones (publishing initial entry path)",
                    )
                    return
            self._publish_status(
                self.pipeline.phase.value, None, 0.0, False, 0,
                "waiting_for_fresh_cones",
            )
            return

        # Skip redundant ICP runs when cone snapshot hasn't changed during registration,
        # while still refreshing the initial seed path, markers, and status.
        if (
            self.pipeline.phase in (PipelinePhase.INITIALISED, PipelinePhase.REGISTERING)
            and cone_token == self._last_reg_cone_token
        ):
            if self.publish_without_cones:
                seed_seg = self._initial_seed_segment()
                if seed_seg is not None and len(seed_seg) > 0:
                    path_msg = self._segment_to_path_msg(seed_seg)
                    self._publish_path_msg(path_msg)
                    self._last_path_pub_ns = time.monotonic_ns()
                    if (self._last_path_pub_ns - self._last_marker_pub_ns) >= self.marker_period_ns:
                        self._publish_marker(path_msg)
                        self._last_marker_pub_ns = self._last_path_pub_ns
                    self.had_path = True
                    self._publish_status(
                        PipelinePhase.REGISTERING.value, chosen_source, 0.0, False,
                        len(path_msg.poses),
                        f"Waiting for cones ({len(cones['all'])}/{self.pipeline_cfg.min_cones_for_registration})",
                    )
            return

        if self.pipeline.phase in (PipelinePhase.INITIALISED, PipelinePhase.REGISTERING):
            self._last_reg_cone_token = cone_token

        if cones is None:
            cones = {"all": np.zeros((0, 2), dtype=float)}

        output = self.pipeline.update(
            slam_cones=cones,
            vehicle_xy=vehicle_xy,
            vehicle_heading=vehicle_heading,
        )

        # Immediately slice the first TRACKING segment on the VALIDATED tick (zero gap)
        if output.phase == PipelinePhase.VALIDATED:
            self.get_logger().info(f"✓ ICP VALIDATED — {output.message}")
            output = self.pipeline.update(
                slam_cones=cones,
                vehicle_xy=vehicle_xy,
                vehicle_heading=vehicle_heading,
            )

        # ---- Publish progress & completion ----
        finished = output.phase == PipelinePhase.COMPLETE
        self.progress_pub.publish(Float64(data=float(output.progress)))
        self.finished_pub.publish(Bool(data=finished))

        if finished:
            self._clear_path()
            self._publish_status(output.phase.value, chosen_source, 1.0, True, 0, output.message)
            if not self._logged_complete:
                self._logged_complete = True
                self.get_logger().info("✓ FIGURE-8 COMPLETE — skidpad finished! Stopping.")
            return

        # During REGISTERING / INITIALISED before TRACKING, publish seed entry path if enabled
        segment_to_publish = output.segment
        if (
            (segment_to_publish is None or len(segment_to_publish) == 0)
            and self.publish_without_cones
            and output.phase in (PipelinePhase.INITIALISED, PipelinePhase.REGISTERING)
        ):
            segment_to_publish = self._initial_seed_segment()

        n_pts = int(len(segment_to_publish)) if segment_to_publish is not None else 0
        self._publish_status(
            output.phase.value, chosen_source, output.progress, False, n_pts, output.message
        )

        if segment_to_publish is not None and len(segment_to_publish) > 0:
            path_msg = self._segment_to_path_msg(segment_to_publish)
            self._publish_path_msg(path_msg)
            self._last_path_pub_ns = time.monotonic_ns()
            if (self._last_path_pub_ns - self._last_marker_pub_ns) >= self.marker_period_ns:
                self._publish_marker(path_msg)
                self._last_marker_pub_ns = self._last_path_pub_ns
            self.had_path = True

        # ---- Log milestones ----
        if output.phase == PipelinePhase.REGISTERING:
            mono_now = time.monotonic_ns()
            if mono_now - self._last_reg_log_ns > 2_000_000_000:
                self._last_reg_log_ns = mono_now
                self.get_logger().info(f"[{output.phase.value}] {output.message}")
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
        Downsamples by publish_stride (keeping the final endpoint) to match
        ASURT ~0.5 m spacing and minimize PoseStamped serialization latency.
        """
        if self.publish_stride > 1 and len(segment) > self.publish_stride:
            sampled = segment[::self.publish_stride]
            if not np.array_equal(sampled[-1], segment[-1]):
                sampled = np.vstack([sampled, segment[-1:]])
        else:
            sampled = segment

        path_msg = Path()
        path_msg.header.stamp = self._current_stamp()
        path_msg.header.frame_id = self.frame_id
        header = path_msg.header
        z_in_pose = self.encode_curvature_in_z

        poses = []
        for wp in sampled:
            ps = PoseStamped()
            ps.header = header
            ps.pose.position.x = float(wp[0])
            ps.pose.position.y = float(wp[1])
            ps.pose.position.z = float(wp[3]) if z_in_pose else 0.0

            half_yaw = float(wp[2]) / 2.0
            ps.pose.orientation.z = math.sin(half_yaw)
            ps.pose.orientation.w = math.cos(half_yaw)
            poses.append(ps)
        path_msg.poses = poses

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
