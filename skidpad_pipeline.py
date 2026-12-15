#!/usr/bin/env python3
"""
skidpad_pipeline.py — Full Dual-Thread Skidpad Pipeline
=======================================================
Implements the complete 4-phase pipeline:

  Phase 1: Pre-Run Initialisation (offline template + coarse seed T₀)
  Phase 2: Live Registration — Circle-centre + ICP refinement
  Phase 3: Validation Gate — accept or reject
  Phase 4: Freeze & Track via Monotonic Slicer

Standalone Python module — integrate into ROS 2 by calling:
    pipeline = SkidpadPipeline(config)
    pipeline.initialise(vehicle_pose)
    output = pipeline.update(slam_cones, vehicle_xy, vehicle_heading)
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np

from skidpad_template import (
    SkidpadConfig,
    build_skidpad_template,
    generate_cone_map,
)
from skidpad_icp import (
    ICPConfig,
    ICPResult,
    apply_transform,
    compute_coarse_seed,
    filter_slam_cones,
    refine_with_icp,
    run_registration,
    validate_icp_result,
)
from skidpad_slicer import (
    MonotonicSlicer,
    SlicerConfig,
    transform_and_slice,
    transform_path,
)


class PipelinePhase(enum.Enum):
    UNINITIALISED = "uninitialised"
    INITIALISED = "initialised"
    REGISTERING = "registering"
    VALIDATED = "validated"
    TRACKING = "tracking"
    COMPLETE = "complete"


@dataclass
class PipelineConfig:
    skidpad: SkidpadConfig = field(default_factory=SkidpadConfig)
    icp: ICPConfig = field(default_factory=ICPConfig)
    slicer: SlicerConfig = field(default_factory=SlicerConfig)
    min_cones_for_registration: int = 14
    validation_count: int = 3
    progressive_refine: bool = True
    refine_min_new_cones: int = 5
    refine_max_progress: float = 0.35
    refine_freeze_cones: int = 60
    refine_max_shift_m: float = 1.5
    refine_max_angle_deg: float = 10.0


def _extract_all_cones(slam_cones: Dict[str, np.ndarray]) -> np.ndarray:
    all_cones = slam_cones.get("all", np.zeros((0, 2)))
    if all_cones.ndim == 2 and len(all_cones) > 0:
        return all_cones
    parts = [v for v in slam_cones.values()
             if isinstance(v, np.ndarray) and v.ndim == 2 and v.shape[1] == 2]
    return np.vstack(parts) if parts else np.zeros((0, 2))


@dataclass
class PipelineOutput:
    segment: Optional[np.ndarray]
    phase: PipelinePhase
    icp_result: Optional[ICPResult]
    progress: float
    message: str


class SkidpadPipeline:
    def __init__(self, cfg: PipelineConfig | None = None):
        if cfg is None:
            cfg = PipelineConfig()
        self.cfg = cfg

        # Phase 1: build offline template
        self.cone_map, self.template_path = build_skidpad_template(cfg.skidpad)
        self.reference_centres = np.array([
            cfg.skidpad.right_center,
            cfg.skidpad.left_center,
        ])

        self.phase = PipelinePhase.UNINITIALISED
        self.R: Optional[np.ndarray] = None
        self.t: Optional[np.ndarray] = None
        self.slicer: Optional[MonotonicSlicer] = None
        self.validation_hits: int = 0
        self.last_icp: Optional[ICPResult] = None
        self._last_refine_cone_count: int = 0
        self._last_refine_attempt_count: int = 0

    def initialise(self, vehicle_xy: np.ndarray, vehicle_heading: float) -> None:
        self.initial_position = vehicle_xy.copy()
        self.initial_heading = vehicle_heading
        self.cfg.icp.entry_length = self.cfg.skidpad.entry_length
        self.R, self.t = compute_coarse_seed(
            vehicle_xy, vehicle_heading, entry_length=self.cfg.skidpad.entry_length
        )
        self.phase = PipelinePhase.INITIALISED
        self.validation_hits = 0
        self.slicer = None
        self._last_refine_cone_count = 0
        self._last_refine_attempt_count = 0

    def update(
        self,
        slam_cones: Dict[str, np.ndarray],
        vehicle_xy: np.ndarray,
        vehicle_heading: float,
    ) -> PipelineOutput:
        if self.phase == PipelinePhase.UNINITIALISED:
            return PipelineOutput(None, self.phase, None, 0.0,
                                  "Not initialised. Call initialise() first.")

        # Terminal state: stay stopped forever once the figure-8 finishes
        if self.phase == PipelinePhase.COMPLETE:
            return PipelineOutput(
                np.zeros((0, 4)),
                PipelinePhase.COMPLETE,
                self.last_icp,
                1.0,
                "PATH COMPLETE — figure-8 finished. Stop.",
            )

        # Phase 4: tracking (with bounded Lap-1 progressive refinement as SLAM discovers cones)
        if self.phase == PipelinePhase.TRACKING:
            all_cones = _extract_all_cones(slam_cones)
            self._maybe_refine_tracking(all_cones)
            return self._do_tracking(vehicle_xy)

        # Count available cones
        all_cones = _extract_all_cones(slam_cones)

        if len(all_cones) < self.cfg.min_cones_for_registration:
            return PipelineOutput(
                None, PipelinePhase.REGISTERING, None, 0.0,
                f"Waiting for cones ({len(all_cones)}/{self.cfg.min_cones_for_registration})",
            )

        # Phase 2: Run pure ICP registration anchored at coarse seed T0 (or last valid pose)
        result = run_registration(
            template_cones=self.cone_map["all"],
            slam_cones=all_cones,
            reference_centres=self.reference_centres,
            vehicle_position=self.initial_position,
            vehicle_heading=self.initial_heading,
            cfg=self.cfg.icp,
            initial_R=self.R,
            initial_t=self.t,
        )
        self.last_icp = result

        # Phase 3: Validation gate
        is_valid = validate_icp_result(result, self.cfg.icp)

        if is_valid:
            self.validation_hits += 1
            self.R = result.R
            self.t = result.t

            if self.validation_hits >= self.cfg.validation_count:
                self.phase = PipelinePhase.TRACKING
                self.slicer = None
                self._last_refine_cone_count = len(all_cones)
                self._last_refine_attempt_count = len(all_cones)
                return PipelineOutput(
                    None, PipelinePhase.VALIDATED, result, 0.0,
                    f"ICP VALIDATED ({self.validation_hits} passes). "
                    f"Residual: {result.mean_residual:.3f} m, "
                    f"Inliers: {result.num_inliers}",
                )
            return PipelineOutput(
                None, PipelinePhase.REGISTERING, result, 0.0,
                f"ICP pass {self.validation_hits}/{self.cfg.validation_count}. "
                f"Residual: {result.mean_residual:.3f} m",
            )
        else:
            self.validation_hits = 0
            return PipelineOutput(
                None, PipelinePhase.REGISTERING, result, 0.0,
                f"ICP FAILED. Converged: {result.converged}, "
                f"Residual: {result.mean_residual:.3f} m, "
                f"Inliers: {result.num_inliers}",
            )

    def _maybe_refine_tracking(self, all_cones: np.ndarray) -> None:
        """Run one fast warm-started ICP polish pass on Lap 1 when SLAM discovers new cones."""
        if (
            not self.cfg.progressive_refine
            or self.slicer is None
            or self.R is None
            or self.t is None
            or self.slicer.progress_fraction >= self.cfg.refine_max_progress
            or self._last_refine_cone_count >= self.cfg.refine_freeze_cones
        ):
            return

        n_cones = len(all_cones)
        if n_cones < self._last_refine_attempt_count + self.cfg.refine_min_new_cones:
            return
        self._last_refine_attempt_count = n_cones

        refined = refine_with_icp(
            self.cone_map["all"], filter_slam_cones(all_cones), self.R, self.t, self.cfg.icp
        )
        if not validate_icp_result(refined, self.cfg.icp):
            return

        prev_inliers = self.last_icp.num_inliers if self.last_icp is not None else 0
        if refined.num_inliers < prev_inliers:
            return

        shift_delta = float(np.linalg.norm(refined.t - self.t))
        cur_angle = float(np.arctan2(self.R[1, 0], self.R[0, 0]))
        new_angle = refined.transform_angle()
        angle_delta = abs(float((new_angle - cur_angle + np.pi) % (2.0 * np.pi) - np.pi))
        if (
            shift_delta > self.cfg.refine_max_shift_m
            or angle_delta > np.deg2rad(self.cfg.refine_max_angle_deg)
        ):
            return

        self.R = refined.R
        self.t = refined.t
        self.last_icp = refined
        self._last_refine_cone_count = n_cones
        self.slicer.update_path(transform_path(self.template_path, refined))

    def _do_tracking(self, vehicle_xy: np.ndarray) -> PipelineOutput:
        icp_result = ICPResult(
            R=self.R, t=self.t,
            converged=True, iterations=0,
            mean_residual=0.0, num_inliers=0,
            inlier_ratio=1.0, residuals=np.array([]),
        )
        segment, self.slicer = transform_and_slice(
            self.template_path, icp_result, vehicle_xy,
            self.slicer, self.cfg.slicer,
        )
        progress = self.slicer.progress_fraction

        if self.slicer.is_complete:
            self.phase = PipelinePhase.COMPLETE
            return PipelineOutput(
                np.zeros((0, 4)),
                self.phase,
                self.last_icp,
                1.0,
                "PATH COMPLETE — figure-8 finished. Stop.",
            )
        return PipelineOutput(segment, self.phase, self.last_icp, progress,
                              f"Tracking: {progress:.1%} | segment: {len(segment)} pts")


# ---------------------------------------------------------------------------
# Demo / self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from skidpad_icp import rotation_matrix_2d

    print("=" * 60)
    print("Skidpad Pipeline — Full Integration Test")
    print("=" * 60)

    # Simulate a transformed track
    true_angle = np.deg2rad(10.0)
    true_shift = np.array([3.0, -2.0])
    R_true = rotation_matrix_2d(true_angle)

    pipeline = SkidpadPipeline()

    # Transform cones as if SLAM saw them in a rotated/shifted frame
    slam_cones_all = apply_transform(pipeline.cone_map["all"], R_true, true_shift)
    rng = np.random.default_rng(123)
    slam_cones_all += rng.normal(0, 0.03, slam_cones_all.shape)

    # Vehicle starts at the transformed entry position
    vehicle_pos = R_true @ np.array([-15.0, 0.0]) + true_shift
    vehicle_heading = true_angle

    pipeline.initialise(vehicle_pos, vehicle_heading)
    print(f"[Phase 1] Initialised at ({vehicle_pos[0]:.1f}, {vehicle_pos[1]:.1f}), "
          f"heading {np.rad2deg(vehicle_heading):.0f}°")

    slam_dict = {"all": slam_cones_all}

    # Phase 2+3
    for i in range(5):
        output = pipeline.update(slam_dict, vehicle_pos, vehicle_heading)
        print(f"[Update {i+1}] {output.phase.value}: {output.message}")

    # Phase 4: tracking
    if pipeline.phase == PipelinePhase.TRACKING:
        # Simulate driving along the transformed path
        _, template_path = build_skidpad_template()
        for i in range(0, min(len(template_path), 2000), 200):
            pos_template = template_path[i, :2]
            pos_slam = R_true @ pos_template + true_shift
            output = pipeline.update(slam_dict, pos_slam, vehicle_heading)
            if output.segment is not None:
                print(f"[Track] progress={output.progress:.1%} | "
                      f"segment={len(output.segment)} pts")

    print(f"\n[Final] Phase: {pipeline.phase.value}")
    print("=" * 60)
