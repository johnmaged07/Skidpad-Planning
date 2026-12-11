#!/usr/bin/env python3
"""
skidpad_slicer.py — Monotonic Forward-Window Path Slicer
========================================================
Once the template path has been transformed into the SLAM frame via ICP,
this module handles the real-time slicing: given the vehicle's current
position, it finds the nearest waypoint in a strictly-forward window
and publishes a lookahead segment.

This solves the Centre Crossover Ambiguity — the slicer never jumps
to the other half of the figure-8 because it only searches forward
from the current progress index.

References
----------
  papalotis/ft-fsd-path-planning — calculate_path/skidpad_calculate_path.py
  Your PDF: "Freeze & Track (Monotonic Slicer)"
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from skidpad_icp import apply_transform, ICPResult


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class SlicerConfig:
    """Tuneable slicer parameters."""
    lookahead_distance: float = 25.0   # metres of path to publish ahead
    max_index_jump: int = 200          # max forward/backward search window (indices)
    min_waypoints: int = 10            # minimum waypoints in published segment


# ---------------------------------------------------------------------------
# Monotonic Forward Slicer
# ---------------------------------------------------------------------------

class MonotonicSlicer:
    """
    Tracks a forward-moving progress index along the transformed path
    and slices a local lookahead window for the controller.

    Usage
    -----
    >>> slicer = MonotonicSlicer(transformed_path_xypk)
    >>> segment = slicer.update(vehicle_xy)
    >>> # segment is an (L, 4) array [x, y, ψ, κ] to publish
    """

    def __init__(
        self,
        path_xypk: np.ndarray,
        cfg: SlicerConfig | None = None,
    ):
        """
        Parameters
        ----------
        path_xypk : (N, 4)
            The figure-8 path [x, y, ψ, κ] already transformed into the
            SLAM frame via the ICP result.
        cfg : SlicerConfig
            Slicer parameters.
        """
        if cfg is None:
            cfg = SlicerConfig()

        self.path = path_xypk
        self.cfg = cfg
        self.progress_index: int = 0
        self._rebuild_arc_length()

    def _rebuild_arc_length(self) -> None:
        diffs = np.diff(self.path[:, :2], axis=0)
        seg_lengths = np.linalg.norm(diffs, axis=1)
        self.cumulative_distance = np.concatenate([[0.0], np.cumsum(seg_lengths)])
        self.mean_spacing = float(np.mean(seg_lengths)) if len(seg_lengths) > 0 else 0.1

    def update_path(self, new_path_xypk: np.ndarray) -> None:
        """Replace path after a progressive ICP refinement while keeping progress monotonic."""
        self.path = new_path_xypk
        self.progress_index = min(self.progress_index, max(len(self.path) - 1, 0))
        self._rebuild_arc_length()

    def update(self, vehicle_xy: np.ndarray) -> np.ndarray:
        """
        Find the closest waypoint in a forward window and return a
        lookahead segment.

        Parameters
        ----------
        vehicle_xy : (2,) current vehicle position in SLAM frame.

        Returns
        -------
        segment : (L, 4) waypoints [x, y, ψ, κ] for the controller.
        """
        n = len(self.path)

        # --- Strictly forward search window ---
        # We allow a small backward margin (for latency) but mainly look forward
        backward_margin = max(int(2.0 / self.mean_spacing), 5)
        min_idx = max(self.progress_index - backward_margin, 0)
        max_idx = min(self.progress_index + self.cfg.max_index_jump, n)

        # Search within window
        window = self.path[min_idx:max_idx, :2]
        if len(window) == 0:
            # Edge case: at the end of the path
            return self.path[-self.cfg.min_waypoints:]

        dists = np.linalg.norm(window - vehicle_xy, axis=1)
        best_in_window = int(np.argmin(dists))
        new_progress = min_idx + best_in_window

        # Enforce monotonicity: only allow forward movement
        # (or small backward steps for noise tolerance)
        if new_progress >= self.progress_index - backward_margin:
            self.progress_index = max(new_progress, self.progress_index)

        # --- Compute lookahead end index via O(log N) binary search ---
        target_dist = self.cumulative_distance[self.progress_index] + self.cfg.lookahead_distance
        lookahead_end = int(np.searchsorted(self.cumulative_distance, target_dist, side="left"))

        # Ensure minimum segment length
        lookahead_end = max(lookahead_end, self.progress_index + self.cfg.min_waypoints)
        lookahead_end = min(lookahead_end, n)

        return self.path[self.progress_index:lookahead_end]

    @property
    def is_complete(self) -> bool:
        """True if the vehicle has reached the end of the path."""
        return self.progress_index >= len(self.path) - self.cfg.min_waypoints

    @property
    def progress_fraction(self) -> float:
        """Progress through the full figure-8 as a fraction [0, 1]."""
        return self.progress_index / max(len(self.path) - 1, 1)


# ---------------------------------------------------------------------------
# Transform + Slice convenience function
# ---------------------------------------------------------------------------

def transform_path(
    template_path_xypk: np.ndarray,
    icp_result: ICPResult,
) -> np.ndarray:
    """Transform `(N, 4)` [x, y, psi, kappa] template path into SLAM frame."""
    path_xy_slam = apply_transform(template_path_xypk[:, :2], icp_result.R, icp_result.t)
    theta = icp_result.transform_angle()
    psi_slam = template_path_xypk[:, 2] + theta
    kappa = template_path_xypk[:, 3]
    return np.column_stack([path_xy_slam, psi_slam, kappa])


def transform_and_slice(
    template_path_xypk: np.ndarray,
    icp_result: ICPResult,
    vehicle_xy: np.ndarray,
    slicer: Optional[MonotonicSlicer] = None,
    slicer_cfg: SlicerConfig | None = None,
) -> Tuple[np.ndarray, MonotonicSlicer]:
    """
    Apply the ICP transform to the template path, then slice.

    Parameters
    ----------
    template_path_xypk : (N, 4)
        Original template path [x, y, ψ, κ].
    icp_result : ICPResult
        The converged ICP registration result.
    vehicle_xy : (2,)
        Current vehicle position in SLAM frame.
    slicer : MonotonicSlicer, optional
        Reuse an existing slicer (keeps progress state).
        If None, creates a new one.

    Returns
    -------
    segment : (L, 4) waypoints for the controller.
    slicer : the MonotonicSlicer instance (pass back on next call).
    """
    if slicer is None:
        slicer = MonotonicSlicer(transform_path(template_path_xypk, icp_result), slicer_cfg)

    segment = slicer.update(vehicle_xy)
    return segment, slicer


# ---------------------------------------------------------------------------
# CLI demo
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from skidpad_template import build_skidpad_template, SkidpadConfig
    from skidpad_icp import rotation_matrix_2d

    # Build template
    cfg = SkidpadConfig()
    _, path_xypk = build_skidpad_template(cfg)
    print(f"Template path: {path_xypk.shape[0]} waypoints")

    # Simulate: identity transform (template = SLAM frame)
    from skidpad_icp import ICPResult
    identity_result = ICPResult(
        R=np.eye(2), t=np.zeros(2),
        converged=True, iterations=0,
        mean_residual=0.0, num_inliers=100,
        inlier_ratio=1.0, residuals=np.zeros(100),
    )

    # Create slicer
    slicer = None

    # Simulate vehicle driving along the path
    test_positions = path_xypk[::500, :2]  # sample every 500th waypoint
    for i, pos in enumerate(test_positions):
        segment, slicer = transform_and_slice(
            path_xypk, identity_result, pos, slicer
        )
        print(
            f"  Step {i:3d} | pos=({pos[0]:7.2f}, {pos[1]:7.2f}) | "
            f"progress={slicer.progress_fraction:.1%} | "
            f"segment_len={len(segment)}"
        )

    print(f"\nPath complete: {slicer.is_complete}")
