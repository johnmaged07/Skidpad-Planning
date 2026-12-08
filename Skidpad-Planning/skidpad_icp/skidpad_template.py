#!/usr/bin/env python3
"""
skidpad_template.py — Canonical Skidpad Cone & Figure-8 Path Template
=====================================================================
Provides both:
  1. Object API (`SkidpadTemplate`, `build_template`, `self_check`, colour IDs)
     used by `Template skidpad eufs csv.py`.
  2. Functional API (`SkidpadConfig`, `generate_cone_map`, `build_skidpad_template`)
     used by `skidpad_icp.py`, `skidpad_slicer.py`, and `skidpad_pipeline.py`.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np

# Cone colour IDs
BLUE: int = 0
YELLOW: int = 1
ORANGE_SMALL: int = 2
ORANGE_BIG: int = 3


@dataclass
class SkidpadConfig:
    """Geometric parameters matching EUFS / Formula Student skidpad layout."""
    circle_radius: float = 7.625          # mid-lane circle radius (m)
    center_distance: float = 18.25        # distance between left & right centres (m)
    track_width: float = 3.0              # track width between inner & outer rings (m)
    entry_length: float = 15.0            # entry straight length before x=0 (m)
    exit_length: float = 15.0             # exit straight length after x=0 (m)
    n_inner_cones: int = 15               # cones per inner ring
    n_outer_cones: int = 23               # cones per outer ring
    straight_cone_spacing: float = 3.0    # spacing along entry/exit straights (m)
    path_step: float = 0.10               # waypoint spacing along figure-8 path (m)

    @property
    def right_center(self) -> np.ndarray:
        return np.array([0.0, -0.5 * self.center_distance], dtype=float)

    @property
    def left_center(self) -> np.ndarray:
        return np.array([0.0, +0.5 * self.center_distance], dtype=float)

    @property
    def inner_radius(self) -> float:
        return self.circle_radius - 0.5 * self.track_width

    @property
    def outer_radius(self) -> float:
        return self.circle_radius + 0.5 * self.track_width


def _circle_ring(center: np.ndarray, radius: float, count: int) -> np.ndarray:
    angles = np.linspace(0.0, 2.0 * np.pi, count, endpoint=False)
    return np.column_stack([
        center[0] + radius * np.cos(angles),
        center[1] + radius * np.sin(angles),
    ])


def generate_cone_Array(cfg: SkidpadConfig | None = None) -> np.ndarray:
    """Generate canonical `(M, 3)` cone array `[x, y, colour_id]`."""
    if cfg is None:
        cfg = SkidpadConfig()

    rc = cfg.right_center
    lc = cfg.left_center
    r_in = cfg.inner_radius
    r_out = cfg.outer_radius
    half_w = 0.5 * cfg.track_width

    # Right circle: inner = blue, outer = yellow
    right_inner = _circle_ring(rc, r_in, cfg.n_inner_cones)
    right_outer = _circle_ring(rc, r_out, cfg.n_outer_cones)

    # Left circle: inner = yellow, outer = blue
    left_inner = _circle_ring(lc, r_in, cfg.n_inner_cones)
    left_outer = _circle_ring(lc, r_out, cfg.n_outer_cones)

    # Entry/exit straight lanes (excluding ±entry/exit endpoints reserved for big_orange)
    xs = np.arange(-cfg.entry_length + cfg.straight_cone_spacing,
                   cfg.exit_length,
                   cfg.straight_cone_spacing)
    straight_blue = np.column_stack([xs, np.full_like(xs, +half_w)])
    straight_yellow = np.column_stack([xs, np.full_like(xs, -half_w)])

    big_orange = np.array([
        [-cfg.entry_length, +half_w],
        [-cfg.entry_length, -half_w],
        [+cfg.exit_length, +half_w],
        [+cfg.exit_length, -half_w],
    ], dtype=float)

    blue_xy = np.vstack([right_inner, left_outer, straight_blue])
    yellow_xy = np.vstack([right_outer, left_inner, straight_yellow])

    cones = np.vstack([
        np.column_stack([blue_xy, np.full(len(blue_xy), BLUE)]),
        np.column_stack([yellow_xy, np.full(len(yellow_xy), YELLOW)]),
        np.column_stack([big_orange, np.full(len(big_orange), ORANGE_BIG)]),
    ])
    return cones


def _cones_xyc_to_map(cones_xyc: np.ndarray) -> Dict[str, np.ndarray]:
    if len(cones_xyc) == 0:
        empty = np.zeros((0, 2), dtype=float)
        return {
            "blue": empty,
            "yellow": empty,
            "orange_small": empty,
            "orange_big": empty,
            "all": empty,
        }
    return {
        "blue": cones_xyc[cones_xyc[:, 2] == BLUE, :2].copy(),
        "yellow": cones_xyc[cones_xyc[:, 2] == YELLOW, :2].copy(),
        "orange_small": cones_xyc[cones_xyc[:, 2] == ORANGE_SMALL, :2].copy(),
        "orange_big": cones_xyc[cones_xyc[:, 2] == ORANGE_BIG, :2].copy(),
        "all": cones_xyc[:, :2].copy(),
    }


def generate_cone_map(cfg: SkidpadConfig | None = None) -> Dict[str, np.ndarray]:
    """Return cone dictionary `{'blue', 'yellow', 'orange_small', 'orange_big', 'all'}`."""
    return _cones_xyc_to_map(generate_cone_Array(cfg))


def generate_figure8_path(cfg: SkidpadConfig | None = None) -> np.ndarray:
    """
    Build analytical figure-8 centreline `[x, y, psi, kappa]` of shape `(N, 4)`:
      1. Entry straight from `(-entry_length, 0)` to `(0, 0)`
      2. 2 clockwise laps on the right circle
      3. 2 counter-clockwise laps on the left circle
      4. Exit straight from `(0, 0)` to `(+exit_length, 0)`
    """
    if cfg is None:
        cfg = SkidpadConfig()

    ds = cfg.path_step
    rc = cfg.right_center
    lc = cfg.left_center
    r = cfg.circle_radius

    # 1. Entry straight to x = 0 (smoothly blending y from 0 to top of right mid-lane)
    n_entry = max(int(round(cfg.entry_length / ds)), 2)
    x_entry = np.linspace(-cfg.entry_length, 0.0, n_entry, endpoint=False)
    y_top_right = rc[1] + r  # -1.5 m for EUFS (rc=-9.125, r=7.625), 0.0 m if r=9.125
    u_en = (x_entry + cfg.entry_length) / max(cfg.entry_length, 1e-6)
    y_entry = y_top_right * (3.0 * u_en**2 - 2.0 * u_en**3)

    # 2. Right circle: 2 clockwise laps starting at angle +pi/2 (top of right circle)
    circumference = 2.0 * np.pi * r
    n_lap = max(int(round(circumference / ds)), 16)
    angles_right = np.linspace(0.5 * np.pi, 0.5 * np.pi - 4.0 * np.pi, 2 * n_lap, endpoint=False)
    x_right = rc[0] + r * np.cos(angles_right)
    y_right = rc[1] + r * np.sin(angles_right)

    # Smooth short crossover bridge if y_top_right != y_bot_left
    y_bot_left = lc[1] - r
    if abs(y_bot_left - y_top_right) > 1e-6:
        bridge_len = abs(y_bot_left - y_top_right) * 2.0
        n_bridge = max(int(round(bridge_len / ds)), 4)
        s_b = np.linspace(0.0, 1.0, n_bridge, endpoint=False)
        x_bridge = np.zeros_like(s_b)
        y_bridge = y_top_right + (y_bot_left - y_top_right) * (3.0 * s_b**2 - 2.0 * s_b**3)
    else:
        x_bridge = np.zeros(0, dtype=float)
        y_bridge = np.zeros(0, dtype=float)

    # 3. Left circle: 2 counter-clockwise laps starting at angle -pi/2 (bottom of left circle)
    angles_left = np.linspace(-0.5 * np.pi, -0.5 * np.pi + 4.0 * np.pi, 2 * n_lap, endpoint=False)
    x_left = lc[0] + r * np.cos(angles_left)
    y_left = lc[1] + r * np.sin(angles_left)

    # 4. Exit straight from x = 0 to +exit_length (blending y back to 0)
    n_exit = max(int(round(cfg.exit_length / ds)), 2) + 1
    x_exit = np.linspace(0.0, cfg.exit_length, n_exit, endpoint=True)
    u_ex = x_exit / max(cfg.exit_length, 1e-6)
    y_exit = y_bot_left * (1.0 - (3.0 * u_ex**2 - 2.0 * u_ex**3))

    xs = np.concatenate([x_entry, x_right, x_bridge, x_left, x_exit])
    ys = np.concatenate([y_entry, y_right, y_bridge, y_left, y_exit])

    # Compute heading psi and signed curvature kappa via central differences
    dx = np.gradient(xs)
    dy = np.gradient(ys)
    ddx = np.gradient(dx)
    ddy = np.gradient(dy)
    psi = np.arctan2(dy, dx)
    denom = np.maximum((dx * dx + dy * dy) ** 1.5, 1e-9)
    kappa = (dx * ddy - dy * ddx) / denom

    return np.column_stack([xs, ys, psi, kappa])


def build_skidpad_template(
    cfg: SkidpadConfig | None = None,
) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    """Return `(cone_map, path_xypk)` for `SkidpadPipeline` and `skidpad_slicer`."""
    if cfg is None:
        cfg = SkidpadConfig()
    return generate_cone_map(cfg), generate_figure8_path(cfg)


@dataclass
class SkidpadTemplate:
    """Combined skidpad cone + centreline template container."""
    config: SkidpadConfig
    cones: np.ndarray       # (M, 3) [x, y, colour_id]
    path: np.ndarray        # (N, 4) [x, y, psi, kappa]

    @property
    def cone_map(self) -> Dict[str, np.ndarray]:
        return _cones_xyc_to_map(self.cones)

    @property
    def reference_centres(self) -> np.ndarray:
        return np.array([self.config.right_center, self.config.left_center], dtype=float)

    def with_cones(self, cones_xyc: np.ndarray) -> "SkidpadTemplate":
        arr = np.asarray(cones_xyc, dtype=float).reshape(-1, 3)
        return SkidpadTemplate(config=self.config, cones=arr.copy(), path=self.path.copy())

    def save_csv(self, out_stem: str) -> Tuple[Path, Path]:
        stem_path = Path(out_stem)
        stem_path.parent.mkdir(parents=True, exist_ok=True)
        cones_file = stem_path.with_name(f"{stem_path.name}_cones.csv")
        path_file = stem_path.with_name(f"{stem_path.name}_path.csv")

        with open(cones_file, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["x", "y", "colour_id"])
            for row in self.cones:
                writer.writerow([f"{row[0]:.6f}", f"{row[1]:.6f}", int(row[2])])

        with open(path_file, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["x", "y", "psi", "kappa"])
            for row in self.path:
                writer.writerow([f"{row[0]:.6f}", f"{row[1]:.6f}",
                                 f"{row[2]:.6f}", f"{row[3]:.6f}"])

        print(f"  Saved cones CSV -> {cones_file}")
        print(f"  Saved path CSV  -> {path_file}")
        return cones_file, path_file


def build_template(cfg: SkidpadConfig | None = None) -> SkidpadTemplate:
    """Construct analytical `SkidpadTemplate`."""
    if cfg is None:
        cfg = SkidpadConfig()
    return SkidpadTemplate(
        config=cfg,
        cones=generate_cone_Array(cfg),
        path=generate_figure8_path(cfg),
    )


def self_check(template: SkidpadTemplate) -> Dict[str, Any]:
    """Validate cone geometry, circle centres, ring radii, and figure-8 path."""
    cfg = template.config
    cones = template.cones
    xy = cones[:, :2]
    unique_xy = np.unique(np.round(xy, 5), axis=0) if len(xy) > 0 else xy

    rc = cfg.right_center
    lc = cfg.left_center
    d_right = np.linalg.norm(xy - rc, axis=1)
    d_left = np.linalg.norm(xy - lc, axis=1)

    r_in_exp = cfg.inner_radius
    r_out_exp = cfg.outer_radius

    right_in_mask = np.abs(d_right - r_in_exp) < 0.35
    right_out_mask = np.abs(d_right - r_out_exp) < 0.35
    left_in_mask = np.abs(d_left - r_in_exp) < 0.35
    left_out_mask = np.abs(d_left - r_out_exp) < 0.35

    r_in_meas = float(np.mean(np.concatenate([d_right[right_in_mask], d_left[left_in_mask]]))) \
        if (np.any(right_in_mask) or np.any(left_in_mask)) else float("nan")
    r_out_meas = float(np.mean(np.concatenate([d_right[right_out_mask], d_left[left_out_mask]]))) \
        if (np.any(right_out_mask) or np.any(left_out_mask)) else float("nan")

    circle_mask = np.isin(cones[:, 2], (BLUE, YELLOW))
    crossing_offset = float(np.linalg.norm(cones[circle_mask, :2].mean(axis=0))) \
        if np.any(circle_mask) else float("nan")

    path_diffs = np.diff(template.path[:, :2], axis=0)
    path_length = float(np.sum(np.linalg.norm(path_diffs, axis=1)))

    ok = (
        len(unique_xy) >= 50
        and abs(r_in_meas - r_in_exp) < 0.2
        and abs(r_out_meas - r_out_exp) < 0.2
        and crossing_offset < 0.5
    )

    return {
        "total_cones": int(len(cones)),
        "unique_xy_cones": int(len(unique_xy)),
        "blue_cones": int(np.sum(cones[:, 2] == BLUE)),
        "yellow_cones": int(np.sum(cones[:, 2] == YELLOW)),
        "big_orange_cones": int(np.sum(cones[:, 2] == ORANGE_BIG)),
        "crossing_offset_m": round(crossing_offset, 6),
        "inner_ring_radius_m": round(r_in_meas, 4),
        "outer_ring_radius_m": round(r_out_meas, 4),
        "center_distance_m": round(float(np.linalg.norm(lc - rc)), 4),
        "path_waypoints": int(len(template.path)),
        "path_length_m": round(path_length, 2),
        "status": "PASS" if ok else "WARN",
    }
