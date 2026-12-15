#!/usr/bin/env python3
"""
skidpad_icp.py — 2D Registration for Skidpad Prior-Map
======================================================
Two-stage registration:

  Stage A: Circle-Centre Relocalization (robust, handles symmetry)
    - Fit circles to subsets of SLAM cones (RANSAC-style powerset)
    - Cluster circle centres to find the two skidpad circle centres
    - Compute (R, t) from the reference ↔ detected centre pairs

  Stage B: Optional ICP Refinement
    - Point-to-point Kabsch-Umeyama SVD
    - KD-Tree nearest-neighbour with outlier rejection
    - Refines Stage A's transform to sub-cone accuracy

Stage A is based on papalotis/ft-fsd-path-planning (skidpad_relocalizer.py).
Stage B is the classical ICP from your architecture document.

Both stages are exposed independently so the pipeline can run them
as Thread A (combined) and Thread B (RANSAC fallback).
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
import math
from typing import List, Optional, Tuple

import numpy as np
from scipy.spatial import KDTree
from scipy.spatial.distance import cdist


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class ICPConfig:
    """Tuneable ICP registration parameters."""
    entry_length: float = 15.0               # distance from car start to skidpad crossing (m)

    # Pure ICP refinement
    max_iterations: int = 30
    convergence_threshold: float = 1e-5
    tau_max: float = 2.0                     # outlier gate (m)
    min_inlier_count: int = 12
    min_inlier_ratio: float = 0.50
    residual_threshold: float = 0.65         # max mean residual to accept (m)


# ---------------------------------------------------------------------------
# 2D Rigid Transform Utilities
# ---------------------------------------------------------------------------

def rotation_matrix_2d(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])


def apply_transform(points: np.ndarray, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    return (R @ points.T).T + t


def angle_from_2d_vector(v: np.ndarray) -> float:
    return float(np.arctan2(v[1], v[0]))


def rotate_points(points: np.ndarray, theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    R = np.array([[c, -s], [s, c]])
    return points @ R.T


# ---------------------------------------------------------------------------
# Circle Fitting (Hyper-Fit, from reference repo math_utils.py)
# ---------------------------------------------------------------------------

def circle_fit(coords: np.ndarray, max_iter: int = 99) -> np.ndarray:
    """Fit a circle to 2D points. Returns [cx, cy, radius]."""
    X = coords[:, 0]
    Y = coords[:, 1]
    n = len(X)

    Xi = X - X.mean()
    Yi = Y - Y.mean()
    Zi = Xi * Xi + Yi * Yi

    Mxy = (Xi * Yi).sum() / n
    Mxx = (Xi * Xi).sum() / n
    Myy = (Yi * Yi).sum() / n
    Mxz = (Xi * Zi).sum() / n
    Myz = (Yi * Zi).sum() / n
    Mzz = (Zi * Zi).sum() / n

    Mz = Mxx + Myy
    Cov_xy = Mxx * Myy - Mxy * Mxy
    Var_z = Mzz - Mz * Mz

    A2 = 4 * Cov_xy - 3 * Mz * Mz - Mzz
    A1 = Var_z * Mz + 4.0 * Cov_xy * Mz - Mxz * Mxz - Myz * Myz
    A0 = (Mxz * (Mxz * Myy - Myz * Mxy)
          + Myz * (Myz * Mxx - Mxz * Mxy)
          - Var_z * Cov_xy)
    A22 = A2 + A2

    y = A0
    x = 0.0
    for _ in range(max_iter):
        Dy = A1 + x * (A22 + 16.0 * x * x)
        if abs(Dy) < 1e-15:
            break
        x_new = x - y / Dy
        if x_new == x or not np.isfinite(x_new):
            break
        y_new = A0 + x_new * (A1 + x_new * (A2 + 4.0 * x_new * x_new))
        if abs(y_new) >= abs(y):
            break
        x, y = x_new, y_new

    det = x * x - x * Mz + Cov_xy
    if abs(det) < 1e-15:
        return np.array([X.mean(), Y.mean(), 0.0])

    X_center = (Mxz * (Myy - x) - Myz * Mxy) / det / 2.0
    Y_center = (Myz * (Mxx - x) - Mxz * Mxy) / det / 2.0

    cx = X_center + X.mean()
    cy = Y_center + Y.mean()
    r = np.sqrt(abs(X_center**2 + Y_center**2 + Mz))

    return np.array([cx, cy, r])


# ---------------------------------------------------------------------------
# Stage A: Circle-Centre Relocalization
# ---------------------------------------------------------------------------

def _pairwise_distances(points: np.ndarray) -> np.ndarray:
    """Squared pairwise distance matrix."""
    diff = points[:, None, :] - points[None, :, :]
    return np.sum(diff ** 2, axis=-1)


def _circle_fit_batch(subsets: np.ndarray, max_iter: int = 30) -> np.ndarray:
    """
    Vectorised Hyper-Fit circle solver on `(B, S, 2)` point subsets.
    Returns `(B, 3)` array of `[cx, cy, radius]`.
    """
    X = subsets[:, :, 0]
    Y = subsets[:, :, 1]
    X_mean = X.mean(axis=1, keepdims=True)
    Y_mean = Y.mean(axis=1, keepdims=True)

    Xi = X - X_mean
    Yi = Y - Y_mean
    Zi = Xi * Xi + Yi * Yi

    Mxy = (Xi * Yi).mean(axis=1)
    Mxx = (Xi * Xi).mean(axis=1)
    Myy = (Yi * Yi).mean(axis=1)
    Mxz = (Xi * Zi).mean(axis=1)
    Myz = (Yi * Zi).mean(axis=1)
    Mzz = (Zi * Zi).mean(axis=1)

    Mz = Mxx + Myy
    Cov_xy = Mxx * Myy - Mxy * Mxy
    Var_z = Mzz - Mz * Mz

    A2 = 4.0 * Cov_xy - 3.0 * Mz * Mz - Mzz
    A1 = Var_z * Mz + 4.0 * Cov_xy * Mz - Mxz * Mxz - Myz * Myz
    A0 = (
        Mxz * (Mxz * Myy - Myz * Mxy)
        + Myz * (Myz * Mxx - Mxz * Mxy)
        - Var_z * Cov_xy
    )
    A22 = A2 + A2

    x = np.zeros_like(A0)
    y = A0.copy()
    active = np.ones(len(A0), dtype=bool)

    for _ in range(max_iter):
        if not np.any(active):
            break
        xa = x[active]
        ya = y[active]
        Dy = A1[active] + xa * (A22[active] + 16.0 * xa * xa)
        good_dy = np.abs(Dy) >= 1e-15
        x_new = np.where(good_dy, xa - ya / np.where(good_dy, Dy, 1.0), xa)
        y_new = A0[active] + x_new * (A1[active] + x_new * (A2[active] + 4.0 * x_new * x_new))
        improve = good_dy & np.isfinite(x_new) & (x_new != xa) & (np.abs(y_new) < np.abs(ya))

        idx_active = np.flatnonzero(active)
        x[idx_active[improve]] = x_new[improve]
        y[idx_active[improve]] = y_new[improve]
        active[idx_active[~improve]] = False

    det = x * x - x * Mz + Cov_xy
    valid = np.abs(det) >= 1e-15
    safe_det = np.where(valid, det, 1.0)

    X_center = np.where(valid, (Mxz * (Myy - x) - Myz * Mxy) / safe_det / 2.0, 0.0)
    Y_center = np.where(valid, (Myz * (Mxx - x) - Mxz * Mxy) / safe_det / 2.0, 0.0)

    cx = X_center + X_mean[:, 0]
    cy = Y_center + Y_mean[:, 0]
    r = np.where(valid, np.sqrt(np.abs(X_center ** 2 + Y_center ** 2 + Mz)), 0.0)
    return np.column_stack([cx, cy, r])


def infer_template_ring_radii(
    template_cones: np.ndarray,
    reference_centres: np.ndarray,
) -> Optional[Tuple[float, ...]]:
    """
    Automatically detect the concentric cone-ring radii present in `template_cones`
    around `reference_centres` (e.g. `(6.125, 9.125)` for EUFS or `(7.625, 10.625)` for FSG).
    """
    if len(template_cones) == 0 or len(reference_centres) == 0:
        return None
    dists = np.concatenate([
        np.linalg.norm(template_cones - c, axis=1) for c in reference_centres
    ])
    ring_dists = np.sort(dists[(dists >= 3.5) & (dists <= 13.0)])
    if len(ring_dists) < 6:
        return None

    # Group 1D distances separated by > 0.4 m and keep rings with >= 6 cones
    splits = np.flatnonzero(np.diff(ring_dists) > 0.4) + 1
    groups = np.split(ring_dists, splits)
    radii = tuple(float(np.median(g)) for g in groups if len(g) >= 6)
    return radii if radii else None


def circle_fit_powerset(
    points: np.ndarray,
    cfg: ICPConfig,
    expected_radii: Optional[Tuple[float, ...]] = None,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Fit circles to spatially local subsets of size 3..max_powerset_size.
    Uses a KD-Tree k-NN locality bound to avoid O(N^5) blow-up on full maps
    and supports both inner and outer concentric skidpad cone rings.
    Returns list of `(circle_params[cx,cy,r], index_set)`.
    """
    out: List[Tuple[np.ndarray, np.ndarray]] = []
    n = len(points)
    if n < 3:
        return out

    if expected_radii is None:
        if cfg.circle_radii_expected is not None:
            expected_radii = cfg.circle_radii_expected
        else:
            half_w = 0.5 * cfg.track_width
            expected_radii = (
                cfg.circle_radius_expected - half_w,
                cfg.circle_radius_expected,
                cfg.circle_radius_expected + half_w,
            )
            r_tol = min(cfg.circle_radius_tolerance, cfg.ring_radius_tolerance)
    if expected_radii is not None and cfg.circle_radii_expected is not None:
        r_tol = cfg.ring_radius_tolerance
    elif "r_tol" not in locals():
        r_tol = cfg.ring_radius_tolerance

    radii_arr = np.asarray(expected_radii, dtype=float)
    k_nn = min(cfg.max_local_neighbours, n)
    max_size = min(cfg.max_powerset_size, k_nn)
    rng = np.random.RandomState(42)

    # Build local neighbourhoods around each point so runtime is O(N * C(k, s)) instead of O(N^5)
    if n <= cfg.max_local_neighbours:
        neighbourhoods = [np.arange(n, dtype=int)]
    else:
        tree = KDTree(points)
        max_span = max(cfg.max_cone_spacing * (max_size - 1), cfg.max_cone_spacing * 2.2)
        nn_dists, nn_idxs = tree.query(points, k=k_nn)
        neighbourhoods = [
            np.sort(nn_idxs[i][nn_dists[i] <= max_span])
            for i in range(n)
        ]

    for size in range(3, max_size + 1):
        seen = set()
        idx_list = []
        for nbrs in neighbourhoods:
            if len(nbrs) < size:
                continue
            for comb in combinations(nbrs.tolist(), size):
                if comb not in seen:
                    seen.add(comb)
                    idx_list.append(comb)

        if not idx_list:
            continue

        idx_mat = np.asarray(idx_list, dtype=int)          # (B, size)
        subsets = points[idx_mat]                          # (B, size, 2)

        # Vectorised nearest-neighbour spacing filter
        diff = subsets[:, :, None, :] - subsets[:, None, :, :]
        pw_sq = np.sum(diff * diff, axis=-1)
        eye_mask = np.eye(size, dtype=bool)[None, :, :]
        pw_sq = np.where(eye_mask, np.inf, pw_sq)
        mean_spacing = np.sqrt(np.min(pw_sq, axis=2)).mean(axis=1)
        spacing_ok = (mean_spacing > cfg.min_cone_spacing) & (mean_spacing < cfg.max_cone_spacing)

        if not np.any(spacing_ok):
            continue

        idx_mat = idx_mat[spacing_ok]
        subsets = subsets[spacing_ok]

        # Fit circles in a single vectorised batch
        subsets_noisy = subsets + rng.randn(*subsets.shape) * 1e-3
        fits = _circle_fit_batch(subsets_noisy)            # (B', 3)

        # Match against any expected skidpad cone-ring radius
        rad_err = np.min(np.abs(fits[:, 2:3] - radii_arr[None, :]), axis=1)
        rad_ok = (fits[:, 2] > 0.0) & (rad_err <= r_tol)
        if not np.any(rad_ok):
            continue

        idx_mat = idx_mat[rad_ok]
        subsets = subsets[rad_ok]
        fits = fits[rad_ok]

        # Residual check against clean (un-noised) cone positions
        dists_to_circle = np.abs(
            np.linalg.norm(subsets - fits[:, None, :2], axis=2) - fits[:, 2:3]
        )
        res_ok = dists_to_circle.mean(axis=1) <= cfg.max_circle_residual

        for fit, idxs in zip(fits[res_ok], idx_mat[res_ok]):
            out.append((fit, idxs))

    return out


def cluster_circle_centres(
    potential_circles: List[Tuple[np.ndarray, np.ndarray]],
    cfg: ICPConfig,
) -> np.ndarray:
    """
    Cluster the fitted circle centres and select the highest-support pair
    matching the expected inter-centre distance.
    Returns (2, 2) array of candidate centres.
    """
    from scipy.cluster.hierarchy import fcluster, linkage

    centres = np.array([c[:2] for c, _ in potential_circles])
    # Weight 4+ point circle fits higher than 3-point fits (which always have 0 residual)
    weights = np.array([1.0 if len(idxs) <= 3 else float(len(idxs)) for _, idxs in potential_circles])

    if len(centres) < 2:
        raise ValueError("Not enough circle fits to cluster")

    # Average linkage prevents single-linkage bridge chaining across scattered noise fits
    Z = linkage(centres, method="average")
    labels = fcluster(Z, t=cfg.dbscan_eps, criterion="distance")

    unique_labels = np.unique(labels)
    if len(unique_labels) < 2:
        raise ValueError("Could not find two distinct circle centre clusters")

    cluster_info = {}
    for lbl in unique_labels:
        mask = labels == lbl
        cluster_info[lbl] = (
            np.median(centres[mask], axis=0),
            float(np.sum(weights[mask])),
        )

    best_centres = None
    best_score = -1.0
    closest_dist_error = float("inf")

    for l1, l2 in combinations(unique_labels, 2):
        c1, w1 = cluster_info[l1]
        c2, w2 = cluster_info[l2]
        dist = float(np.linalg.norm(c1 - c2))
        err = abs(dist - cfg.center_distance_expected)
        if err < closest_dist_error:
            closest_dist_error = err
        if err <= cfg.center_distance_tolerance:
            # Prefer high-support circle clusters with accurate separation
            score = (w1 * w2) / (0.1 + err)
            if score > best_score:
                best_score = score
                best_centres = np.array([c1, c2])

    if best_centres is None:
        raise ValueError(
            f"Best centre pair distance error {closest_dist_error:.2f} m "
            f"exceeds tolerance {cfg.center_distance_tolerance} m"
        )

    return best_centres


def compute_transform_from_centres(
    reference_centres: np.ndarray,
    detected_centres: np.ndarray,
    vehicle_position: np.ndarray,
    vehicle_heading: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute (R, t) that maps from template frame to SLAM frame,
    given the reference and detected circle centres.

    Correctly handles left/right disambiguation using the vehicle heading.

    Returns (R, t) such that: point_slam = R @ point_template + t
    """
    # Determine which detected centre is right vs left
    # In vehicle frame, right circle centre has negative Y
    heading_vec = np.array([np.cos(vehicle_heading), np.sin(vehicle_heading)])
    centres_in_vehicle = detected_centres - vehicle_position

    # Rotate to vehicle frame
    yaw = vehicle_heading
    centres_vf = rotate_points(centres_in_vehicle, -yaw)

    # Right centre has negative Y in vehicle frame
    if centres_vf[0, 1] < centres_vf[1, 1]:
        right_detected = detected_centres[0]
        left_detected = detected_centres[1]
    else:
        right_detected = detected_centres[1]
        left_detected = detected_centres[0]

    right_ref = reference_centres[0]  # (0, -D/2)
    left_ref = reference_centres[1]   # (0, +D/2)

    # Compute rotation from reference axis to detected axis
    ref_axis = left_ref - right_ref
    det_axis = left_detected - right_detected

    ref_angle = angle_from_2d_vector(ref_axis)
    det_angle = angle_from_2d_vector(det_axis)
    rotation_angle = det_angle - ref_angle

    R = rotation_matrix_2d(rotation_angle)

    # Compute least-squares translation from the midpoint of both centres
    mid_ref = 0.5 * (right_ref + left_ref)
    mid_det = 0.5 * (right_detected + left_detected)
    t = mid_det - R @ mid_ref

    return R, t


# ---------------------------------------------------------------------------
# Stage B: Kabsch-Umeyama SVD (ICP point-to-point)
# ---------------------------------------------------------------------------

def _trimmed_mean(distances: np.ndarray, trim_frac: float = 0.75, min_keep: int = 8) -> float:
    """Return mean of the smallest `trim_frac` fraction of distances."""
    n = len(distances)
    if n == 0:
        return float("inf")
    k = max(min(min_keep, n), int(math.ceil(trim_frac * n)))
    k = min(k, n)
    if k == n:
        return float(np.mean(distances))
    part = np.partition(distances, k - 1)[:k]
    return float(np.mean(part))


def filter_slam_cones(
    slam_cones: np.ndarray,
    min_sep: float = 0.55,
    max_isolated_dist: float = 6.5,
) -> np.ndarray:
    """
    Filter SLAM cones before registration:
      1. Drop non-finite rows.
      2. Merge near-duplicate detections (< min_sep, safely smaller than any physical cone gap)
         into their centroid so duplicate clusters cannot outvote real cones.
      3. Once enough map cones exist (>= 16), remove isolated outlier spikes farther than
         `max_isolated_dist` from every other cone.
    """
    if slam_cones is None or len(slam_cones) == 0:
        return np.zeros((0, 2), dtype=float)
    pts = np.asarray(slam_cones, dtype=float)
    valid = np.isfinite(pts).all(axis=1)
    pts = pts[valid]
    if len(pts) <= 1:
        return pts

    # Merge near-duplicate detections into centroids
    used = np.zeros(len(pts), dtype=bool)
    merged: List[np.ndarray] = []
    min_sep_sq = min_sep * min_sep
    for i in range(len(pts)):
        if used[i]:
            continue
        diffs = pts[i:] - pts[i]
        d2 = np.sum(diffs * diffs, axis=1)
        group_idx = np.where((~used[i:]) & (d2 <= min_sep_sq))[0] + i
        used[group_idx] = True
        merged.append(np.mean(pts[group_idx], axis=0))
    filtered = np.asarray(merged, dtype=float)

    # Remove isolated singleton spikes once map is sufficiently populated
    if len(filtered) >= 16 and max_isolated_dist > 0.0:
        dmat = cdist(filtered, filtered)
        np.fill_diagonal(dmat, np.inf)
        nn_dists = np.min(dmat, axis=1)
        keep = nn_dists <= max_isolated_dist
        if int(np.sum(keep)) >= 12:
            filtered = filtered[keep]

    return filtered


def compute_transform_svd(
    source: np.ndarray,
    target: np.ndarray,
    weights: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Weighted Kabsch-Umeyama 2D: find R, t minimising sum_i w_i * ||target_i - (R*source_i + t)||^2.
    """
    if weights is None:
        w = np.ones(len(source), dtype=float)
    else:
        w = np.asarray(weights, dtype=float)
    w_sum = float(np.sum(w))
    if w_sum <= 1e-12:
        w = np.ones(len(source), dtype=float)
        w_sum = float(len(source))

    w_norm = (w / w_sum)[:, None]
    centroid_src = np.sum(w_norm * source, axis=0)
    centroid_tgt = np.sum(w_norm * target, axis=0)
    src_c = source - centroid_src
    tgt_c = target - centroid_tgt
    H = (w_norm * src_c).T @ tgt_c
    U, _, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    R = Vt.T @ np.diag([1.0, 1.0 if d >= 0.0 else -1.0]) @ U.T
    t = centroid_tgt - R @ centroid_src
    return R, t


def _nearest_template_matches(
    transformed_template: np.ndarray,
    slam_cones: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Find nearest template cone index and Euclidean distance for each SLAM cone via cdist."""
    dist_mat = cdist(slam_cones, transformed_template)
    tpl_indices = np.argmin(dist_mat, axis=1)
    distances = dist_mat[np.arange(len(slam_cones)), tpl_indices]
    return distances, tpl_indices


def refine_with_icp(
    template_cones: np.ndarray,
    slam_cones: np.ndarray,
    initial_R: np.ndarray,
    initial_t: np.ndarray,
    cfg: ICPConfig,
) -> 'ICPResult':
    """
    Refine an initial (R, t) with point-to-point ICP.
    Matches observed SLAM cones against the transformed prior template so both
    full-map and partial-visibility SLAM frames converge without boundary pull,
    and solves the direct canonical-to-SLAM Kabsch-Umeyama SVD each iteration.
    """
    if len(template_cones) < 3 or len(slam_cones) < cfg.min_inlier_count:
        return ICPResult(
            R=initial_R.copy(), t=initial_t.copy(),
            converged=False, iterations=0,
            mean_residual=float("inf"),
            num_inliers=0, inlier_ratio=0.0,
            residuals=np.array([]),
        )

    R_cum = initial_R.copy()
    t_cum = initial_t.copy()
    prev_error = float("inf")
    converged = False
    iterations_run = 0

    transformed = apply_transform(template_cones, R_cum, t_cum)
    distances, tpl_indices = _nearest_template_matches(transformed, slam_cones)

    for iteration in range(cfg.max_iterations):
        iterations_run = iteration + 1

        # Outlier rejection on observed SLAM cones
        inlier_mask = distances < cfg.tau_max
        n_inliers = int(np.sum(inlier_mask))
        if n_inliers < cfg.min_inlier_count:
            break

        matched_tpl = tpl_indices[inlier_mask]
        src = template_cones[matched_tpl]
        tgt = slam_cones[inlier_mask]

        # Guard against degenerate single-cone / collinear collapse
        unique_tpl, inv_idx, tpl_counts = np.unique(
            matched_tpl, return_inverse=True, return_counts=True
        )
        min_unique = max(3, min(cfg.min_inlier_count // 2, len(template_cones)))
        if (
            len(unique_tpl) < min_unique
            or np.linalg.matrix_rank(src - src.mean(axis=0), tol=1e-6) < 2
        ):
            break

        # Cauchy IRLS weights + template-multiplicity normalization so clean cones dominate
        # and duplicate detections near one cone cannot hijack the rigid transform.
        inlier_dists = distances[inlier_mask]
        kernel_scale = max(0.5, 0.30 * cfg.tau_max)
        cauchy_weights = 1.0 / (1.0 + (inlier_dists / kernel_scale) ** 2)
        weights = cauchy_weights / tpl_counts[inv_idx]

        # Weighted Kabsch-Umeyama SVD from canonical template_cones -> slam_cones
        R_new, t_new = compute_transform_svd(src, tgt, weights=weights)

        d_trans = float(np.linalg.norm(t_new - t_cum))
        d_rot = float(np.linalg.norm(R_new - R_cum, ord="fro"))
        R_cum, t_cum = R_new, t_new

        # Re-evaluate correspondences at the updated pose
        transformed = apply_transform(template_cones, R_cum, t_cum)
        distances, tpl_indices = _nearest_template_matches(transformed, slam_cones)

        inlier_mask = distances < cfg.tau_max
        n_inliers = int(np.sum(inlier_mask))
        if n_inliers < cfg.min_inlier_count:
            break

        mean_error = float(np.mean(distances[inlier_mask]))
        if (
            (d_trans < cfg.convergence_threshold and d_rot < cfg.convergence_threshold)
            or abs(prev_error - mean_error) < cfg.convergence_threshold
        ):
            converged = True
            break
        prev_error = mean_error

    final_inlier_mask = distances < cfg.tau_max
    n_in = int(np.sum(final_inlier_mask))
    if n_in > 0:
        inlier_res = distances[final_inlier_mask]
        mean_res = float(np.mean(inlier_res))
        trimmed_res = _trimmed_mean(inlier_res, trim_frac=0.75, min_keep=min(cfg.min_inlier_count, n_in))
    else:
        mean_res = float("inf")
        trimmed_res = float("inf")

    return ICPResult(
        R=R_cum, t=t_cum,
        converged=converged,
        iterations=iterations_run,
        mean_residual=mean_res,
        num_inliers=n_in,
        inlier_ratio=n_in / max(len(slam_cones), 1),
        residuals=distances,
        trimmed_residual=trimmed_res,
    )


# ---------------------------------------------------------------------------
# Combined: Stage A → Stage B
# ---------------------------------------------------------------------------

@dataclass
class ICPResult:
    """Result of the registration."""
    R: np.ndarray
    t: np.ndarray
    converged: bool
    iterations: int
    mean_residual: float
    num_inliers: int
    inlier_ratio: float
    residuals: np.ndarray
    trimmed_residual: Optional[float] = None

    @property
    def is_valid(self) -> bool:
        return self.converged and self.num_inliers >= 6

    def transform_angle(self) -> float:
        return float(np.arctan2(self.R[1, 0], self.R[0, 0]))


def run_registration(
    template_cones: np.ndarray,
    slam_cones: np.ndarray,
    reference_centres: np.ndarray,
    vehicle_position: np.ndarray,
    vehicle_heading: float,
    cfg: ICPConfig | None = None,
    refine: bool = True,
    initial_R: Optional[np.ndarray] = None,
    initial_t: Optional[np.ndarray] = None,
) -> ICPResult:
    """
    Pure 2D ICP registration from coarse seed T0 (no RANSAC thread).
    Uses coarse-to-fine outlier gating (6m -> 3m -> tau_max) across a small set
    of longitudinal entry offsets (plus centroid alignment for full maps) so
    pure ICP escapes local minima when the car spawns offset from (-entry_length, 0).

    Parameters
    ----------
    template_cones : (M, 2) canonical cone positions.
    slam_cones : (N, 2) live detected cone positions.
    reference_centres : (2, 2) kept for API compatibility (unused in pure ICP).
    vehicle_position : (2,) initial/anchor SLAM position at skidpad entry.
    vehicle_heading : float, initial/anchor heading (rad).
    cfg : ICPConfig
    refine : bool, kept for API compatibility (ICP always runs).
    initial_R, initial_t : optional precomputed coarse seed (overrides T0).
    """
    if cfg is None:
        cfg = ICPConfig()

    clean_cones = filter_slam_cones(slam_cones)

    R0, t0 = compute_coarse_seed(
        vehicle_position, vehicle_heading, entry_length=cfg.entry_length
    )

    seeds = []
    if initial_R is not None and initial_t is not None:
        seeds.append((initial_R.copy(), initial_t.copy()))
    seeds.append((R0.copy(), t0.copy()))
    for dx in (-3.0, 3.0, -6.0, 6.0, -10.0, 10.0):
        seeds.append((R0.copy(), t0 - R0 @ np.array([dx, 0.0])))
    if len(clean_cones) >= 25:
        t_centroid = clean_cones.mean(axis=0) - R0 @ template_cones.mean(axis=0)
        seeds.append((R0.copy(), t_centroid))

    stage1_cfg = ICPConfig(
        entry_length=cfg.entry_length,
        max_iterations=15,
        convergence_threshold=cfg.convergence_threshold,
        tau_max=max(6.0, cfg.tau_max),
        min_inlier_count=cfg.min_inlier_count,
        min_inlier_ratio=cfg.min_inlier_ratio,
        residual_threshold=cfg.residual_threshold,
    )
    stage2_cfg = ICPConfig(
        entry_length=cfg.entry_length,
        max_iterations=15,
        convergence_threshold=cfg.convergence_threshold,
        tau_max=max(3.0, cfg.tau_max),
        min_inlier_count=cfg.min_inlier_count,
        min_inlier_ratio=cfg.min_inlier_ratio,
        residual_threshold=cfg.residual_threshold,
    )

    best: Optional[ICPResult] = None
    for R_seed, t_seed in seeds:
        res = refine_with_icp(template_cones, clean_cones, R_seed, t_seed, stage1_cfg)
        res = refine_with_icp(template_cones, clean_cones, res.R, res.t, stage2_cfg)
        res = refine_with_icp(template_cones, clean_cones, res.R, res.t, cfg)

        score = (int(validate_icp_result(res, cfg)), res.num_inliers, -res.mean_residual)
        if best is None or score > (int(validate_icp_result(best, cfg)), best.num_inliers, -best.mean_residual):
            best = res
        if validate_icp_result(best, cfg) and best.mean_residual < 0.25 and best.inlier_ratio >= 0.8:
            break

    assert best is not None
    return best


# ---------------------------------------------------------------------------
# Quality gate (Phase 3)
# ---------------------------------------------------------------------------

def validate_icp_result(result: ICPResult, cfg: ICPConfig | None = None) -> bool:
    if cfg is None:
        cfg = ICPConfig()
    if not result.converged:
        return False
    if result.num_inliers < cfg.min_inlier_count:
        return False
    if result.inlier_ratio < cfg.min_inlier_ratio:
        return False
    core_residual = result.mean_residual if result.trimmed_residual is None else result.trimmed_residual
    # Accept if either:
    #   1) Strict mean residual <= residual_threshold
    #   2) Tight core (75% trimmed <= 0.45 m) tolerating <= 25% ghost/outlier tails (mean <= 0.85 m)
    #   3) High-coverage uniform noise (>= 75% inliers, >= 16 cones, core <= 0.61 m, mean <= 0.84 m)
    if result.mean_residual > cfg.residual_threshold:
        ghost_ok = (
            core_residual <= min(0.45, cfg.residual_threshold)
            and result.mean_residual <= max(0.85, cfg.residual_threshold)
        )
        dense_noise_ok = (
            result.inlier_ratio >= 0.75
            and result.num_inliers >= max(16, cfg.min_inlier_count)
            and core_residual <= min(0.61, cfg.residual_threshold)
            and result.mean_residual <= max(0.84, cfg.residual_threshold)
        )
        if not (ghost_ok or dense_noise_ok):
            return False
    det = np.linalg.det(result.R)
    if det < 0.5:
        return False
    return True


def compute_coarse_seed(
    vehicle_position: np.ndarray,
    vehicle_heading: float,
    entry_length: float = 15.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute initial rigid transform T0 = (R0, t0) mapping template -> SLAM
    assuming the vehicle starts at (-entry_length, 0) in template coordinates.
    """
    R0 = rotation_matrix_2d(vehicle_heading)
    start_in_template = np.array([-entry_length, 0.0], dtype=float)
    t0 = vehicle_position - R0 @ start_in_template
    return R0, t0


# ---------------------------------------------------------------------------
# CLI self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from skidpad_template import generate_cone_map, SkidpadConfig

    skid_cfg = SkidpadConfig()
    cones = generate_cone_map(skid_cfg)

    # Simulate: rotate + translate + noise
    true_angle = np.deg2rad(15.0)
    true_shift = np.array([5.0, -3.0])
    noise_std = 0.05

    R_true = rotation_matrix_2d(true_angle)
    rng = np.random.default_rng(42)

    slam_all = apply_transform(cones["all"], R_true, true_shift)
    slam_all += rng.normal(0, noise_std, slam_all.shape)

    ref_centres = np.array([skid_cfg.right_center, skid_cfg.left_center])

    # Simulate vehicle at the transformed start position with slight pose error
    vehicle_pos = R_true @ np.array([-skid_cfg.entry_length, 0.0]) + true_shift + np.array([0.4, -0.3])
    vehicle_heading = true_angle + np.deg2rad(3.0)

    icp_cfg = ICPConfig(entry_length=skid_cfg.entry_length, tau_max=2.0)

    print("Running pure ICP registration...")
    result = run_registration(
        template_cones=cones["all"],
        slam_cones=slam_all,
        reference_centres=ref_centres,
        vehicle_position=vehicle_pos,
        vehicle_heading=vehicle_heading,
        cfg=icp_cfg,
    )

    print(f"Converged:        {result.converged}")
    print(f"Iterations:       {result.iterations}")
    print(f"Mean residual:    {result.mean_residual:.4f} m")
    print(f"Inliers:          {result.num_inliers} / {len(cones['all'])}")
    print(f"Recovered angle:  {np.rad2deg(result.transform_angle()):.2f}° (true: {np.rad2deg(true_angle):.2f}°)")
    print(f"Recovered shift:  {result.t} (true: {true_shift})")
    print(f"Valid:            {validate_icp_result(result, icp_cfg)}")
