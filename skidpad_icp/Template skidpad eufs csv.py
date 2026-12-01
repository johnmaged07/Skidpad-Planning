"""
Template skidpad eufs csv.py
============================
Loads cone positions from an eufs_sim skidpad CSV, attaches them to the
analytical centreline template, validates the alignment, and exports
the combined template for Stage 2 (ICP registration).

Usage
-----
  1. Set ``eufs_csv`` below to your local eufs_sim skidpad.csv path.
  2. Run:  python "Template skidpad eufs csv.py"
  3. Check the printed self_check results.
  4. Find the exported  eufs_skidpad_template_cones.csv  and
     eufs_skidpad_template_path.csv  in this directory.
"""

import sys
import csv
from pathlib import Path
import numpy as np

# ---------------------------------------------------------------------------
# Make sure the skidpad_icp package is importable regardless of CWD
# ---------------------------------------------------------------------------
_this_dir = Path(__file__).resolve().parent
_icp_dir  = _this_dir / "skidpad_icp"
if str(_icp_dir) not in sys.path:
    sys.path.insert(0, str(_icp_dir))

from skidpad_template import (
    BLUE, YELLOW, ORANGE_SMALL, ORANGE_BIG,
    build_template, self_check,
)

# ---------------------------------------------------------------------------
# eufs_sim tag → colour ID mapping
# ---------------------------------------------------------------------------
EUFS_TAG_TO_ID = {
    "blue":       BLUE,
    "yellow":     YELLOW,
    "orange":     ORANGE_SMALL,
    "big_orange": ORANGE_BIG,
}


def load_eufs_skidpad_cones(csv_path: str, center_on_crossing: bool = True) -> np.ndarray:
    """
    Loads an eufs_sim skidpad.csv (tag,x,y,...) into an (N, 3) array [x, y, colour_id].
    Automatically shifts the map so the figure-8 crossing point is at (0, 0).
    """
    cones = []
    with open(csv_path, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            tag = row["tag"].strip().lower()
            if tag not in EUFS_TAG_TO_ID:
                continue  # skips 'car_start', 'unknown', etc.
            cones.append([float(row["x"]), float(row["y"]), EUFS_TAG_TO_ID[tag]])

    cones = np.asarray(cones, dtype=float).reshape(-1, 3)

    if center_on_crossing and len(cones) > 0:
        # The mean of all blue + yellow circle cones approximates the figure-8
        # crossing point (works because both circles have equal cone counts).
        circle_mask = np.isin(cones[:, 2], (BLUE, YELLOW))
        if circle_mask.any():
            crossing_xy = cones[circle_mask, :2].mean(axis=0)
            cones[:, :2] -= crossing_xy

    return cones


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # ---------------------------------------------------------------
    # 1. Point this to your local eufs_sim skidpad.csv
    # ---------------------------------------------------------------
    eufs_csv = str(_this_dir / "eufs_tracks" / "csv" / "skidpad.csv")

    csv_path = Path(eufs_csv)
    if not csv_path.exists():
        print(f"[!] EUFS CSV not found at: {csv_path}")
        print("    Update the 'eufs_csv' variable in this script to your local path.")
        print()
        print("    Running self-check on the GENERATED (analytical) template instead…")
        print()

        # Fall back to the purely analytical template
        template = build_template()
        for k, v in self_check(template).items():
            print(f"  {k}: {v}")

        # Export anyway so Stage 2 has something to test with
        out_stem = str(_this_dir / "skidpad_icp" / "generated_skidpad_template")
        template.save_csv(out_stem)
        sys.exit(0)

    # ---------------------------------------------------------------
    # 2. Load EUFS cones and attach to the analytical centreline
    # ---------------------------------------------------------------
    print(f"Loading EUFS cones from: {csv_path}")
    eufs_cones = load_eufs_skidpad_cones(eufs_csv)
    print(f"  Loaded {len(eufs_cones)} cones")

    template = build_template().with_cones(eufs_cones)

    # ---------------------------------------------------------------
    # 3. Verify alignment between EUFS cones and expected geometry
    # ---------------------------------------------------------------
    print("\n--- Self-Check ---")
    for k, v in self_check(template).items():
        print(f"  {k}: {v}")

    # ---------------------------------------------------------------
    # 4. Export the final template for Stage 2 (ICP)
    # ---------------------------------------------------------------
    out_stem = str(_this_dir / "skidpad_icp" / "eufs_skidpad_template")
    print()
    template.save_csv(out_stem)
    print("\nDone. Use the exported CSVs as Stage 1 input to the ICP node.")
