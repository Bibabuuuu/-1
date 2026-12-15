"""Compare saved slow-layer proposals with manually annotated initial views."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from audit_layouts import HERE, TABLE_Z, ground, near_edge_distance, occupied, read, signed_gap


def compare(folder):
    labels = read(HERE / "layout_cases.json")
    req = read(folder / "request.json")
    target = ground(req["context"]["candidate_table_px"], TABLE_Z)
    results = []
    for case in labels["cases"]:
        run = read(folder / f"seed{case['seed']}.json")
        if run["seed"] != case["seed"] or run["source_sha256"] != case["sha256"]:
            raise ValueError("Mismatched source")
        plan = run["proposal"]
        hand = plan["contact_px"]
        obj = plan["first_target"]
        rim = np.array(case["rim"], float)
        delta = rim[[0, 3, 2, 1]] - np.array(plan["rim_near_left_clockwise"])
        gaps = {k: signed_gap(occupied(case[k], h), target)
                for k, h in labels["height_bounds_mm"].items()}
        reference = sorted(k for k, gap in gaps.items() if gap <= 0)
        row = dict(seed=case["seed"], reference=reference, predicted=plan["blockers"],
                   uncertain=plan["uncertain"], exact=sorted(plan["blockers"]) == reference
                   and not plan["uncertain"], max_rim_error_px=round(float(
                       np.linalg.norm(delta, axis=1).max()), 2),
                   target=obj, point=hand, arm=plan["first_arm"])
        if obj == "box_wall":
            row["to_near_edge_px"] = round(near_edge_distance(hand, rim), 2)
        elif obj in gaps:
            row["inside_margin_px"] = round(cv2.pointPolygonTest(
                np.array(case[obj], np.float32), tuple(hand), True), 2)
        results.append(row)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(json.dumps(compare(parser.parse_args().folder), indent=2))
