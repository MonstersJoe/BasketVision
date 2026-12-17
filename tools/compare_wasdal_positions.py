"""Compare two WAS-DAL track caches against the same pixel annotations."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


PROJECT = Path(__file__).resolve().parents[1]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def project(points, matrix):
    return cv2.perspectiveTransform(np.asarray(points, dtype=np.float64)[None], matrix)[0]


def image_to_court(frame):
    tracks = [t for t in frame["tr"] if t["vi"] and t.get("cm") is not None
              and all(v is not None for v in t["cm"])]
    if len(tracks) < 4:
        return None
    pixels = np.asarray([t["fp"] for t in tracks])
    ground = np.asarray([t["cm"] for t in tracks])
    matrix, _ = cv2.findHomography(pixels, ground, 0)
    if matrix is None or np.max(np.linalg.norm(project(pixels, matrix) - ground, axis=1)) > 0.02:
        return None
    return matrix


def overlap(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    area = (max(0.0, min(ax + aw, bx + bw) - max(ax, bx)) *
            max(0.0, min(ay + ah, by + bh) - max(ay, by)))
    union = aw * ah + bw * bh - area
    return area / union if union > 0.0 else 0.0


def corresponding_player(frame, reference_box):
    tracks = [t for t in frame["tr"] if t["on"] and t["vi"]]
    best = max(tracks, key=lambda t: overlap(t["box"], reference_box), default=None)
    return best if best is not None and overlap(best["box"], reference_box) >= 0.45 else None


def describe(values):
    if not values:
        return "n/a"
    median, p90 = np.percentile(values, [50, 90])
    return f"median {median:.3f} m, P90 {p90:.3f} m"


def line_error(point, line, spec):
    if line == "mid":
        return abs(point[0] - spec["length"] / 2)
    r = spec["rimToBaseline"]
    hoop_y = spec["width"] / 2
    return min(abs(np.linalg.norm(point - (x, hoop_y)) - spec["threeRadius"])
               for x in (r, spec["length"] - r))


def metric_location(track):
    return (not track["oc"] and track["cm"] is not None and
            all(v is not None for v in track["cm"]))


def report_coverage(title, frames):
    visible = [t for row in frames for t in row["tr"] if t["on"] and t["vi"]]
    trusted = sum(f["cal"][0] and f["cal"][1] for f in frames)
    usable = sum(metric_location(t) for t in visible)
    estimates = sum(metric_location(t) and t.get("pe", False) for t in visible)
    metrics = sum(f["mA"]["ok"] and f["mB"]["ok"] for f in frames)
    print(f"{title}: {trusted}/{len(frames)} calibrated frames, "
          f"{len(visible) / len(frames):.2f} visible on-court players per frame, "
          f"{usable}/{len(visible)} metric-eligible locations ({estimates} marked estimates), "
          f"{metrics}/{len(frames)} valid two-team metrics")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    options = parser.parse_args()
    spec = read_json(PROJECT / "bin/data/courts/nba.json")
    reference = read_json(PROJECT / "data/eval/wasdal_position_reference.json")
    before = {f["i"]: f for f in read_json(options.before)["tracks"]}
    after = {f["i"]: f for f in read_json(options.after)["tracks"]}
    sample_frames = {r["frame"] for r in reference["court"] + reference["feet"]}
    paired_frames = sorted(before.keys() & after.keys())
    if not paired_frames:
        parser.error("the two caches contain no matching frame numbers")
    matrices_before = {i: image_to_court(before[i]) for i in sample_frames if i in before}
    matrices_after = {i: image_to_court(after[i]) for i in sample_frames if i in after}
    report_coverage("Before", [before[i] for i in paired_frames])
    report_coverage("After", [after[i] for i in paired_frames])

    line_before, line_after = [], []
    for row in reference["court"]:
        i, line, px = row["frame"], row["line"], row["pixel"]
        H0, H1 = matrices_before.get(i), matrices_after.get(i)
        if H0 is None or H1 is None:
            print(f"Line frame {i} {line} {px}: no paired projection")
            continue
        errors = [line_error(project([px], H)[0], line, spec) for H in (H0, H1)]
        line_before.append(errors[0])
        line_after.append(errors[1])
        print(f"Line frame {i} {line} {px}: {errors[0]:.3f} -> {errors[1]:.3f} m")
    print(f"Paired court references: {len(line_before)}/{len(reference['court'])}")
    print(f"  {describe(line_before)} -> {describe(line_after)}")

    feet_before, feet_after = [], []
    locators = 0
    for row in reference["feet"]:
        i = row["frame"]
        H = matrices_before.get(i)
        if H is None or i not in after:
            continue
        old = corresponding_player(before[i], row["box"])
        new = corresponding_player(after[i], row["box"])
        if old is None or new is None:
            continue
        target, old_pos, new_pos = project([row["pixel"], old["fp"], new["fp"]], H)
        e0 = np.linalg.norm(old_pos - target)
        e1 = np.linalg.norm(new_pos - target)
        feet_before.append(e0)
        feet_after.append(e1)
        locators += metric_location(new) and not new.get("pe", False)
    print(f"Paired foot references with fixed projection: {len(feet_before)}/{len(reference['feet'])}"
          f" ({locators} usable new foot locations)")
    print(f"  {describe(feet_before)} -> {describe(feet_after)}")


if __name__ == "__main__":
    main()
