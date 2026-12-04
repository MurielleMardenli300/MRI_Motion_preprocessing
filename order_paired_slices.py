"""
Step 1 - chronological table for dynamic 2-D MRI series. Two layouts:

A) "navigator": 2-D sagittal bSSFP slices sweeping N positions, each slot with
   an interleaved 2-D navigator frame (two TriggerTime groups).
B) "planes": a few FIXED planes imaged in alternation, without navigator
   (e.g. interleaved sagittal + coronal bSSFP crossing mid-liver). Every image
   has its own acquisition time.

python order_slices.py --mri_dir "/path/to/series" --out slots.csv            # auto-detect
python order_slices.py --mri_dir "/path/to/series" --out slots.csv --mode planes

Many patients at once (<root>/<patient>/study/bTFE_2Dnav*/):
python order_slices.py --root "/path/to/main_folder" --out_dir "/path/to/ordered"
    -> /path/to/ordered/<patient>/<series>_slots.csv (+ _images.csv, .json)
       /path/to/ordered/batch_summary.csv  (one line per series: ok / error)
    --study_dir study  --series_pattern "bTFE_2Dnav*"  are the defaults

Layout A (navigator), worked out from the files themselves
  1. sweeps   : distinct AcquisitionTime values (start of each sweep)
  2. positions: distinct SliceLocation values, indexed in space (0..N-1)
  3. slots    : (sweep, position) -> one image per TriggerTime group (2 groups)
  4. roles    : which TriggerTime group is the NAVIGATOR, from image content
  5. order    : within-sweep acquisition order giving the smoothest navigator
                breathing signal (use --reverse for the opposite direction)
  -> slots.csv + slots.json, input of reconstruct_4d.py

Layout B (fixed planes)
  1. planes   : images grouped by orientation (sagittal / coronal / axial, from
                ImageOrientationPatient) and position
  2. time     : every image is placed on one clock (AcquisitionTime); the file
                numbering is NOT the time order (it is plane by plane)
  3. slots    : for two planes, slot k = k-th image of the first plane + the
                image of the other plane nearest in time
  4. check    : head-feet motion of the anatomy in each plane over time; both
                planes see the same breathing, so their curves must agree
                (high correlation = correct time order and pairing)
  -> slots.csv (one row per slot), images.csv (every image in time order),
     slots.json. Two fixed planes do not cover a volume, so there is no 3-D
     reconstruction step for this layout: the result is a synchronised
     sagittal + coronal movie.
"""

from __future__ import annotations

import argparse
import csv
import fnmatch
import json
import os
import traceback
from collections import defaultdict

import numpy as np

from utils import (
    acquisition_orders,
    block_downsample,
    dicom_time_to_s,
    diaphragm_state,
    far_position_ncc,
    navigator_is_fixed,
    fixed_navigator_state,
    remove_position_effect,
    lag1_autocorr,
    read_folder,
    position_dependence,
    same_vs_cross_position_ncc,
    shift_navigator_state,
    vertical_shift,
    zflat,
)


# =============================================================================
# Layout detection
# =============================================================================
PLANE_NAMES = {0: "sagittal", 1: "coronal", 2: "axial"}


def plane_label(iop) -> str:
    """Orientation from ImageOrientationPatient: the axis the normal points along."""
    iop = np.asarray(iop, dtype=float)
    normal = np.cross(iop[:3], iop[3:])
    return PLANE_NAMES[int(np.argmax(np.abs(normal)))]


def plane_key(r) -> tuple:
    return plane_label(r["iop"]), round(float(r["slice_location"]), 1)


def detect_mode(records: dict) -> str:
    """'planes' when there are only a few fixed planes and (almost) every image
    has its own acquisition time; otherwise the navigator sweep layout."""
    n = len(records)
    groups = {plane_key(r) for r in records.values()}
    n_times = len({r["acq_time"] for r in records.values()})
    if len(groups) <= 4 and n_times > 0.5 * n:
        return "planes"
    return "navigator"


# =============================================================================
# Layout A: navigator sweep (unchanged)
# =============================================================================
def build_slots(records: dict[int, dict]):
    """Group images into (sweep, position) slots; validate the layout."""
    triggers = sorted({r["trigger"] for r in records.values()})
    if len(triggers) != 2:
        raise SystemExit(f"Expected 2 TriggerTime values (navigator + data), found {triggers}. "
                         "If this is a fixed-plane series without navigator, use --mode planes.")

    sweeps = sorted({r["acq_time"] for r in records.values()}, key=dicom_time_to_s)
    sweep_idx = {t: i for i, t in enumerate(sweeps)}

    # Spatial position index, numbered in the direction of the instance numbering.
    first_seen = list(dict.fromkeys(records[n]["slice_location"] for n in sorted(records)))
    locs = sorted(first_seen)
    if first_seen[0] == locs[-1]:
        locs = locs[::-1]
    pos_idx = {loc: i for i, loc in enumerate(locs)}

    slots = defaultdict(dict)
    for n in sorted(records):
        r = records[n]
        key = (sweep_idx[r["acq_time"]], pos_idx[r["slice_location"]])
        if r["trigger"] in slots[key]:
            raise SystemExit(f"Two images with trigger {r['trigger']} in sweep/position {key}: "
                             f"{slots[key][r['trigger']]['file']} and {r['file']}.")
        slots[key][r["trigger"]] = r
    missing = [k for k, v in slots.items() if len(v) != 2]
    if missing:
        raise SystemExit(f"{len(missing)} slots do not have both images, e.g. {missing[:5]}.")
    expected = len(sweeps) * len(locs)
    if len(slots) != expected:
        print(f"WARNING: {len(slots)} slots found, {expected} expected "
              f"({len(sweeps)} sweeps x {len(locs)} positions).")
    return slots, triggers, sweeps, locs


def detect_roles(slots, triggers, factor: int):
    """Navigator = trigger group whose main variation is NOT the slice position."""
    keys = sorted(slots)
    positions = np.array([k[1] for k in keys])
    stats = {}
    for trig in triggers:
        x = zflat(np.stack([slots[k][trig]["img"] for k in keys]), factor)
        same, cross = same_vs_cross_position_ncc(x, positions)
        same2, far = far_position_ncc(x, positions)
        stats[trig] = {"position_dependence": position_dependence(x, positions),
                       "ncc_same_position": same, "ncc_cross_position": cross,
                       "ncc_far_position": far, "far_vs_same_drop": same2 - far}
    # navigator = the group that changes least between distant positions (a fixed
    # plane); PCA position dependence can be fooled by navigator contrast changes
    nav = min(triggers, key=lambda t: stats[t]["far_vs_same_drop"])
    return nav, stats


def order_test(slots, nav_trigger, n_sweeps, n_pos, fixed: bool, factor: int):
    """Smoothness of the navigator state under each candidate order."""
    keys = sorted(slots)
    positions = np.array([k[1] for k in keys])
    navs = np.stack([slots[k][nav_trigger]["img"] for k in keys])
    if fixed:
        # PCA state with each position's mean removed: otherwise a navigator whose
        # contrast follows the data position makes "sequential" look smoothest
        state = fixed_navigator_state(navs, factor, 1, positions=positions)[0][:, 0]
    else:
        state, unreliable = shift_navigator_state(navs, positions, factor, 24, 0.5)
        if len(unreliable) > n_pos / 2:              # no usable motion: fall back to the PCA state
            print(f"  head-feet shift visible at only {n_pos - len(unreliable)}/{n_pos} positions "
                  "-> order test uses the position-corrected PCA state instead")
            state = fixed_navigator_state(navs, factor, 1, positions=positions)[0][:, 0]
    lookup = {k: state[i] for i, k in enumerate(keys)}
    scores = {}
    for name, order in acquisition_orders(n_pos).items():
        series = np.array([lookup.get((s, p), np.nan) for s in range(n_sweeps) for p in order])
        scores[name] = lag1_autocorr(series)
    return scores


def run_navigator(records, args):
    slots, triggers, sweeps, locs = build_slots(records)
    n_sweeps, n_pos = len(sweeps), len(locs)

    starts = [dicom_time_to_s(t) for t in sweeps]
    sweep_dur = float(np.median(np.diff(starts))) if n_sweeps > 1 else 0.0
    slot_dur = sweep_dur / n_pos
    print(f"{n_sweeps} sweeps x {n_pos} positions | sweep {sweep_dur:.2f} s | slot {slot_dur:.3f} s | "
          f"triggers {triggers} ms")
    gaps = np.abs(np.diff(locs))
    print(f"slice spacing {np.median(gaps):.2f} mm, from {locs[0]} to {locs[-1]}")

    nav, stats = detect_roles(slots, triggers, args.downsample)
    for trig in triggers:
        s = stats[trig]
        print(f"trigger {trig:g} ms: position dependence {s['position_dependence']:.2f} "
              f"(0 = fixed plane, 1 = follows the sweep) | NCC same position "
              f"{s['ncc_same_position']:.3f}, different positions {s['ncc_cross_position']:.3f}, "
              f"far apart {s['ncc_far_position']:.3f}")
    if args.nav_trigger is not None:
        nav = float(args.nav_trigger)
        print(f"navigator forced to trigger {nav:g} ms")
    else:
        print(f"navigator detected: trigger {nav:g} ms")
    data = [t for t in triggers if t != nav][0]
    fixed = navigator_is_fixed(stats, nav, data) if args.fixed_threshold is None else \
        stats[nav]["position_dependence"] <= args.fixed_threshold
    print("navigator at a FIXED plane: " + ("yes -> PCA state" if fixed else
          "NO (it changes with position) -> per-position head-feet shift state"))
    if not fixed and args.nav_trigger is None:
        print("  (both groups follow the sweep, so which one is the navigator cannot be told "
              "from content; force it with --nav_trigger if you know)")

    scores = order_test(slots, nav, n_sweeps, n_pos, fixed, args.downsample)
    print("acquisition order test (lag-1 autocorrelation of the navigator state):")
    for name, v in scores.items():
        print(f"  {name:24s} {v:+.2f}")
    order_name = max(scores, key=lambda k: np.nan_to_num(scores[k], nan=-9)) \
        if args.order == "auto" else args.order
    order = acquisition_orders(n_pos)[order_name]
    if args.reverse:
        order = [n_pos - 1 - p for p in order]
    print(f"using order: {order_name}{' (reversed)' if args.reverse else ''}")
    acq_rank = {p: i for i, p in enumerate(order)}

    t0 = starts[0]
    rows = []
    for (sweep, pos), images in slots.items():
        rank = acq_rank[pos]
        slot_idx = sweep * n_pos + rank
        slot_start = starts[sweep] - t0 + rank * slot_dur
        n_img, d_img = images[nav], images[data]
        rows.append({
            "slot_idx": slot_idx,
            "sweep": sweep,
            "acq_rank": rank,
            "position": pos,
            "slice_location": locs[pos],
            "slot_start_s": round(slot_start, 3),
            "nav_file": n_img["file"],
            "nav_time_s": round(slot_start + nav / 1000.0, 3),
            "data_file": d_img["file"],
            "data_time_s": round(slot_start + data / 1000.0, 3),
        })
    rows.sort(key=lambda r: r["slot_idx"])
    summary = {
        "mode": "navigator",
        "n_sweeps": n_sweeps, "n_positions": n_pos,
        "sweep_duration_s": sweep_dur, "slot_duration_s": slot_dur,
        "nav_trigger_ms": nav, "data_trigger_ms": data,
        "navigator_fixed": bool(fixed), "role_stats": {str(k): v for k, v in stats.items()},
        "order": order_name, "reversed": bool(args.reverse), "order_scores": scores,
    }
    return rows, summary, None


# =============================================================================
# Layout B: fixed planes (e.g. interleaved sagittal + coronal)
# =============================================================================
def superior_shift_mm(imgs: np.ndarray, iop, pixel_spacing, factor: int, max_shift_px: int):
    """Head-feet motion of the moving anatomy in one fixed plane over time.

    Each image is compared with the plane's median image (weighted towards
    pixels that change over time: liver / diaphragm). Returned in mm towards
    the HEAD (positive = exhale side), using the image's column direction.
    """
    iop = np.asarray(iop, dtype=float)
    col_dir = iop[3:]                                   # patient direction of increasing row
    small = np.stack([block_downsample(i, factor) for i in imgs])
    ref = np.median(small, axis=0)
    weight = small.std(axis=0)
    weight = weight / (weight.max() + 1e-8)
    max_shift = max(1, int(round(max_shift_px / factor)))
    shifts_px = np.array([vertical_shift(s, ref, weight, max_shift) for s in small]) * factor
    # content moved +1 row = moved by col_dir * row spacing; LPS z points to the head
    return shifts_px * float(pixel_spacing[0]) * float(col_dir[2])


def run_planes(records, args):
    times = {n: dicom_time_to_s(r["acq_time"]) for n, r in records.items()}
    groups = defaultdict(list)
    for n, r in records.items():
        groups[plane_key(r)].append(n)
    if len(groups) < 1:
        raise SystemExit("No images.")

    planes = []
    for key, nums in groups.items():
        nums.sort(key=lambda n: times[n])
        t = np.array([times[n] for n in nums])
        planes.append({"key": key, "label": key[0], "location": key[1], "nums": nums, "t": t})
    planes.sort(key=lambda p: p["t"][0])               # first-acquired plane first
    t0 = min(p["t"][0] for p in planes)

    # unique column names even if two planes share an orientation
    seen = defaultdict(int)
    for p in planes:
        seen[p["label"]] += 1
        p["name"] = p["label"] if seen[p["label"]] == 1 else f"{p['label']}{seen[p['label']]}"

    print(f"layout: {len(planes)} fixed plane(s), no navigator")
    for p in planes:
        dt = np.diff(p["t"])
        r0 = records[p["nums"][0]]
        print(f"  {p['name']:10s} location {p['location']:8.2f} mm | {len(p['nums'])} images | "
              f"every {np.median(dt):.3f} s | {p['t'][-1] - p['t'][0]:.1f} s | "
              f"files {r0['file']} ... {records[p['nums'][-1]]['file']}")
        if (dt <= 0).any():
            print(f"    WARNING: {(dt <= 0).sum()} repeated/non-increasing acquisition times")
    all_t = np.sort(np.concatenate([p["t"] for p in planes]))
    print(f"all planes together: one image every {np.median(np.diff(all_t)):.3f} s")

    # ---- breathing check per plane ------------------------------------------------
    for p in planes:
        r0 = records[p["nums"][0]]
        imgs = np.stack([records[n]["img"] for n in p["nums"]])
        p["sup_mm"] = superior_shift_mm(imgs, r0["iop"], r0["pixel_spacing"],
                                        args.downsample, args.max_shift_px)
        in_file_order = np.array([p["sup_mm"][p["nums"].index(n)] for n in sorted(p["nums"])])
        print(f"  {p['name']:10s} head-feet motion: range {np.ptp(p['sup_mm']):.1f} mm | "
              f"smoothness (lag-1 autocorr) in time order {lag1_autocorr(p['sup_mm']):+.2f}, "
              f"in file order {lag1_autocorr(in_file_order):+.2f}")

    # ---- slots: first plane drives, other planes paired by nearest time -------------
    lead = planes[0]
    interval = float(np.median(np.diff(lead["t"])))

    def partner_index(p, k):
        """Image of plane p belonging to slot k of the lead plane: the k-th one
        when the planes alternate one-for-one (same count, offset < one
        interval), otherwise the first image at or after the lead time."""
        if len(p["t"]) == len(lead["t"]) and \
                np.median(np.abs(p["t"] - lead["t"])) < interval:
            return k
        j = int(np.searchsorted(p["t"], lead["t"][k] - 1e-6))
        return min(j, len(p["t"]) - 1)

    rows = []
    for k in range(len(lead["nums"])):
        row = {"slot_idx": k, "time_s": round(float(lead["t"][k] - t0), 3)}
        for p in planes:
            j = partner_index(p, k)
            row[f"{p['name']}_file"] = records[p["nums"][j]]["file"]
            row[f"{p['name']}_time_s"] = round(float(p["t"][j] - t0), 3)
            row[f"{p['name']}_superior_mm"] = round(float(p["sup_mm"][j]), 3)
        rows.append(row)

    summary = {
        "mode": "planes",
        "planes": [{"name": p["name"], "orientation": p["label"], "slice_location": p["location"],
                    "n_images": len(p["nums"]), "interval_s": float(np.median(np.diff(p["t"]))),
                    "first_time_s": float(p["t"][0] - t0)} for p in planes],
        "slot_duration_s": float(np.median(np.diff(lead["t"]))),
        "n_slots": len(rows),
    }
    if len(planes) >= 2:
        a, b = planes[0], planes[1]
        b_on_a = np.interp(a["t"], b["t"], b["sup_mm"])
        corr = float(np.corrcoef(a["sup_mm"], b_on_a)[0, 1])
        gaps = np.array([abs(r[f"{b['name']}_time_s"] - r[f"{a['name']}_time_s"]) for r in rows])
        print(f"pairing {a['name']} -> {b['name']}: time gap median {np.median(gaps):.3f} s, "
              f"max {gaps.max():.3f} s")
        print(f"breathing agreement between planes: correlation {corr:+.2f} "
              f"(near +1 expected: both see the same head-feet motion)")
        if corr < 0.5:
            print("WARNING: the two planes do not show the same breathing; check the time "
                  "stamps, or whether the planes cut moving anatomy (liver / diaphragm).")
        summary.update({"pair_gap_median_s": float(np.median(gaps)),
                        "pair_gap_max_s": float(gaps.max()),
                        "breathing_correlation": corr})

    images = []
    for p in planes:
        for k, n in enumerate(p["nums"]):
            images.append({"time_s": round(float(p["t"][k] - t0), 3), "plane": p["name"],
                           "file": records[n]["file"], "instance": n,
                           "superior_mm": round(float(p["sup_mm"][k]), 3)})
    images.sort(key=lambda r: r["time_s"])
    for i, r in enumerate(images):
        r["chrono_idx"] = i
    return rows, summary, images


# =============================================================================
# Main
# =============================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mri_dir", default=None, help="One series folder")
    ap.add_argument("--out", default="slots.csv", help="Output CSV for --mri_dir")
    ap.add_argument("--root", default=None,
                    help="Main folder: process every <root>/<patient>/<study_dir>/<series_pattern>")
    ap.add_argument("--study_dir", default="study", help="Sub-folder of each patient holding the series")
    ap.add_argument("--series_pattern", default="bTFE_2Dnav*", help="Series folder names to process")
    ap.add_argument("--out_dir", default=None,
                    help="With --root: where results go (default: <root>_ordered next to the main folder)")
    ap.add_argument("--mode", choices=["auto", "navigator", "planes"], default="auto")
    ap.add_argument("--nav_trigger", type=float, default=None,
                    help="navigator layout: force the navigator TriggerTime")
    ap.add_argument("--order", default="auto",
                    choices=["auto", *acquisition_orders(3).keys()],
                    help="navigator layout: within-sweep acquisition order")
    ap.add_argument("--reverse", action="store_true",
                    help="navigator layout: positions swept in the opposite direction")
    ap.add_argument("--fixed_threshold", type=float, default=None,
                    help="navigator layout: old rule, navigator fixed if its PCA position dependence "
                         "is below this (default: compare images far apart, see navigator_is_fixed)")
    ap.add_argument("--downsample", type=int, default=4)
    ap.add_argument("--max_shift_px", type=int, default=24,
                    help="planes layout: largest head-feet motion searched (pixels)")
    args = ap.parse_args()

    if bool(args.mri_dir) == bool(args.root):
        ap.error("give either --mri_dir (one series) or --root (all patients)")
    if args.mri_dir:
        process_series(args.mri_dir, args.out, args)
    else:
        run_batch(args)


def find_series(root, study_dir, pattern):
    """[(patient, series folder)] for <root>/<patient>/<study_dir>/<pattern>."""
    out = []
    for patient in sorted(os.listdir(root)):
        study = os.path.join(root, patient, study_dir)
        if not os.path.isdir(study):
            continue
        for name in sorted(os.listdir(study)):
            path = os.path.join(study, name)
            if os.path.isdir(path) and fnmatch.fnmatch(name, pattern):
                out.append((patient, path))
    return out


def run_batch(args):
    series = find_series(args.root, args.study_dir, args.series_pattern)
    if not series:
        raise SystemExit(f"No {args.study_dir}/{args.series_pattern} folders under {args.root}")
    out_dir = args.out_dir or os.path.normpath(args.root) + "_ordered"
    patients = sorted({p for p, _ in series})
    print(f"{len(series)} series in {len(patients)} patients -> {out_dir}")

    log = []
    for k, (patient, path) in enumerate(series, 1):
        name = os.path.basename(os.path.normpath(path))
        print(f"\n=== [{k}/{len(series)}] {patient} / {name}")
        os.makedirs(os.path.join(out_dir, patient), exist_ok=True)
        out_csv = os.path.join(out_dir, patient, f"{name}_slots.csv")
        try:
            n_slots, mode = process_series(path, out_csv, args)
            log.append({"patient": patient, "series": name, "status": "ok", "mode": mode,
                        "n_slots": n_slots, "slots_csv": out_csv, "error": ""})
        except Exception as exc:                  # keep going with the other series
            print(f"FAILED: {type(exc).__name__}: {exc}")
            traceback.print_exc(limit=2)
            log.append({"patient": patient, "series": name, "status": "failed", "mode": "",
                        "n_slots": 0, "slots_csv": "", "error": f"{type(exc).__name__}: {exc}"})

    summary_csv = os.path.join(out_dir, "batch_summary.csv")
    with open(summary_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(log[0]))
        writer.writeheader()
        writer.writerows(log)
    n_ok = sum(r["status"] == "ok" for r in log)
    print(f"\n{n_ok}/{len(log)} series ordered; summary -> {summary_csv}")
    for r in log:
        if r["status"] != "ok":
            print(f"  failed: {r['patient']}/{r['series']}: {r['error']}")


def process_series(mri_dir, out, args):
    """Order one series folder; writes out (+ _images.csv, .json). Returns (n_slots, mode)."""
    records = read_folder(mri_dir, with_pixels=True)
    if not records:
        raise ValueError(f"no DICOM images found in {mri_dir}")
    print(f"{len(records)} images read")
    mode = detect_mode(records) if args.mode == "auto" else args.mode
    print(f"mode: {mode}{' (auto-detected)' if args.mode == 'auto' else ''}")

    if mode == "navigator":
        rows, summary, images = run_navigator(records, args)
    else:
        rows, summary, images = run_planes(records, args)

    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    base = out.rsplit(".", 1)[0]
    if images:
        with open(base + "_images.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["chrono_idx", "time_s", "plane", "file",
                                                   "instance", "superior_mm"])
            writer.writeheader()
            writer.writerows(images)
    with open(base + ".json", "w") as f:
        json.dump(summary, f, indent=2)
    extra = f", {base}_images.csv" if images else ""
    print(f"{len(rows)} slots -> {out}  (summary: {base}.json{extra})")
    return len(rows), mode


if __name__ == "__main__":
    main()