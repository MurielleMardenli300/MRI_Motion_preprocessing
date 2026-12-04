"""
Step 2 - navigator-based 4D reconstruction.

python reconstruct_4d.py --mri_dir "/path/to/all_1188_files" --slots slots.csv \
    --out_dir /path/to/recon --name paired_01

Many patients at once (same layout as order_paired_slices.py --root):
python reconstruct_4d.py --root /path/to/main_folder --ordered_dir /path/to/ordered \
    --out_dir /path/to/recon
    DICOMs : <root>/<patient>/study/<series>/
    CSVs   : <ordered_dir>/<patient>/<series>_slots.csv (+ .json), default <root>_ordered
    output : <out_dir>/<patient>/<series>/native/... , default <root>_4d
    --output bins : instead of a volume every slot, one volume per breathing-phase
    bin of an average cycle (--n_bins, default 6), built from real slices only,
    each used exactly once -> <out>/<series>/bins/bin_XX.nii.gz + bins_4d.nii.gz
    Series listed as failed in <ordered_dir>/batch_summary.csv, and "planes"
    series (no navigator), are skipped. <out_dir>/recon_summary.csv lists them all.

For every slot t (one per ~450 ms) the scanner measured ONE data slice, at
position p_t. The volume for time t is completed with, at every other
position, the data slice (from another sweep) whose navigator shows the
closest breathing state, preferring the same breathing direction
(inhale vs exhale).

Breathing state (from slots.json, override with --state):
  fixed : navigator at one fixed plane -> PCA of the navigator images
  shift : navigator changes with position -> head-feet shift of each
          navigator vs the median image at its own position, z-scored per
          position, smoothed in time

Outputs (in <out_dir>/<name>/)
  native/frame_XXXX.nii.gz  full resolution, exact scanner geometry and raw
                            intensities -> opens correctly in 3D Slicer in all
                            three planes
  train/t_<n>.nii.gz        (only with --train_size) resized + [0,1]-normalised
                            copies for the training pipeline; check axis order
                            and flips against one Nav_dataset volume
  reconstruction_log.csv, breathing_state.npy, breathing_state.png
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import traceback

import numpy as np

try:                                    # helpers saved as utils.py (mri4d_v2)
    from utils import (
        dominant_period,
        fill_nan_in_time,
        diaphragm_state,
        fixed_navigator_state,
        navigator_is_fixed,
        remove_position_effect,
        lag1_autocorr,
        read_dicom,
        shift_navigator_state,
        smooth,
        zflat,
    )
except ImportError:                     # or as mri4d_common.py (first version)
    from mri4d_common import (
        dominant_period,
        fill_nan_in_time,
        diaphragm_state,
        fixed_navigator_state,
        navigator_is_fixed,
        remove_position_effect,
        lag1_autocorr,
        read_dicom,
        shift_navigator_state,
        smooth,
        zflat,
    )


# =============================================================================
# Core steps (no file I/O, testable)
# =============================================================================
def compute_state(navs, positions, method, n_pcs, factor, max_shift_px, min_std_px, smooth_k,
                  pixel_mm=1.0, correct_positions=True):
    if method == "diaphragm":
        shift, pos_frac = diaphragm_state(navs, positions, factor=max(1, factor // 2),
                                          max_shift_px=max_shift_px, correct_positions=correct_positions)
        state = smooth(shift, smooth_k)[:, None]
        amp = (np.percentile(shift, 95) - np.percentile(shift, 5)) * pixel_mm
        info = (f"navigator head-feet shift: 5-95% range {amp:.1f} mm | share of it explained by the "
                f"data slice position {pos_frac:.2f}"
                + (" (removed)" if correct_positions else "")
                + (" -- HIGH: navigator contrast depends on the data position" if pos_frac > 0.2 else ""))
        return state, info
    if method == "fixed":
        raw_pc1 = fixed_navigator_state(navs, factor, 1)[0][:, 0]
        frac = remove_position_effect(raw_pc1, positions)[1]          # how much PC1 followed position
        state, explained = fixed_navigator_state(navs, factor, n_pcs,
                                                 positions=positions if correct_positions else None)
        info = (f"navigator PCA{' (each position mean image removed)' if correct_positions else ''}, "
                f"explained variance {np.round(explained, 3).tolist()} | without that correction "
                f"{frac:.2f} of PC1 would follow the data slice position")
        if smooth_k > 1:
            state = np.stack([smooth(state[:, i], smooth_k) for i in range(state.shape[1])], 1)
        return state, info
    raw, unreliable = shift_navigator_state(navs, positions, factor, max_shift_px, min_std_px)
    n_pos = len(np.unique(positions))
    if len(unreliable) > n_pos / 2:
        # too few positions with measurable motion: a constant state would copy the
        # same sweep into every frame -> use the position-corrected PCA state
        state, info = compute_state(navs, positions, "fixed", n_pcs, factor, max_shift_px, min_std_px,
                                    1, pixel_mm, correct_positions)
        return state, (f"head-feet shift visible at only {n_pos - len(unreliable)}/{n_pos} positions "
                       f"-> fell back to {info}")
    state = smooth(fill_nan_in_time(raw), smooth_k)[:, None]
    info = (f"head-feet shift, {n_pos - len(unreliable)}/{n_pos} positions with visible motion"
            + (f" (none at {unreliable})" if unreliable else ""))
    return state, info


def breathing_direction(state1d: np.ndarray) -> np.ndarray:
    return np.where(np.gradient(state1d) >= 0, 1, -1)


def phase_bins(s1d, n_bins, smooth_k=3, edges_mode="amplitude"):
    """Breathing-phase bin of every slot (amplitude + direction binning).

    The state is oriented so that inhalation increases it (end-exhale = the
    extreme where the signal dwells longer). Half of the bins cover inhalation
    (low -> high amplitude), half exhalation (high -> low). edges_mode
    "amplitude": equal steps between the 2nd and 98th percentile of the state, so
    bins are evenly spaced in breathing depth; "quantile": equal numbers of slots
    per bin (bins then crowd at end-exhale, where breathing rests).
    Bin 0 = start of inhalation (end-exhale)."""
    x = smooth(s1d, smooth_k) if smooth_k > 1 else s1d.copy()
    lo, hi = np.percentile(x, [5, 95])
    band = 0.25 * (hi - lo)
    if (x > hi - band).mean() > (x < lo + band).mean():      # dwells at the top -> top is end-exhale
        x = -x
    direction = np.where(np.gradient(x) >= 0, 1, -1)         # +1 inhaling, -1 exhaling
    n_half = n_bins // 2
    bins = np.zeros(len(x), dtype=int)
    for d, offset in ((1, 0), (-1, n_half)):
        idx = np.where(direction == d)[0]
        if edges_mode == "quantile":
            edges = np.quantile(x[idx], np.linspace(0, 1, n_half + 1))
        else:
            a, b = np.percentile(x, [2, 98])
            edges = np.linspace(a, b, n_half + 1)
        level = np.clip(np.searchsorted(edges, x[idx], side="right") - 1, 0, n_half - 1)
        if d == -1:
            level = n_half - 1 - level                       # exhalation runs high -> low
        bins[idx] = offset + level
    return bins, x, direction


def write_bins(seq_dir, datas, positions, bins, x, n_bins, spatial_order, affine, combine):
    """One volume per breathing-phase bin, built only from real slices: each slot
    is used in exactly one bin. Returns the coverage table [bin, position] = n slices."""
    import nibabel as nib
    bin_dir = os.path.join(seq_dir, "bins")
    os.makedirs(bin_dir, exist_ok=True)
    cover = np.zeros((n_bins, len(spatial_order)), dtype=int)
    vols = []
    for b in range(n_bins):
        slices = []
        for j, p in enumerate(spatial_order):
            idx = np.where((bins == b) & (positions == p))[0]
            cover[b, j] = len(idx)
            if len(idx) == 0:
                slices.append(np.full(datas.shape[1:], np.nan, np.float32))   # no real data
            elif combine == "mean":
                slices.append(datas[idx].mean(0))
            else:                                            # the single slice closest to the bin centre
                centre = np.median(x[bins == b])
                slices.append(datas[idx[np.argmin(np.abs(x[idx] - centre))]])
        vol = np.stack([sl.T for sl in slices], axis=-1).astype(np.float32)
        vols.append(vol)
        nib.save(nib.Nifti1Image(np.nan_to_num(vol), affine), os.path.join(bin_dir, f"bin_{b:02d}.nii.gz"))
    nib.save(nib.Nifti1Image(np.nan_to_num(np.stack(vols, -1)), affine),
             os.path.join(seq_dir, "bins_4d.nii.gz"))
    with open(os.path.join(seq_dir, "bins_coverage.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["bin", "phase"] + [f"pos_{p}" for p in spatial_order])
        half = n_bins // 2
        for b in range(n_bins):
            phase = f"inhale {b + 1}/{half}" if b < half else f"exhale {b - half + 1}/{half}"
            w.writerow([b, phase] + cover[b].tolist())
    return cover


def match_slices(state, direction, positions, use_direction=True):
    """chosen[t, p] = slot whose data slice fills position p at time t."""
    T = len(state)
    pos_list = np.unique(positions)
    chosen = np.zeros((T, len(pos_list)), dtype=int)
    dist = np.zeros((T, len(pos_list)), dtype=np.float32)
    cands = {p: np.where(positions == p)[0] for p in pos_list}
    for t in range(T):
        for j, p in enumerate(pos_list):
            if p == positions[t]:
                chosen[t, j] = t
                continue
            pool = cands[p]
            if use_direction:
                same = pool[direction[pool] == direction[t]]
                pool = same if len(same) else pool
            d = np.linalg.norm(state[pool] - state[t], axis=1)
            k = int(np.argmin(d))
            chosen[t, j], dist[t, j] = pool[k], d[k]
    return chosen, dist, pos_list


def leave_one_out_score(datas, state, direction, positions, factor, use_direction=True):
    """Hide each slot's own data slice, re-pick it from the other sweeps with
    the state rule, compare with the truth (NCC). 1 = ideal, 0 = random."""
    x = zflat(datas, factor)
    d = x.shape[1]
    chosen_v, random_v, best_v = [], [], []
    idx_all = np.arange(len(x))
    for t in range(len(x)):
        cand = idx_all[(positions == positions[t]) & (idx_all != t)]
        ncc = x[cand] @ x[t] / d
        pool = cand
        if use_direction:
            same = cand[direction[cand] == direction[t]]
            pool = same if len(same) else cand
        j = pool[np.argmin(np.linalg.norm(state[pool] - state[t], axis=1))]
        chosen_v.append(ncc[np.where(cand == j)[0][0]])
        random_v.append(ncc.mean())
        best_v.append(ncc.max())
    c, r, b = float(np.mean(chosen_v)), float(np.mean(random_v)), float(np.mean(best_v))
    return c, r, b, (c - r) / (b - r + 1e-8)


def native_geometry(ipp_by_pos: dict, iop: np.ndarray, pixel_spacing):
    """Spatial slice order + RAS affine for arrays shaped (cols, rows, slices),
    following the standard DICOM -> NIfTI convention."""
    row_dir, col_dir = iop[:3], iop[3:]
    normal = np.cross(row_dir, col_dir)
    order = sorted(ipp_by_pos, key=lambda p: float(ipp_by_pos[p] @ normal))
    first, last = ipp_by_pos[order[0]], ipp_by_pos[order[-1]]
    step = (last - first) / max(len(order) - 1, 1)
    lps = np.eye(4)
    lps[:3, 0] = row_dir * pixel_spacing[1]    # along a row  = increasing column index
    lps[:3, 1] = col_dir * pixel_spacing[0]    # down a column = increasing row index
    lps[:3, 2] = step
    lps[:3, 3] = first
    return order, np.diag([-1.0, -1.0, 1.0, 1.0]) @ lps   # LPS -> RAS


# =============================================================================
# Main
# =============================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mri_dir", default=None, help="One series: DICOM folder")
    ap.add_argument("--slots", default=None, help="One series: slots.csv from order_slices.py")
    ap.add_argument("--out_dir", default=None,
                    help="Output folder (default with --root: <root>_4d)")
    ap.add_argument("--name", default=None, help="One series: output sub-folder (= sequence name)")
    ap.add_argument("--root", default=None,
                    help="All patients: main folder <root>/<patient>/<study_dir>/<series>")
    ap.add_argument("--ordered_dir", default=None,
                    help="With --root: where order_paired_slices.py wrote the CSVs (default <root>_ordered)")
    ap.add_argument("--study_dir", default="study")
    ap.add_argument("--series_pattern", default="bTFE_2Dnav*",
                    help="With --root, used only if batch_summary.csv is missing")
    ap.add_argument("--output", choices=["frames", "bins", "sweeps"], default="frames",
                    help="frames: a volume every slot (~450 ms), missing positions copied from "
                         "the closest breathing state; bins: one volume per breathing-phase bin "
                         "of an average cycle, real slices only, each used once; sweeps: one "
                         "volume per sweep, its own real slices stacked, no matching (a check of "
                         "the slice placement; motion-blurred over the ~13 s sweep)")
    ap.add_argument("--n_bins", type=int, default=6, help="bins: number of phase bins (even, default 6)")
    ap.add_argument("--bin_edges", choices=["amplitude", "quantile"], default="amplitude",
                    help="bins: evenly spaced in breathing depth (default) or equal slots per bin")
    ap.add_argument("--combine", choices=["mean", "closest"], default="mean",
                    help="bins: average the real slices of a bin, or keep the one closest to its centre")
    ap.add_argument("--state", choices=["auto", "diaphragm", "fixed", "shift"], default="auto",
                    help="auto: fixed (PCA) for a fixed-plane navigator, shift otherwise; "
                         "diaphragm = head-feet shift of a fixed navigator (ignores its contrast changes)")
    ap.add_argument("--no_position_correction", action="store_true",
                    help="fixed / diaphragm state: keep the part of the navigator state that "
                         "follows the data slice position (old behaviour)")
    ap.add_argument("--n_pcs", type=int, default=3)
    ap.add_argument("--smooth", type=int, default=None,
                    help="Temporal smoothing in slots (default: 1 fixed, 3 shift)")
    ap.add_argument("--no_direction", action="store_true")
    ap.add_argument("--downsample", type=int, default=4)
    ap.add_argument("--max_shift_px", type=int, default=24)
    ap.add_argument("--min_std_px", type=float, default=0.5)
    ap.add_argument("--frame_step", type=int, default=1, help="Write every N-th frame")
    ap.add_argument("--no_native", action="store_true", help="Skip the full-resolution volumes")
    ap.add_argument("--train_size", nargs=3, type=int, default=None,
                    help="Also write resized volumes, axes (left-right, AP, head-feet), e.g. 32 64 64")
    ap.add_argument("--train_flip", nargs="*", type=int, default=[],
                    help="Axes (0,1,2) of the training volume to flip")
    ap.add_argument("--prefix", default="t_",
                    help="Training file prefix, 2 characters (Nav_dataset loader: 't_')")
    ap.add_argument("--pad", type=int, default=0,
                    help="Zero-padding of the frame number (Nav_dataset loader: none -> t_0, t_1, ...)")
    args = ap.parse_args()

    if args.root:
        if args.mri_dir or args.slots:
            ap.error("use either --root, or --mri_dir + --slots")
        run_batch(args)
    else:
        if not (args.mri_dir and args.slots and args.out_dir and args.name):
            ap.error("one series needs --mri_dir, --slots, --out_dir and --name (or use --root)")
        reconstruct_series(args.mri_dir, args.slots, args.out_dir, args.name, args)


def batch_jobs(args, ordered_dir):
    """[(patient, series, dicom folder, slots csv, reason-to-skip or None)]."""
    import fnmatch
    jobs = []
    log = os.path.join(ordered_dir, "batch_summary.csv")
    if os.path.isfile(log):
        with open(log) as f:
            for r in csv.DictReader(f):
                dicom = os.path.join(args.root, r["patient"], args.study_dir, r["series"])
                slots = r.get("slots_csv") or os.path.join(ordered_dir, r["patient"], f"{r['series']}_slots.csv")
                if not os.path.isfile(slots):       # results folder moved: look next to the log
                    slots = os.path.join(ordered_dir, r["patient"], f"{r['series']}_slots.csv")
                skip = None
                if r["status"] != "ok":
                    skip = f"ordering failed ({r['error']})"
                elif r.get("mode") == "planes":
                    skip = "planes layout (no navigator): nothing to reconstruct in 3D"
                jobs.append((r["patient"], r["series"], dicom, slots, skip))
        return jobs
    # no log: every <ordered_dir>/<patient>/<series>_slots.csv whose series exists
    for patient in sorted(os.listdir(ordered_dir)):
        pdir = os.path.join(ordered_dir, patient)
        if not os.path.isdir(pdir):
            continue
        for name in sorted(os.listdir(pdir)):
            if not name.endswith("_slots.csv"):
                continue
            series = name[: -len("_slots.csv")]
            if not fnmatch.fnmatch(series, args.series_pattern):
                continue
            jobs.append((patient, series, os.path.join(args.root, patient, args.study_dir, series),
                         os.path.join(pdir, name), None))
    return jobs


def run_batch(args):
    ordered_dir = args.ordered_dir or os.path.normpath(args.root) + "_ordered"
    out_dir = args.out_dir or os.path.normpath(args.root) + "_4d"
    if not os.path.isdir(ordered_dir):
        raise SystemExit(f"No ordered CSVs at {ordered_dir} (run order_paired_slices.py --root first, "
                         "or give --ordered_dir)")
    jobs = batch_jobs(args, ordered_dir)
    if not jobs:
        raise SystemExit(f"No *_slots.csv found under {ordered_dir}")
    print(f"{len(jobs)} series listed in {ordered_dir} -> {out_dir}")

    log = []
    for k, (patient, series, dicom, slots, skip) in enumerate(jobs, 1):
        print(f"\n=== [{k}/{len(jobs)}] {patient} / {series}")
        entry = {"patient": patient, "series": series, "status": "", "n_frames": 0,
                 "output": "", "note": ""}
        if skip is None and not os.path.isdir(dicom):
            skip = f"DICOM folder not found: {dicom}"
        if skip is None and not os.path.isfile(slots):
            skip = f"slots CSV not found: {slots}"
        if skip:
            print(f"skipped: {skip}")
            entry.update(status="skipped", note=skip)
            log.append(entry)
            continue
        try:
            n = reconstruct_series(dicom, slots, os.path.join(out_dir, patient), series, args)
            entry.update(status="ok", n_frames=n, output=os.path.join(out_dir, patient, series))
        except Exception as exc:               # keep going with the other series
            print(f"FAILED: {type(exc).__name__}: {exc}")
            traceback.print_exc(limit=2)
            entry.update(status="failed", note=f"{type(exc).__name__}: {exc}")
        log.append(entry)

    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "recon_summary.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(log[0]))
        w.writeheader()
        w.writerows(log)
    counts = {s: sum(e["status"] == s for e in log) for s in ("ok", "skipped", "failed")}
    print(f"\n{counts['ok']} reconstructed, {counts['skipped']} skipped, {counts['failed']} failed "
          f"-> {path}")
    for e in log:
        if e["status"] != "ok":
            print(f"  {e['status']}: {e['patient']}/{e['series']}: {e['note']}")


def reconstruct_series(mri_dir, slots_csv, out_dir, name, args):
    """Reconstruct one series; returns the number of frames written."""
    with open(slots_csv) as f:
        rows = sorted(csv.DictReader(f), key=lambda r: int(r["slot_idx"]))
    if not rows:
        raise ValueError(f"{slots_csv} is empty")
    if "nav_file" not in rows[0] or "data_file" not in rows[0]:
        raise ValueError(f"{slots_csv} has no nav_file/data_file columns: not a navigator series")
    summary_path = slots_csv.rsplit(".", 1)[0] + ".json"
    summary = json.load(open(summary_path)) if os.path.exists(summary_path) else {}
    if args.state != "auto":
        method = args.state
    else:
        st = summary.get("role_stats", {})
        nav_k, dat_k = str(summary.get("nav_trigger_ms")), str(summary.get("data_trigger_ms"))
        fixed = navigator_is_fixed(st, nav_k, dat_k) if (nav_k in st and dat_k in st) \
            else bool(summary.get("navigator_fixed"))
        method = "fixed" if fixed else "shift"
    smooth_k = args.smooth if args.smooth is not None else (1 if method == "fixed" else 3)
    slot_dt = float(summary.get("slot_duration_s", 0.45))

    T = len(rows)
    positions = np.array([int(r["position"]) for r in rows])
    print(f"{T} slots, {len(np.unique(positions))} positions | state: {method} | smoothing {smooth_k}")

    navs, datas, data_recs = [], [], []
    for r in rows:
        navs.append(read_dicom(os.path.join(mri_dir, r["nav_file"]))["img"])
        rec = read_dicom(os.path.join(mri_dir, r["data_file"]))
        datas.append(rec["img"])
        data_recs.append(rec)
    navs, datas = np.stack(navs), np.stack(datas)

    # ---- breathing state + checks ---------------------------------------------------
    state, info = compute_state(navs, positions, method, args.n_pcs, args.downsample,
                                args.max_shift_px, args.min_std_px, smooth_k,
                                pixel_mm=float(data_recs[0]["pixel_spacing"][0]),
                                correct_positions=not args.no_position_correction)
    if not np.isfinite(state).all() or np.allclose(state.std(0), 0):
        raise ValueError("breathing state is constant or invalid: every frame would repeat the same "
                         "sweep. Try --state fixed or --state diaphragm for this series.")
    direction = breathing_direction(smooth(state[:, 0], 3))
    print(f"state: {info}")
    print(f"state check: lag-1 autocorrelation {lag1_autocorr(state[:, 0]):.2f} (want > 0.7), "
          f"dominant period {dominant_period(state[:, 0], slot_dt):.1f} s (breathing ~2.5-7 s)")

    use_dir = not args.no_direction
    c, r, b, score = leave_one_out_score(datas, state, direction, positions, args.downsample, use_dir)
    print(f"leave-one-out matching: NCC chosen {c:.3f} | random {r:.3f} | best {b:.3f} "
          f"-> score {score:.2f} (1 = ideal, 0 = random)")

    chosen, dist, pos_list = match_slices(state, direction, positions, use_dir)
    spread = np.linalg.norm(state - state.mean(0), axis=1).mean() + 1e-8
    rel = dist / spread
    print(f"matching distance (relative to state spread): median {np.median(rel):.2f}, "
          f"95th pct {np.percentile(rel, 95):.2f}")

    # ---- geometry --------------------------------------------------------------------
    ipp_by_pos = {}
    for rec, p in zip(data_recs, positions):
        ipp_by_pos.setdefault(int(p), rec["ipp"])
    spatial_order, affine = native_geometry(ipp_by_pos, data_recs[0]["iop"],
                                            data_recs[0]["pixel_spacing"])
    col_of = {int(p): j for j, p in enumerate(pos_list)}
    print(f"voxel size (mm): {np.round(np.linalg.norm(affine[:3, :3], axis=0), 3).tolist()}")

    seq_dir = os.path.join(out_dir, name)
    if args.output == "sweeps":
        import nibabel as nib
        sweep_dir = os.path.join(seq_dir, "sweeps")
        os.makedirs(sweep_dir, exist_ok=True)
        sweeps = np.array([int(r["sweep"]) for r in rows])
        vols = []
        for sw in np.unique(sweeps):
            slices = []
            for p in spatial_order:
                idx = np.where((sweeps == sw) & (positions == p))[0]
                slices.append(datas[idx[0]] if len(idx) else np.zeros(datas.shape[1:], np.float32))
            vol = np.stack([sl.T for sl in slices], axis=-1).astype(np.float32)
            vols.append(vol)
            nib.save(nib.Nifti1Image(vol, affine), os.path.join(sweep_dir, f"sweep_{sw:02d}.nii.gz"))
        nib.save(nib.Nifti1Image(np.stack(vols, -1), affine), os.path.join(seq_dir, "sweeps_4d.nii.gz"))
        print(f"done -> {sweep_dir}/ ({len(vols)} volumes, real slices only) and sweeps_4d.nii.gz")
        return len(vols)
    if args.output == "bins":
        n_bins = args.n_bins + (args.n_bins % 2)             # even: half inhale, half exhale
        bins, x, bdir = phase_bins(state[:, 0], n_bins, edges_mode=args.bin_edges)
        os.makedirs(seq_dir, exist_ok=True)
        cover = write_bins(seq_dir, datas, positions, bins, x, n_bins, spatial_order, affine, args.combine)
        empty = int((cover == 0).sum())
        print(f"phase bins: {n_bins} ({n_bins // 2} inhale + {n_bins // 2} exhale), every real slice used "
              f"once | slices per bin and position: min {cover.min()}, median {int(np.median(cover))}, "
              f"max {cover.max()}")
        if empty:
            print(f"WARNING: {empty} of {cover.size} bin/position cells have no real slice (left at 0); "
                  f"use fewer bins (--n_bins) - see bins_coverage.csv")
        with open(os.path.join(seq_dir, "bins_log.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["slot_idx", "position", "state", "direction", "bin", "data_file"])
            for t in range(T):
                w.writerow([rows[t]["slot_idx"], positions[t], f"{x[t]:.4f}",
                            "inhale" if bdir[t] > 0 else "exhale", bins[t], rows[t]["data_file"]])
        np.save(os.path.join(seq_dir, "breathing_state.npy"), state)
        print(f"done -> {seq_dir}/bins/ and bins_4d.nii.gz")
        return n_bins
    native_dir, train_dir = os.path.join(seq_dir, "native"), os.path.join(seq_dir, "train")
    if not args.no_native:
        os.makedirs(native_dir, exist_ok=True)
    if args.train_size:
        if len(args.prefix) != 2:
            raise SystemExit("--prefix must be 2 characters (loader reads name[2:-7])")
        os.makedirs(train_dir, exist_ok=True)
        lo, hi = np.percentile(datas, 0.5), np.percentile(datas, 99.5)

    import nibabel as nib
    from scipy.ndimage import zoom

    for t in range(0, T, args.frame_step):
        slices = [datas[chosen[t, col_of[p]]] for p in spatial_order]
        vol = np.stack([s.T for s in slices], axis=-1).astype(np.float32)   # (cols, rows, slices)
        if not args.no_native:
            nib.save(nib.Nifti1Image(vol, affine), os.path.join(native_dir, f"frame_{t:04d}.nii.gz"))
        if args.train_size:
            tv = vol.transpose(2, 0, 1)                                     # (LR, AP, HF)
            for ax in args.train_flip:
                tv = np.flip(tv, axis=ax)
            tv = zoom(tv, [o / s for o, s in zip(args.train_size, tv.shape)], order=1)
            tv = np.clip((tv - lo) / (hi - lo + 1e-8), 0, 1).astype(np.float32)
            sp = np.linalg.norm(affine[:3, :3], axis=0)[[2, 0, 1]] * \
                np.array(vol.transpose(2, 0, 1).shape) / np.array(args.train_size)
            nib.save(nib.Nifti1Image(tv, np.diag([*sp, 1.0])),
                     os.path.join(train_dir, f"{args.prefix}{t:0{args.pad}d}.nii.gz"
                                  if args.pad else f"{args.prefix}{t}.nii.gz"))
        if t % 100 == 0:
            print(f"  frame {t}/{T}")

    # ---- log + QC ----------------------------------------------------------------------
    with open(os.path.join(seq_dir, "reconstruction_log.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "slot_idx", "own_position", "direction", "mean_rel_dist",
                    "max_rel_dist", "source_slot_per_position_in_space"])
        for t in range(T):
            w.writerow([t, rows[t]["slot_idx"], positions[t], direction[t],
                        f"{rel[t].mean():.3f}", f"{rel[t].max():.3f}",
                        ";".join(str(chosen[t, col_of[p]]) for p in spatial_order)])
    np.save(os.path.join(seq_dir, "breathing_state.npy"), state)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(12, 3))
        ax.plot(np.arange(T) * slot_dt, state[:, 0], lw=0.8)
        ax.set_xlabel("time (s)")
        ax.set_ylabel(f"breathing state ({method})")
        fig.tight_layout()
        fig.savefig(os.path.join(seq_dir, "breathing_state.png"), dpi=120)
        plt.close(fig)
    except ImportError:
        pass
    print(f"done -> {seq_dir}")
    return len(range(0, T, args.frame_step))


if __name__ == "__main__":
    main()