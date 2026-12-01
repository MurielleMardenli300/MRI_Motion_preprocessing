"""
Put a dynamic fixed-plane series (e.g. interleaved sagittal + coronal bSSFP)
into 3-D space, for viewing in 3D Slicer.
"""

from __future__ import annotations

import argparse
import csv
import os

import numpy as np


def read_slice(path: str) -> dict:
    import pydicom

    ds = pydicom.dcmread(path, force=True)
    img = ds.pixel_array.astype(np.float32)
    img = img * float(ds.get("RescaleSlope", 1.0)) + float(ds.get("RescaleIntercept", 0.0))
    return {
        "img": img,
        "ipp": np.array([float(v) for v in ds.ImagePositionPatient]),
        "iop": np.array([float(v) for v in ds.ImageOrientationPatient]),
        "ps": [float(v) for v in ds.PixelSpacing],
        "thickness": float(ds.get("SliceThickness", 1.0)),
    }


def lps_to_ras(aff: np.ndarray) -> np.ndarray:
    return np.diag([-1.0, -1.0, 1.0, 1.0]) @ aff


def plane_affine(ref: dict) -> np.ndarray:
    """Affine for arrays shaped (cols, rows, slices): standard DICOM -> NIfTI."""
    row_dir, col_dir = ref["iop"][:3], ref["iop"][3:]
    normal = np.cross(row_dir, col_dir)
    aff = np.eye(4)
    aff[:3, 0] = row_dir * ref["ps"][1]          # along a row = increasing column index
    aff[:3, 1] = col_dir * ref["ps"][0]          # down a column = increasing row index
    aff[:3, 2] = normal * ref["thickness"]
    aff[:3, 3] = ref["ipp"]
    return lps_to_ras(aff)


def pixel_points_lps(ref: dict, img_shape, n_through: int):
    """Patient (LPS) coordinates of every pixel, repeated through the slice
    thickness (n_through samples), with the matching (row, col) indices."""
    rows, cols = img_shape
    row_dir, col_dir = ref["iop"][:3], ref["iop"][3:]
    normal = np.cross(row_dir, col_dir)
    r, c = np.meshgrid(np.arange(rows), np.arange(cols), indexing="ij")
    base = (ref["ipp"][None, None] + c[..., None] * ref["ps"][1] * row_dir
            + r[..., None] * ref["ps"][0] * col_dir)
    offsets = (np.linspace(-0.5, 0.5, n_through) * ref["thickness"]) if n_through > 1 else [0.0]
    pts = np.concatenate([(base + o * normal).reshape(-1, 3) for o in offsets])
    rr = np.tile(r.ravel(), len(offsets))
    cc = np.tile(c.ravel(), len(offsets))
    return pts, rr, cc


class CommonGrid:
    """Axis-aligned (LPS) grid covering all planes, isotropic voxels."""

    def __init__(self, refs: list[dict], shapes: list, spacing: float):
        corners = []
        for ref, (rows, cols) in zip(refs, shapes):
            for rr in (0, rows - 1):
                for cc in (0, cols - 1):
                    for o in (-0.5, 0.5):
                        normal = np.cross(ref["iop"][:3], ref["iop"][3:])
                        corners.append(ref["ipp"] + cc * ref["ps"][1] * ref["iop"][:3]
                                       + rr * ref["ps"][0] * ref["iop"][3:]
                                       + o * ref["thickness"] * normal)
        corners = np.array(corners)
        self.origin = corners.min(0)
        self.spacing = spacing
        self.shape = tuple(int(np.ceil(v)) + 1 for v in (corners.max(0) - self.origin) / spacing)
        aff = np.eye(4)
        aff[:3, :3] = np.eye(3) * spacing
        aff[:3, 3] = self.origin
        self.affine = lps_to_ras(aff)

    def indices(self, pts_lps: np.ndarray) -> tuple:
        ijk = np.round((pts_lps - self.origin) / self.spacing).astype(int)
        ijk = np.clip(ijk, 0, np.array(self.shape) - 1)
        return ijk[:, 0], ijk[:, 1], ijk[:, 2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mri_dir", required=True)
    ap.add_argument("--slots", required=True, help="slots.csv from order_slices.py (planes layout)")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--combined", action="store_true",
                    help="Also write one 3-D 'cross' volume per slot with both planes")
    ap.add_argument("--grid_mm", type=float, default=None,
                    help="Voxel size of the combined grid (default: pixel spacing)")
    ap.add_argument("--frame_step", type=int, default=1, help="Combined volumes: every N-th slot")
    args = ap.parse_args()

    import nibabel as nib

    with open(args.slots) as f:
        rows = sorted(csv.DictReader(f), key=lambda r: int(r["slot_idx"]))
    planes = [k[:-5] for k in rows[0] if k.endswith("_file")]
    if not planes:
        raise SystemExit("No '<plane>_file' columns: run order_slices.py in planes mode first.")
    os.makedirs(args.out_dir, exist_ok=True)
    print(f"{len(rows)} slots, planes: {planes}")

    # ---- one 4-D file per plane -------------------------------------------------------
    refs, shapes, cache = {}, {}, {}
    for plane in planes:
        files = [r[f"{plane}_file"] for r in rows]
        times = np.array([float(r[f"{plane}_time_s"]) for r in rows])
        stack = []
        for name in files:
            if name not in cache:
                cache[name] = read_slice(os.path.join(args.mri_dir, name))
            stack.append(cache[name]["img"].T)                   # (cols, rows)
        ref = cache[files[0]]
        refs[plane], shapes[plane] = ref, ref["img"].shape
        data = np.stack(stack, axis=-1)[:, :, None, :]           # (cols, rows, 1, T)
        img = nib.Nifti1Image(data.astype(np.float32), plane_affine(ref))
        dt = float(np.median(np.diff(times))) if len(times) > 1 else 1.0
        img.header.set_xyzt_units("mm", "sec")
        img.header["pixdim"][4] = dt
        path = os.path.join(args.out_dir, f"{plane}_4d.nii.gz")
        nib.save(img, path)
        normal = np.cross(ref["iop"][:3], ref["iop"][3:])
        print(f"  {plane}: {data.shape[-1]} frames every {dt:.3f} s, "
              f"{ref['img'].shape[1]}x{ref['img'].shape[0]} px of {ref['ps'][1]:.2f} mm, "
              f"thickness {ref['thickness']:.1f} mm, normal {np.round(normal, 2).tolist()} -> {path}")

    # ---- combined cross volumes ---------------------------------------------------------
    if args.combined:
        spacing = args.grid_mm or float(min(refs[p]["ps"][0] for p in planes))
        grid = CommonGrid([refs[p] for p in planes], [shapes[p] for p in planes], spacing)
        print(f"combined grid {grid.shape} voxels of {spacing:.2f} mm")
        lookup = {}
        for plane in planes:
            ref = refs[plane]
            n_through = max(1, int(np.ceil(ref["thickness"] / spacing)) + 1)
            pts, rr, cc = pixel_points_lps(ref, shapes[plane], n_through)
            lookup[plane] = (grid.indices(pts), rr, cc)
        comb_dir = os.path.join(args.out_dir, "combined")
        os.makedirs(comb_dir, exist_ok=True)
        for k in range(0, len(rows), args.frame_step):
            total = np.zeros(grid.shape, np.float32)
            count = np.zeros(grid.shape, np.float32)
            for plane in planes:
                img = cache[rows[k][f"{plane}_file"]]["img"]
                (i, j, l), rr, cc = lookup[plane]
                np.add.at(total, (i, j, l), img[rr, cc])
                np.add.at(count, (i, j, l), 1.0)
            vol = np.divide(total, count, out=np.zeros_like(total), where=count > 0)
            nib.save(nib.Nifti1Image(vol, grid.affine),
                     os.path.join(comb_dir, f"frame_{k:04d}.nii.gz"))
            if k % 100 == 0:
                print(f"  combined {k}/{len(rows)}")
        print(f"combined volumes -> {comb_dir}")


if __name__ == "__main__":
    main()