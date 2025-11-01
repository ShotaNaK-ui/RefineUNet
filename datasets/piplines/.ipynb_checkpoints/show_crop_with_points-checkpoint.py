
"""
show_crop_with_points: visualize a 3D crop with true_point (red) and center_xyz (blue).

Assumptions
-----------
- Volume shape is (Z, Y, X): access as vol[z, y, x].
- Points are provided as (x, y, z) in voxel coordinates.
- By default, each view uses the slice that goes through `true_point` along that orientation.
  You can change this via `anchor` to "center" or "middle".

Usage
-----
from show_crop_with_points import show_crop_with_points, show_from_results

# Direct values
show_crop_with_points(crop, true_point, center_xyz)

# If you have a results dict like:
# results['crop_img'], results['true_point'] or results['org_true_point'], results['crop_center'] or results['center_xyz']
show_from_results(results)

"""

from typing import Iterable, Dict, Optional, Tuple
import numpy as np

try:
    import torch  # optional
except Exception:
    torch = None

import matplotlib.pyplot as plt


def _to_np_point(p) -> np.ndarray:
    """Convert point-like to numpy array of shape (3,) float32."""
    if torch is not None and "Tensor" in type(p).__name__:
        p = p.detach().cpu().numpy()
    p = np.asarray(p, dtype=np.float32).reshape(-1)
    if p.size != 3:
        raise ValueError(f"Point must have 3 components, got shape {p.shape} with size {p.size}.")
    return p


def _clamp_index(v: float, lo: int, hi: int) -> int:
    return int(np.clip(np.round(float(v)), lo, hi))


def _pick_index(anchor: str, comp_true: float, comp_center: float, dim_len: int) -> int:
    anchor = (anchor or "true").lower()
    if anchor in ("true", "true_point", "tp"):
        return _clamp_index(comp_true, 0, dim_len - 1)
    if anchor in ("center", "center_xyz", "cp"):
        return _clamp_index(comp_center, 0, dim_len - 1)
    if anchor in ("middle", "mid", "centered"):
        return dim_len // 2
    raise ValueError("anchor must be one of {'true','center','middle'}")


def show_crop_with_points(
    crop: np.ndarray,
    true_point,
    center_xyz,
    *,
    orientations: Iterable[str] = ("axial", "coronal", "sagittal"),
    anchor: str = "true",
    point_size: float = 300.0,
    linewidth: float = 1.5,
    alpha: float = 0.95,
    cmap: str = "gray",
    title_prefix: str = "",
    show: bool = True,
    return_figs: bool = False,
) -> Optional[Dict[str, "plt.Figure"]]:
    """
    Visualize a 3D crop with big red (true_point) and blue (center_xyz) markers.

    Parameters
    ----------
    crop : ndarray
        3D volume of shape (Z, Y, X).
    true_point, center_xyz : array-like
        Points as (x, y, z) in voxel coordinates.
    orientations : iterable of {"axial", "coronal", "sagittal"}
        Which views to show.
    anchor : {"true", "center", "middle"}
        Which slice index to use along each orientation.
    point_size : float
        Marker size for the points.
    linewidth : float
        Outline width for markers.
    alpha : float
        Marker alpha.
    cmap : str
        Colormap for the background image.
    title_prefix : str
        Optional prefix for figure titles.
    show : bool
        If True, display figures via plt.show().
    return_figs : bool
        If True, return a dict {orientation: figure}.

    Returns
    -------
    dict or None
        If return_figs is True, returns a dict of figures.
    """
    vol = np.asarray(crop)
    if vol.ndim != 3:
        raise ValueError(f"'crop' must be 3D (Z, Y, X), got shape {vol.shape}.")

    tp = _to_np_point(true_point)   # (x, y, z)
    cp = _to_np_point(center_xyz)   # (x, y, z)

    Z, Y, X = vol.shape
    figs: Dict[str, "plt.Figure"] = {}

    for ori in orientations:
        ori_l = str(ori).lower().strip()
        if ori_l not in ("axial", "coronal", "sagittal"):
            continue

        if ori_l == "axial":
            # choose z index
            z_idx = _pick_index(anchor, tp[2], cp[2], Z)
            img = vol[z_idx, :, :]  # (Y, X)
            fig = plt.figure(figsize=(6, 6))
            plt.imshow(img, cmap=cmap, origin="upper")
            # red = true_point, blue = center_xyz
            plt.scatter(tp[0], tp[1], s=point_size, marker="o", color="red", alpha=alpha, linewidths=linewidth)
            plt.scatter(cp[0], cp[1], s=point_size, marker="o", color="blue", alpha=alpha, linewidths=linewidth)
            ttl = f"Axial (z={z_idx})  red=true_point  blue=center_xyz"
            if title_prefix:
                ttl = f"{title_prefix} | {ttl}"
            plt.title(ttl)
            plt.xlabel("x"); plt.ylabel("y"); plt.tight_layout()
            if show:
                plt.show()
            figs["axial"] = fig

        elif ori_l == "coronal":
            # choose y index
            y_idx = _pick_index(anchor, tp[1], cp[1], Y)
            img = vol[:, y_idx, :]  # (Z, X)
            fig = plt.figure(figsize=(6, 6))
            plt.imshow(img, cmap=cmap, origin="upper")
            plt.scatter(tp[0], tp[2], s=point_size, marker="o", color="red", alpha=alpha, linewidths=linewidth)
            plt.scatter(cp[0], cp[2], s=point_size, marker="o", color="blue", alpha=alpha, linewidths=linewidth)
            ttl = f"Coronal (y={y_idx})  red=true_point  blue=center_xyz"
            if title_prefix:
                ttl = f"{title_prefix} | {ttl}"
            plt.title(ttl)
            plt.xlabel("x"); plt.ylabel("z"); plt.tight_layout()
            if show:
                plt.show()
            figs["coronal"] = fig

        elif ori_l == "sagittal":
            # choose x index
            x_idx = _pick_index(anchor, tp[0], cp[0], X)
            img = vol[:, :, x_idx]  # (Z, Y)
            fig = plt.figure(figsize=(6, 6))
            plt.imshow(img, cmap=cmap, origin="upper")
            plt.scatter(tp[1], tp[2], s=point_size, marker="o", color="red", alpha=alpha, linewidths=linewidth)
            plt.scatter(cp[1], cp[2], s=point_size, marker="o", color="blue", alpha=alpha, linewidths=linewidth)
            ttl = f"Sagittal (x={x_idx})  red=true_point  blue=center_xyz"
            if title_prefix:
                ttl = f"{title_prefix} | {ttl}"
            plt.title(ttl)
            plt.xlabel("y"); plt.ylabel("z"); plt.tight_layout()
            if show:
                plt.show()
            figs["sagittal"] = fig

    return figs if return_figs else None


def show_from_results(results: dict, **kwargs):
    """
    Helper: fetch common keys from a results dict and call show_crop_with_points.

    Looks for, in order:
      crop: 'crop_img' or 'crop'
      true_point: 'true_point' or 'org_true_point'
      center: 'crop_center' or 'center_xyz'

    Example
    -------
    show_from_results(results, anchor="true")
    """
    if not isinstance(results, dict):
        raise TypeError("results must be a dict-like object.")
    crop = results.get("crop_img", results.get("crop"))
    tp = results.get("true_point", results.get("org_true_point"))
    cp = results.get("crop_center", results.get("center_xyz"))
    if crop is None or tp is None or cp is None:
        missing = []
        if crop is None: missing.append("crop_img/crop")
        if tp is None: missing.append("true_point/org_true_point")
        if cp is None: missing.append("crop_center/center_xyz")
        raise KeyError("Missing keys in results: " + ", ".join(missing))
    return show_crop_with_points(crop, tp, cp, **kwargs)


__all__ = ["show_crop_with_points", "show_from_results"]


# --- New: single-image montage function ---

def _normalize01(a):
    a = np.asarray(a, dtype=np.float32)
    vmin, vmax = np.percentile(a, [1, 99])
    if vmax <= vmin:
        return np.zeros_like(a, dtype=np.float32)
    return np.clip((a - vmin) / (vmax - vmin + 1e-6), 0, 1).astype(np.float32)


def show_crop_with_points_single(
    crop: np.ndarray,
    true_point,
    center_xyz,
    *,
    anchor: str = "true",
    point_size: float = 320.0,
    linewidth: float = 2.0,
    alpha: float = 0.95,
    cmap: str = "gray",
    title: str = "Axial | Coronal | Sagittal",
    save_path: str = None,
    show: bool = True,
    return_fig: bool = False,
):
    """
    Visualize three orthogonal views (axial, coronal, sagittal) in **one image** (a horizontal montage).
    - crop shape is (Z, Y, X); points are (x, y, z).
    - red = true_point, blue = center_xyz.
    - The axial slice uses z, coronal uses y, sagittal uses x (chosen by `anchor`).

    Returns matplotlib Figure if `return_fig=True`.
    Optionally saves to `save_path` if given.
    """
    vol = np.asarray(crop)
    if vol.ndim != 3:
        raise ValueError(f"'crop' must be 3D (Z, Y, X), got shape {vol.shape}.")

    tp = _to_np_point(true_point)
    cp = _to_np_point(center_xyz)
    Z, Y, X = vol.shape

    # Choose slice indices
    def _pick(anchor, a, b, n):
        return _pick_index(anchor, a, b, n)

    z_idx = _pick(anchor, tp[2], cp[2], Z)
    y_idx = _pick(anchor, tp[1], cp[1], Y)
    x_idx = _pick(anchor, tp[0], cp[0], X)

    # Extract slices
    axial   = vol[z_idx, :, :]    # (Y, X) -> (h1, w1) = (Y, X)
    coronal = vol[:, y_idx, :]    # (Z, X) -> (h2, w2) = (Z, X)
    sagittal= vol[:, :, x_idx]    # (Z, Y) -> (h3, w3) = (Z, Y)

    # Normalize intensities for nicer visualization
    axial   = _normalize01(axial)
    coronal = _normalize01(coronal)
    sagittal= _normalize01(sagittal)

    # Determine montage canvas height
    h1, w1 = axial.shape
    h2, w2 = coronal.shape
    h3, w3 = sagittal.shape
    H = max(h1, h2, h3)

    # Pad vertically (top/bottom) to match height H
    def pad_to_h(img, H):
        h, w = img.shape
        top = (H - h) // 2
        bot = H - h - top
        if top < 0 or bot < 0:
            raise ValueError("Invalid padding: target height is less than image height.")
        if top or bot:
            img = np.pad(img, ((top, bot), (0, 0)), mode="constant")
        return img, top

    axial_p, top1   = pad_to_h(axial,   H)
    coronal_p, top2 = pad_to_h(coronal, H)
    sagittal_p, top3= pad_to_h(sagittal,H)

    # Build combined canvas
    import numpy as _np
    combined = _np.concatenate([axial_p, coronal_p, sagittal_p], axis=1)
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(14, 6))
    plt.imshow(combined, cmap=cmap, origin="upper")
    plt.title(title)

    # Compute x-offsets for each panel
    off1 = 0
    off2 = w1
    off3 = w1 + w2

    # Plot markers (red=true_point, blue=center_xyz)
    # Axial (x,y)
    plt.scatter(tp[0] + off1, tp[1] + top1, s=point_size, marker="o", color="red", alpha=alpha, linewidths=linewidth)
    plt.scatter(cp[0] + off1, cp[1] + top1, s=point_size, marker="o", color="blue", alpha=alpha, linewidths=linewidth)

    # Coronal (x,z)
    plt.scatter(tp[0] + off2, tp[2] + top2, s=point_size, marker="o", color="red", alpha=alpha, linewidths=linewidth)
    plt.scatter(cp[0] + off2, cp[2] + top2, s=point_size, marker="o", color="blue", alpha=alpha, linewidths=linewidth)

    # Sagittal (y,z)
    plt.scatter(tp[1] + off3, tp[2] + top3, s=point_size, marker="o", color="red", alpha=alpha, linewidths=linewidth)
    plt.scatter(cp[1] + off3, cp[2] + top3, s=point_size, marker="o", color="blue", alpha=alpha, linewidths=linewidth)

    # Panel labels
    mid1 = off1 + w1/2
    mid2 = off2 + w2/2
    mid3 = off3 + w3/2
    y_text = 14
    for xmid, label in [(mid1, "Axial"), (mid2, "Coronal"), (mid3, "Sagittal")]:
        plt.text(xmid, y_text, label, ha="center", va="top",
                 color="white", fontsize=14, bbox=dict(facecolor="black", alpha=0.35, pad=3, edgecolor="none"))

    # Separators
    for x in (off2, off3):
        plt.axvline(x=x, color="white", alpha=0.5, linewidth=1)

    plt.axis("off")
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    return fig if return_fig else None


def show_single_from_results(results: dict, **kwargs):
    """
    Convenience wrapper around `show_crop_with_points_single` using a results dict.
    """
    if not isinstance(results, dict):
        raise TypeError("results must be a dict-like object.")
    crop = results.get("crop_img", results.get("crop"))
    tp = results.get("true_point", results.get("org_true_point"))
    cp = results.get("crop_center", results.get("center_xyz"))
    if crop is None or tp is None or cp is None:
        missing = []
        if crop is None: missing.append("crop_img/crop")
        if tp is None: missing.append("true_point/org_true_point")
        if cp is None: missing.append("crop_center/center_xyz")
        raise KeyError("Missing keys in results: " + ", ".join(missing))
    return show_crop_with_points_single(crop, tp, cp, **kwargs)
