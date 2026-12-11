"""Normalisation et augmentation des points-clés."""
import numpy as np

from .config import NORMALIZATION_LEVELS


def normalize_landmarks(lm, level="full"):
    """Normalise des points-clés (N, 21, 3) -> vecteurs (N, 63).

    Niveaux (cumulatifs) :
      none               : coordonnées brutes
      translation        : poignet (point 0) placé à l'origine
      translation_scale  : + division par la distance maximale au poignet (dans le plan xy)
      full               : + rotation dans le plan pour que poignet -> base du majeur pointe vers le haut
    """
    if level not in NORMALIZATION_LEVELS:
        raise ValueError(f"Niveau de normalisation inconnu : {level}")
    lm = np.array(lm, dtype=np.float32, copy=True)
    if lm.ndim == 2:
        lm = lm[None]
    n = len(lm)
    if level == "none":
        return lm.reshape(n, -1)

    lm -= lm[:, 0:1, :]
    if level in ("translation_scale", "full"):
        size = np.linalg.norm(lm[:, :, :2], axis=2).max(axis=1)
        size = np.maximum(size, 1e-6)
        lm /= size[:, None, None]
    if level == "full":
        v = lm[:, 9, :2]                        # poignet -> base du majeur
        angle = np.arctan2(v[:, 1], v[:, 0])
        phi = -np.pi / 2 - angle                # amène v vers (0, -1) = haut de l'image
        c, s = np.cos(phi), np.sin(phi)
        x = lm[:, :, 0].copy()
        y = lm[:, :, 1].copy()
        lm[:, :, 0] = c[:, None] * x - s[:, None] * y
        lm[:, :, 1] = s[:, None] * x + c[:, None] * y
    return lm.reshape(n, -1)


def _rotation_matrices(az, ay, ax):
    n = len(az)
    cz, sz, cy, sy, cx, sx = np.cos(az), np.sin(az), np.cos(ay), np.sin(ay), np.cos(ax), np.sin(ax)
    rz = np.zeros((n, 3, 3)); ry = np.zeros((n, 3, 3)); rx = np.zeros((n, 3, 3))
    rz[:, 0, 0] = cz; rz[:, 0, 1] = -sz; rz[:, 1, 0] = sz; rz[:, 1, 1] = cz; rz[:, 2, 2] = 1
    ry[:, 0, 0] = cy; ry[:, 0, 2] = sy; ry[:, 2, 0] = -sy; ry[:, 2, 2] = cy; ry[:, 1, 1] = 1
    rx[:, 0, 0] = 1; rx[:, 1, 1] = cx; rx[:, 1, 2] = -sx; rx[:, 2, 1] = sx; rx[:, 2, 2] = cx
    return rz @ ry @ rx


def augment_landmarks(lm, rng, rot_deg=15.0, tilt_deg=10.0, scale_range=(0.9, 1.1),
                      noise_std=0.01, shift=0.05):
    """Augmentation vectorisée sur des points-clés bruts (N, 21, 3) (avant normalisation).

    Rotation dans le plan (+-rot_deg), petites inclinaisons 3D (+-tilt_deg), changement
    d'échelle, translation et bruit gaussien proportionnel à la taille de la main.
    """
    n = len(lm)
    wrist = lm[:, 0:1, :]
    centered = lm - wrist
    size = np.linalg.norm(centered[:, :, :2], axis=2).max(axis=1)[:, None, None]
    az = np.deg2rad(rng.uniform(-rot_deg, rot_deg, n))
    ay = np.deg2rad(rng.uniform(-tilt_deg, tilt_deg, n))
    ax = np.deg2rad(rng.uniform(-tilt_deg, tilt_deg, n))
    rot = _rotation_matrices(az, ay, ax)
    out = np.einsum("nij,npj->npi", rot, centered)
    out *= rng.uniform(scale_range[0], scale_range[1], n)[:, None, None]
    out += rng.normal(0.0, noise_std, out.shape) * size
    new_wrist = wrist.copy()
    new_wrist[:, :, :2] += rng.normal(0.0, shift, (n, 1, 2))
    return (out + new_wrist).astype(np.float32)
