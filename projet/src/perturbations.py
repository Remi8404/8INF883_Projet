"""Perturbations d'images (luminosité, couleurs, flou, bruit...) pour tester la robustesse."""
import cv2
import numpy as np


def _clip(x):
    return np.clip(x, 0, 255).astype(np.uint8)


def identity(img, rng):
    return img


def brightness(f):
    return lambda img, rng: _clip(img.astype(np.float32) * f)


def contrast(f):
    def fn(img, rng):
        x = img.astype(np.float32)
        return _clip((x - x.mean()) * f + x.mean())
    return fn


def gaussian_noise(sigma):
    return lambda img, rng: _clip(img.astype(np.float32) + rng.normal(0, sigma, img.shape))


def blur(k):
    return lambda img, rng: cv2.GaussianBlur(img, (k, k), 0)


def grayscale(img, rng):
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    return np.stack([g, g, g], axis=-1)


def channel_gains(r, g, b):
    gains = np.array([r, g, b], dtype=np.float32)
    return lambda img, rng: _clip(img.astype(np.float32) * gains)


def hue_shift(deg):
    def fn(img, rng):
        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
        hsv[..., 0] = ((hsv[..., 0].astype(np.int32) + deg // 2) % 180).astype(np.uint8)
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    return fn


def low_light(img, rng):
    x = img.astype(np.float32) * 0.25
    return _clip(x + rng.normal(0, 8, img.shape))


PERTURBATIONS = {
    "original": identity,
    "luminosite_0.3": brightness(0.3),
    "luminosite_0.6": brightness(0.6),
    "luminosite_1.6": brightness(1.6),
    "luminosite_2.2": brightness(2.2),
    "faible_lumiere": low_light,
    "contraste_0.4": contrast(0.4),
    "bruit_gauss_25": gaussian_noise(25),
    "flou_9": blur(9),
    "niveaux_de_gris": grayscale,
    "teinte_chaude": channel_gains(1.3, 1.0, 0.7),
    "teinte_froide": channel_gains(0.7, 1.0, 1.3),
    "rotation_teinte_90": hue_shift(90),
}
