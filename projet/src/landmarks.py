"""Extraction des 21 points-clés de la main avec MediaPipe Hand Landmarker (API Tasks)."""
import logging
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from .config import DEFAULT_MP_MODEL, HAND_LANDMARKER_URL

log = logging.getLogger("projet")


def ensure_model(model_path=None):
    """Retourne le chemin du modèle .task, en le téléchargeant au besoin."""
    path = Path(model_path) if model_path else DEFAULT_MP_MODEL
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        log.info("Téléchargement du modèle MediaPipe Hand Landmarker vers %s", path)
        urllib.request.urlretrieve(HAND_LANDMARKER_URL, str(path))
    return path


class HandLandmarkExtractor:
    """Détecte une main et renvoie ses 21 points-clés.

    Coordonnées renvoyées : (21, 3), x et y exprimés dans un repère isotrope
    (unité = plus grand côté de l'image), z = profondeur relative (même échelle que x).
    Mode "image" : images indépendantes. Mode "video" : suivi entre images (démo).
    """

    def __init__(self, model_path=None, mode="image", min_conf=0.3, min_side=256):
        self.mode = mode
        self.min_side = min_side
        path = ensure_model(model_path)
        # On passe par un buffer : évite les problèmes de chemins non ASCII sous Windows
        with open(path, "rb") as f:
            buffer = f.read()
        running_mode = (vision.RunningMode.IMAGE if mode == "image"
                        else vision.RunningMode.VIDEO)
        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_buffer=buffer),
            running_mode=running_mode,
            num_hands=1,
            min_hand_detection_confidence=min_conf,
            min_hand_presence_confidence=min_conf,
            min_tracking_confidence=min_conf,
        )
        self.detector = vision.HandLandmarker.create_from_options(options)
        self._last_ts = -1

    def extract(self, rgb, timestamp_ms=None):
        """rgb : tableau uint8 (H, W, 3). Retourne un dict ou None si aucune main."""
        h, w = rgb.shape[:2]
        img = rgb
        # Les images 128x128 sont petites : on les agrandit pour aider le détecteur
        if self.min_side and min(h, w) < self.min_side:
            f = self.min_side / min(h, w)
            img = cv2.resize(rgb, (int(round(w * f)), int(round(h * f))),
                             interpolation=cv2.INTER_CUBIC)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(img))
        if self.mode == "image":
            res = self.detector.detect(mp_image)
        else:
            ts = int(timestamp_ms if timestamp_ms is not None else time.monotonic() * 1000)
            ts = max(ts, self._last_ts + 1)
            self._last_ts = ts
            res = self.detector.detect_for_video(mp_image, ts)
        if not res.hand_landmarks:
            return None
        pts = np.array([[p.x, p.y, p.z] for p in res.hand_landmarks[0]], dtype=np.float32)
        s = float(max(h, w))
        iso = pts.copy()
        iso[:, 0] = pts[:, 0] * w / s
        iso[:, 1] = pts[:, 1] * h / s
        iso[:, 2] = pts[:, 2] * w / s
        bbox = np.array([pts[:, 0].min() * w, pts[:, 1].min() * h,
                         pts[:, 0].max() * w, pts[:, 1].max() * h], dtype=np.float32)
        hand = res.handedness[0][0]
        return {"landmarks": iso, "bbox": bbox,
                "handedness": hand.category_name, "score": float(hand.score)}

    def close(self):
        self.detector.close()
