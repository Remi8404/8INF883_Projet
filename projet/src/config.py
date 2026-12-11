"""Constantes globales du projet."""
from pathlib import Path

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

# Modèle MediaPipe Hand Landmarker (téléchargé automatiquement au premier lancement)
HAND_LANDMARKER_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
                       "hand_landmarker/float16/1/hand_landmarker.task")
DEFAULT_MP_MODEL = Path(__file__).resolve().parent.parent / "assets" / "hand_landmarker.task"

NUM_LANDMARKS = 21
# Niveaux de normalisation des points-clés (étude d'ablation)
NORMALIZATION_LEVELS = ("none", "translation", "translation_scale", "full")

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
