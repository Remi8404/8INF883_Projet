"""Chargement du jeu de données, découpage par personne, cache des points-clés, recadrages."""
import logging
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from tqdm import tqdm

from .config import IMAGE_EXTENSIONS
from .landmarks import HandLandmarkExtractor

log = logging.getLogger("projet")


# ---------------------------------------------------------------- images
def load_pil(path):
    """Charge une image RGB en tenant compte de l'orientation EXIF (photos de téléphone)."""
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def load_rgb(path):
    return np.array(load_pil(path))


def _list_images(folder):
    return sorted(p for p in folder.iterdir()
                  if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)


def _list_dirs(folder):
    return sorted(p for p in folder.iterdir() if p.is_dir() and not p.name.startswith("."))


# ---------------------------------------------------------------- jeu de données
def scan_dataset(data_path, layout="person_class"):
    """Parcourt le jeu de données.

    layout "person_class" : data_path/<personne>/<geste>/image.jpg
    layout "class_person" : data_path/<geste>/<personne>_xxx.jpg (personne = préfixe avant '_')
    """
    root = Path(data_path)
    if not root.is_dir():
        raise FileNotFoundError(f"Dossier de données introuvable : {root}")
    records = []
    if layout == "person_class":
        for person_dir in _list_dirs(root):
            for class_dir in _list_dirs(person_dir):
                for img in _list_images(class_dir):
                    records.append({"path": str(img), "person": person_dir.name,
                                    "label": class_dir.name})
    elif layout == "class_person":
        for class_dir in _list_dirs(root):
            for img in _list_images(class_dir):
                records.append({"path": str(img), "person": img.stem.split("_")[0],
                                "label": class_dir.name})
    else:
        raise ValueError(f"layout inconnu : {layout}")
    if not records:
        raise RuntimeError("Aucune image trouvée : vérifiez --data_path et --layout.")
    class_names = sorted({r["label"] for r in records})
    c2i = {c: i for i, c in enumerate(class_names)}
    for r in records:
        r["y"] = c2i[r["label"]]
    return records, class_names


def dataset_summary(records, class_names):
    persons = sorted({r["person"] for r in records})
    table = {p: {c: 0 for c in class_names} for p in persons}
    for r in records:
        table[r["person"]][r["label"]] += 1
    return {"n_images": len(records), "n_persons": len(persons), "n_classes": len(class_names),
            "classes": class_names, "persons": persons, "images_per_person_and_class": table}


def make_lopo_folds(persons):
    """Validation croisée en laissant une personne de côté (test).

    Pour chaque pli : 1 personne en test, 1 autre (la suivante, cycliquement) en validation,
    les autres en entraînement. Découpage déterministe, fixé une fois pour toutes.
    """
    persons = list(persons)
    if len(persons) < 2:
        raise RuntimeError("Il faut au moins 2 personnes pour un découpage par personne.")
    folds = []
    for i, test_p in enumerate(persons):
        rest = [p for p in persons if p != test_p]
        val_p = rest[i % len(rest)] if len(rest) >= 2 else None
        train_p = [p for p in rest if p != val_p]
        folds.append({"test": test_p, "val": val_p, "train": train_p})
    if len(persons) < 3:
        log.warning("Moins de 3 personnes : pas d'ensemble de validation (nombre d'époques fixe).")
    return folds


# ---------------------------------------------------------------- points-clés (cache)
def extract_all_landmarks(records, cache_file, mp_model=None, force=False):
    """Extrait (ou recharge) les points-clés de toutes les images."""
    cache_file = Path(cache_file)
    paths = [r["path"] for r in records]
    if cache_file.exists() and not force:
        d = np.load(cache_file, allow_pickle=False)
        if list(d["paths"]) == paths:
            log.info("Points-clés rechargés depuis %s", cache_file)
            return {k: d[k] for k in d.files if k != "paths"}
        log.info("Le cache ne correspond plus au jeu de données : ré-extraction.")
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    extractor = HandLandmarkExtractor(mp_model, mode="image")
    n = len(paths)
    lm = np.full((n, 21, 3), np.nan, dtype=np.float32)
    bbox = np.full((n, 4), np.nan, dtype=np.float32)
    detected = np.zeros(n, dtype=bool)
    score = np.zeros(n, dtype=np.float32)
    handed = []
    for i, p in enumerate(tqdm(paths, desc="Extraction des points-clés")):
        try:
            det = extractor.extract(load_rgb(p))
        except Exception as e:  # image illisible
            log.warning("Image illisible %s (%s)", p, e)
            det = None
        if det is None:
            handed.append("")
            continue
        lm[i], bbox[i], detected[i] = det["landmarks"], det["bbox"], True
        score[i] = det["score"]
        handed.append(det["handedness"])
    extractor.close()
    out = {"landmarks": lm, "bbox": bbox, "detected": detected, "score": score,
           "handedness": np.array(handed, dtype="<U8")}
    np.savez_compressed(cache_file, paths=np.array(paths), **out)
    return out


def detection_report(records, lm, class_names):
    det = lm["detected"]
    rep = {"overall": float(det.mean()), "per_class": {}, "per_person": {}}
    labels = np.array([r["label"] for r in records])
    persons = np.array([r["person"] for r in records])
    for c in class_names:
        rep["per_class"][c] = float(det[labels == c].mean())
    for p in sorted(set(persons.tolist())):
        rep["per_person"][p] = float(det[persons == p].mean())
    return rep


# ---------------------------------------------------------------- recadrages pour le CNN
def crop_hand(pil_img, bbox, size, margin=0.3):
    """Recadrage carré autour de la main (boîte des points-clés + marge)."""
    w, h = pil_img.size
    if bbox is None or np.any(np.isnan(bbox)):
        return pad_resize(pil_img, size)
    x0, y0, x1, y1 = [float(v) for v in bbox]
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    half = max(max(x1 - x0, y1 - y0) / 2 * (1 + margin), 8.0)
    box = (int(cx - half), int(cy - half), int(cx + half), int(cy + half))
    return pil_img.crop(box).resize((size, size), Image.BICUBIC)


def pad_resize(pil_img, size):
    """Image entière complétée en carré (bandes noires) puis redimensionnée."""
    w, h = pil_img.size
    s = max(w, h)
    canvas = Image.new("RGB", (s, s))
    canvas.paste(pil_img, ((s - w) // 2, (s - h) // 2))
    return canvas.resize((size, size), Image.BICUBIC)


def crop_for_cnn(pil_img, bbox, mode, size):
    if mode == "hand":
        return crop_hand(pil_img, bbox, size)
    return pad_resize(pil_img, size)


def prepare_cnn_images(records, lm, crop_mode, size):
    images = []
    for i, r in enumerate(tqdm(records, desc="Préparation des images CNN")):
        pil = load_pil(r["path"])
        bbox = lm["bbox"][i] if (lm is not None and lm["detected"][i]) else None
        images.append(crop_for_cnn(pil, bbox, crop_mode, size))
    return images
