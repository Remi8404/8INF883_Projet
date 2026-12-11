"""Démonstration en temps réel à la webcam, avec mesure de la latence."""
import logging
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from .data import crop_for_cnn
from .features import normalize_landmarks
from .landmarks import HandLandmarkExtractor
from .models import load_checkpoint
from .train import get_transforms
from .utils import get_device, save_json
from .visualize import draw_hand

log = logging.getLogger("projet")


def run_demo(args):
    path = args.model_path or Path(args.output_path) / f"final_{args.method}.pt"
    _, meta = load_checkpoint(path, torch.device("cpu"))
    method = meta["method"]
    device = torch.device("cpu") if method == "mlp" else get_device()
    model, meta = load_checkpoint(path, device)
    class_names = meta["class_names"]
    use_detector = method == "mlp" or meta["crop"] == "hand"
    extractor = HandLandmarkExtractor(args.mp_model, "video") if use_detector else None
    eval_tf = get_transforms(meta["img_size"])[1] if method == "cnn" else None

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError("Impossible d'ouvrir la webcam.")
    history = deque(maxlen=max(1, args.smooth))
    latencies, fps_ema, t_prev = [], None, time.perf_counter()
    log.info("Démo (%s) sur %s. Touche Q pour quitter.", method, device)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if args.mirror:
            frame = cv2.flip(frame, 1)
        t0 = time.perf_counter()
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        det = extractor.extract(rgb) if extractor is not None else None
        probs = None
        with torch.no_grad():
            if method == "mlp":
                if det is not None:
                    x = torch.from_numpy(normalize_landmarks(det["landmarks"][None],
                                                             meta["norm_level"])).to(device)
                    probs = torch.softmax(model(x), 1)[0].cpu().numpy()
            elif meta["crop"] == "none" or det is not None:
                crop = crop_for_cnn(Image.fromarray(rgb), det["bbox"] if det else None,
                                    meta["crop"], meta["img_size"])
                x = eval_tf(crop).unsqueeze(0).to(device)
                probs = torch.softmax(model(x), 1)[0].cpu().numpy()
        latencies.append((time.perf_counter() - t0) * 1000)

        if probs is not None:
            history.append(probs)
            mean_p = np.mean(history, axis=0)
            idx = int(mean_p.argmax())
            text = f"{class_names[idx]}  ({100 * mean_p[idx]:.0f} %)"
            color = (0, 255, 0)
        else:
            history.clear()
            text, color = "Aucune main", (0, 0, 255)
        if det is not None:
            draw_hand(frame, det["landmarks"])
        now = time.perf_counter()
        inst = 1.0 / max(now - t_prev, 1e-6)
        t_prev = now
        fps_ema = inst if fps_ema is None else 0.9 * fps_ema + 0.1 * inst
        cv2.putText(frame, text, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
        cv2.putText(frame, f"{fps_ema:.1f} img/s | latence {np.mean(latencies[-30:]):.1f} ms",
                    (10, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.imshow("Reconnaissance de gestes", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()
    if latencies:
        stats = {"method": method, "n_frames": len(latencies),
                 "latence_moyenne_ms": float(np.mean(latencies)),
                 "latence_mediane_ms": float(np.median(latencies)),
                 "latence_p95_ms": float(np.percentile(latencies, 95)),
                 "images_par_seconde_moyennes": float(fps_ema or 0.0)}
        save_json(stats, Path(args.output_path) / f"demo_latence_{method}.json")
        log.info("Latence moyenne : %.1f ms (p95 : %.1f ms)",
                 stats["latence_moyenne_ms"], stats["latence_p95_ms"])
