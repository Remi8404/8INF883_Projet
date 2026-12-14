"""Collecte d'images à la webcam : data_path/<personne>/<geste>/img_XXX.jpg."""
import logging
from pathlib import Path

import cv2

log = logging.getLogger("projet")


def _save(path, frame):
    # imencode + tofile : fonctionne aussi avec les chemins non ASCII sous Windows
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if ok:
        buf.tofile(str(path))


def run_collect(args):
    if not args.person or not args.gestures:
        raise SystemExit("--person et --gestures sont requis pour le mode collect.")
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError("Impossible d'ouvrir la webcam.")
    root = Path(args.data_path) / args.person
    for gesture in args.gestures:
        folder = root / gesture
        folder.mkdir(parents=True, exist_ok=True)
        count = len(list(folder.glob("*.jpg")))
        saved = 0
        while saved < args.n_images:
            ok, frame = cap.read()
            if not ok:
                break
            if args.mirror:
                frame = cv2.flip(frame, 1)
            view = frame.copy()
            txt = f"{args.person} | geste {gesture} : {saved}/{args.n_images}"
            cv2.putText(view, txt, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.putText(view, "ESPACE: capturer | N: geste suivant | Q: quitter", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            cv2.imshow("Collecte", view)
            key = cv2.waitKey(1) & 0xFF
            if key == ord(" "):
                _save(folder / f"img_{count + saved:03d}.jpg", frame)
                saved += 1
            elif key == ord("n"):
                break
            elif key == ord("q"):
                cap.release()
                cv2.destroyAllWindows()
                return
        log.info("Geste %s : %d images enregistrées", gesture, saved)
    cap.release()
    cv2.destroyAllWindows()
