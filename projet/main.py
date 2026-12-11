#!/usr/bin/env python
"""Reconnaissance de gestes de la main (LSQ) en temps réel - 8INF883.

Exemple :
  python projet.py --data_path /chemin/vers/donnees --output_path /chemin/vers/resultats --mode eval_mlp
"""
import argparse
from pathlib import Path

from src.config import NORMALIZATION_LEVELS
from src.utils import ensure_dir, get_logger

MODES = ["collect", "extract", "eval_mlp", "eval_cnn", "ablation", "robustness", "benchmark",
         "compare", "train_final", "demo", "all"]


def build_parser():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_path", help="dossier des données (voir README)")
    p.add_argument("--output_path", required=True, help="dossier de sortie (résultats)")
    p.add_argument("--mode", required=True, choices=MODES)
    p.add_argument("--layout", default="person_class", choices=["person_class", "class_person"])
    p.add_argument("--mp_model", default=None, help="chemin de hand_landmarker.task (optionnel)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--force_extract", action="store_true",
                   help="ignorer le cache des points-clés")

    g = p.add_argument_group("approche 1 : MediaPipe + MLP")
    g.add_argument("--norm_level", default="full", choices=NORMALIZATION_LEVELS)
    g.add_argument("--no_augment", action="store_true", help="désactive l'augmentation (MLP)")
    g.add_argument("--mlp_hidden", type=int, nargs="+", default=[128, 64])
    g.add_argument("--mlp_dropout", type=float, default=0.3)
    g.add_argument("--mlp_epochs", type=int, default=200)
    g.add_argument("--mlp_patience", type=int, default=30)
    g.add_argument("--mlp_lr", type=float, default=1e-3)
    g.add_argument("--mlp_wd", type=float, default=1e-4)
    g.add_argument("--mlp_batch", type=int, default=32)

    g = p.add_argument_group("approche 2 : CNN pré-entraîné affiné")
    g.add_argument("--cnn_arch", default="resnet18", choices=["resnet18", "mobilenet_v3_small"])
    g.add_argument("--crop", default="hand", choices=["hand", "none"],
                   help="hand : recadrage autour de la main (MediaPipe) ; none : image entière")
    g.add_argument("--img_size", type=int, default=128)
    g.add_argument("--cnn_epochs_head", type=int, default=5)
    g.add_argument("--cnn_epochs_ft", type=int, default=10)
    g.add_argument("--cnn_batch", type=int, default=32)
    g.add_argument("--cnn_lr_head", type=float, default=1e-3)
    g.add_argument("--cnn_lr_ft", type=float, default=1e-4)
    g.add_argument("--no_pretrained", action="store_true", help="CNN entraîné from scratch")

    g = p.add_argument_group("démo, collecte, benchmark")
    g.add_argument("--method", default="mlp", choices=["mlp", "cnn", "both"])
    g.add_argument("--model_path", default=None)
    g.add_argument("--camera", type=int, default=0)
    g.add_argument("--mirror", action="store_true", help="inverser l'image (vue miroir)")
    g.add_argument("--smooth", type=int, default=5, help="lissage sur k images (démo)")
    g.add_argument("--person", default=None, help="collecte : nom de la personne")
    g.add_argument("--gestures", nargs="+", default=None, help="collecte : liste des gestes")
    g.add_argument("--n_images", type=int, default=20, help="collecte : images par geste")
    g.add_argument("--bench_images", type=int, default=100)
    g.add_argument("--bench_device", default="cpu", choices=["cpu", "auto"])
    return p


def main():
    args = build_parser().parse_args()
    args.augment = not args.no_augment
    out = ensure_dir(args.output_path)
    get_logger(out)
    if args.mode != "demo" and not args.data_path:
        raise SystemExit("--data_path est requis pour ce mode.")
    if args.mode == "demo" and args.method == "both":
        raise SystemExit("--method both n'a pas de sens pour la démo (mlp ou cnn).")

    if args.mode == "collect":
        from src.collect import run_collect
        run_collect(args)
    elif args.mode == "demo":
        from src.demo import run_demo
        run_demo(args)
    else:
        from src import experiments
        experiments.run(args.mode, args)


if __name__ == "__main__":
    main()
