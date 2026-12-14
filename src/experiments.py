"""Orchestration des expériences : LOPO, ablation, robustesse, benchmark, modèle final."""
import copy
import csv
import logging
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from . import visualize as viz
from .config import NORMALIZATION_LEVELS
from .data import (crop_for_cnn, dataset_summary, detection_report, extract_all_landmarks,
                   load_rgb, make_lopo_folds, prepare_cnn_images, scan_dataset)
from .evaluate import compute_metrics, similar_pairs, top_confusions
from .features import normalize_landmarks
from .landmarks import HandLandmarkExtractor
from .models import LandmarkMLP, build_cnn, save_checkpoint
from .perturbations import PERTURBATIONS
from .train import get_transforms, predict_cnn, predict_mlp, train_cnn, train_mlp
from .utils import ensure_dir, get_device, hardware_info, save_json

log = logging.getLogger("projet")


@dataclass
class Context:
    records: list
    class_names: list
    y: np.ndarray
    persons: np.ndarray
    paths: list
    lm: dict
    folds: list
    device: torch.device


def build_context(args):
    records, class_names = scan_dataset(args.data_path, args.layout)
    y = np.array([r["y"] for r in records])
    persons = np.array([r["person"] for r in records])
    paths = [r["path"] for r in records]
    log.info("%d images, %d personnes, %d classes : %s", len(records),
             len(set(persons.tolist())), len(class_names), class_names)
    cache = Path(args.output_path) / "cache" / "landmarks.npz"
    lm = extract_all_landmarks(records, cache, args.mp_model, args.force_extract)
    folds = make_lopo_folds(sorted(set(persons.tolist())))
    return Context(records, class_names, y, persons, paths, lm, folds, get_device())


# ================================================================= extraction
def run_extract(ctx, args):
    out = ensure_dir(Path(args.output_path) / "data_report")
    summary = dataset_summary(ctx.records, ctx.class_names)
    det = detection_report(ctx.records, ctx.lm, ctx.class_names)
    save_json(summary, out / "dataset_summary.json")
    save_json(det, out / "detection_report.json")
    log.info("Taux de détection de la main (MediaPipe) : %.1f %%", 100 * det["overall"])
    for p, r in det["per_person"].items():
        log.info("  personne %-15s %.1f %%", p, 100 * r)
    worst = sorted(det["per_class"].items(), key=lambda kv: kv[1])[:5]
    log.info("  classes les moins détectées : %s",
             ", ".join(f"{c} ({100 * r:.0f} %)" for c, r in worst))


# ================================================================= LOPO
def fit_fold(ctx, args, method, k, level, augment, cnn_images=None):
    fold = ctx.folds[k]
    tr = np.where(np.isin(ctx.persons, fold["train"]))[0]
    va = (np.where(ctx.persons == fold["val"])[0] if fold["val"] is not None
          else np.array([], dtype=int))
    seed = args.seed + k
    n_classes = len(ctx.class_names)
    if method == "mlp":
        det, raw = ctx.lm["detected"], ctx.lm["landmarks"]
        tr, va = tr[det[tr]], va[det[va]]  # entraînement uniquement sur mains détectées
        return train_mlp(raw[tr], ctx.y[tr], raw[va] if len(va) else None,
                         ctx.y[va] if len(va) else None, n_classes, args, ctx.device,
                         seed, level, augment)
    return train_cnn([cnn_images[i] for i in tr], ctx.y[tr],
                     [cnn_images[i] for i in va] if len(va) else None,
                     ctx.y[va] if len(va) else None, n_classes, args, ctx.device, seed)


def predict_fold(ctx, args, method, model, te, level, cnn_images=None):
    if method == "mlp":
        return predict_mlp(model, ctx.lm["landmarks"][te], ctx.lm["detected"][te],
                           level, ctx.device)
    probs = predict_cnn(model, [cnn_images[i] for i in te], ctx.device, args)
    return probs.argmax(1), probs


def run_lopo(ctx, args, method, out_dir, level=None, augment=None, plots=True):
    """Validation croisée en laissant une personne de côté (chaque image testée une fois)."""
    level = level or args.norm_level
    augment = args.augment if augment is None else augment
    out_dir = ensure_dir(out_dir)
    cnn_images = (prepare_cnn_images(ctx.records, ctx.lm, args.crop, args.img_size)
                  if method == "cnn" else None)
    y_pred = np.full(len(ctx.y), -2, dtype=int)
    fold_results, best_epochs = [], []
    for k, fold in enumerate(ctx.folds):
        te = np.where(ctx.persons == fold["test"])[0]
        log.info("[%s] pli %d/%d : test=%s | val=%s | train=%s", method, k + 1,
                 len(ctx.folds), fold["test"], fold["val"], fold["train"])
        model, hist, best_ep, t = fit_fold(ctx, args, method, k, level, augment, cnn_images)
        pred, _ = predict_fold(ctx, args, method, model, te, level, cnn_images)
        y_pred[te] = pred
        m = compute_metrics(ctx.y[te], pred, ctx.class_names)
        fold_results.append({"test_person": fold["test"], "val_person": fold["val"],
                             "train_persons": fold["train"], "n_test": int(len(te)),
                             "accuracy": m["accuracy"], "f1_macro": m["f1_macro"],
                             "detection_rate": m["detection_rate"], "best_epoch": best_ep,
                             "train_time_s": t})
        best_epochs.append(best_ep)
        log.info("   -> accuracy=%.3f  F1 macro=%.3f  détection=%.3f  (entraînement %.1f s)",
                 m["accuracy"], m["f1_macro"], m["detection_rate"], t)
        if plots:
            viz.plot_history(hist, out_dir / f"courbes_{fold['test']}.png",
                             f"{method} - test sur {fold['test']}")
    assert (y_pred >= -1).all()
    m_all = compute_metrics(ctx.y, y_pred, ctx.class_names)
    accs = [f["accuracy"] for f in fold_results]
    result = {
        "method": method, "norm_level": level, "augment": augment,
        "metrics": m_all,
        "accuracy_mean_over_persons": float(np.mean(accs)),
        "accuracy_std_over_persons": float(np.std(accs)),
        "folds": fold_results, "best_epochs": best_epochs,
        "total_train_time_s": float(sum(f["train_time_s"] for f in fold_results)),
        "top_confusions": top_confusions(m_all["confusion_matrix"], ctx.class_names),
        "similar_letter_pairs": similar_pairs(m_all["confusion_matrix"], ctx.class_names),
        "hyperparameters": vars(args), "hardware": hardware_info(ctx.device),
    }
    save_json(result, out_dir / "results.json")
    if plots:
        viz.plot_confusion_matrix(m_all["confusion_matrix"], ctx.class_names,
                                  out_dir / "matrice_confusion.png",
                                  f"{method} (LOPO) - acc={m_all['accuracy']:.3f}")
        viz.plot_errors(ctx.paths, ctx.y, y_pred, ctx.class_names, out_dir / "erreurs.png")
    log.info("[%s] GLOBAL : accuracy=%.3f | F1 macro=%.3f | moyenne par personne=%.3f +- %.3f",
             method, m_all["accuracy"], m_all["f1_macro"], result["accuracy_mean_over_persons"],
             result["accuracy_std_over_persons"])
    log.info("[%s] lettres qui se ressemblent : %s", method, result["similar_letter_pairs"][:5])
    return result


# ================================================================= ablation
def run_ablation(ctx, args):
    out = ensure_dir(Path(args.output_path) / "ablation")
    configs = [(f"norm_{lv}", f"normalisation={lv}", lv, True) for lv in NORMALIZATION_LEVELS]
    configs.append(("full_sans_augmentation", "full, sans augmentation", "full", False))
    rows = []
    for slug, name, level, aug in configs:
        log.info("=== Ablation : %s ===", name)
        res = run_lopo(ctx, args, "mlp", out / slug, level, aug, plots=False)
        rows.append({"configuration": name, "accuracy": res["metrics"]["accuracy"],
                     "f1_macro": res["metrics"]["f1_macro"],
                     "accuracy_std_over_persons": res["accuracy_std_over_persons"]})
    with open(out / "ablation.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    viz.plot_grouped_bars({"Accuracy": [r["accuracy"] for r in rows],
                           "F1 macro": [r["f1_macro"] for r in rows]},
                          [r["configuration"] for r in rows], "Score",
                          "Ablation (MediaPipe + MLP, LOPO)", out / "ablation.png")
    for r in rows:
        log.info("  %-35s acc=%.3f  F1=%.3f", r["configuration"], r["accuracy"], r["f1_macro"])


# ================================================================= robustesse
def run_robustness(ctx, args):
    """Compare MLP (points-clés) et CNN face à des variations fortes (luminosité, couleurs...).

    Les perturbations ne sont appliquées qu'aux images de test ; chaque pipeline refait sa
    propre détection de la main sur l'image perturbée.
    """
    out = ensure_dir(Path(args.output_path) / "robustesse")
    extractor = HandLandmarkExtractor(args.mp_model, "image")
    cnn_images = prepare_cnn_images(ctx.records, ctx.lm, args.crop, args.img_size)
    names = list(PERTURBATIONS.keys())
    level = args.norm_level
    store = {m: {p: {"y_true": [], "y_pred": []} for p in names} for m in ("mlp", "cnn")}
    for k, fold in enumerate(ctx.folds):
        te = np.where(ctx.persons == fold["test"])[0]
        log.info("[robustesse] pli %d/%d : test=%s", k + 1, len(ctx.folds), fold["test"])
        models = {m: fit_fold(ctx, args, m, k, level, args.augment, cnn_images)[0]
                  for m in ("mlp", "cnn")}
        pert = {p: {"lm": np.full((len(te), 21, 3), np.nan, np.float32),
                    "det": np.zeros(len(te), bool), "crops": []} for p in names}
        for j, i in enumerate(te):
            rgb = load_rgb(ctx.paths[i])
            for pname, fn in PERTURBATIONS.items():
                rng = np.random.default_rng(args.seed * 1000 + int(i))
                rgb_p = fn(rgb, rng)
                det = extractor.extract(rgb_p)
                if det is not None:
                    pert[pname]["lm"][j] = det["landmarks"]
                    pert[pname]["det"][j] = True
                pert[pname]["crops"].append(crop_for_cnn(
                    Image.fromarray(rgb_p), det["bbox"] if det is not None else None,
                    args.crop, args.img_size))
        for pname in names:
            p = pert[pname]
            pred_mlp, _ = predict_mlp(models["mlp"], p["lm"], p["det"], level, ctx.device)
            pred_cnn = predict_cnn(models["cnn"], p["crops"], ctx.device, args).argmax(1)
            for m, pred in (("mlp", pred_mlp), ("cnn", pred_cnn)):
                store[m][pname]["y_true"].extend(ctx.y[te].tolist())
                store[m][pname]["y_pred"].extend(pred.tolist())
    extractor.close()

    rows, series = [], {"MediaPipe + MLP": [], f"CNN {args.cnn_arch}": []}
    for pname in names:
        row = {"perturbation": pname}
        for m, label in (("mlp", "MediaPipe + MLP"), ("cnn", f"CNN {args.cnn_arch}")):
            met = compute_metrics(store[m][pname]["y_true"], store[m][pname]["y_pred"],
                                  ctx.class_names)
            row[f"{m}_accuracy"] = met["accuracy"]
            row[f"{m}_f1_macro"] = met["f1_macro"]
            row[f"{m}_detection_rate"] = met["detection_rate"]
            series[label].append(met["accuracy"])
        rows.append(row)
        log.info("  %-20s MLP acc=%.3f (détection %.2f) | CNN acc=%.3f", pname,
                 row["mlp_accuracy"], row["mlp_detection_rate"], row["cnn_accuracy"])
    with open(out / "robustesse.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    save_json(rows, out / "robustesse.json")
    viz.plot_grouped_bars(series, names, "Accuracy (test, LOPO)",
                          "Robustesse aux variations d'image", out / "robustesse.png")


# ================================================================= benchmark
def _mean(v):
    return float(np.mean(v)) if len(v) else float("nan")


def run_benchmark(args):
    """Vitesse d'inférence (images/s) des pipelines, sur les images du jeu de données."""
    import time as _t
    records, class_names = scan_dataset(args.data_path, args.layout)
    k = len(class_names)
    out = ensure_dir(Path(args.output_path) / "benchmark")
    device = torch.device("cpu") if args.bench_device == "cpu" else get_device()

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize()

    rng = np.random.default_rng(args.seed)
    sel = rng.choice(len(records), size=min(args.bench_images, len(records)), replace=False)
    imgs = [load_rgb(records[i]["path"]) for i in sel]
    extractor = HandLandmarkExtractor(args.mp_model, "image")
    for im in imgs[:3]:
        extractor.extract(im)
    t_det, dets = [], []
    for im in imgs:
        t0 = _t.perf_counter()
        d = extractor.extract(im)
        t_det.append((_t.perf_counter() - t0) * 1000)
        dets.append(d)
    extractor.close()

    res = {"device": str(device), "n_images": len(imgs),
           "detection_rate": float(np.mean([d is not None for d in dets])),
           "hardware": hardware_info(device), "note": "détecteur en mode image (sans suivi)"}
    mlp = LandmarkMLP(63, k, tuple(args.mlp_hidden), args.mlp_dropout).to(device).eval()
    t_mlp = []
    with torch.no_grad():
        for d in dets:
            if d is None:
                continue
            t0 = _t.perf_counter()
            x = torch.from_numpy(normalize_landmarks(d["landmarks"][None], args.norm_level))
            mlp(x.to(device)).argmax(1).item()
            sync()
            t_mlp.append((_t.perf_counter() - t0) * 1000)
    res["mediapipe_ms"] = _mean(t_det)
    res["mlp_ms"] = _mean(t_mlp)
    res["mlp_pipeline_ms"] = res["mediapipe_ms"] + res["mlp_ms"]
    res["mlp_pipeline_fps"] = 1000 / res["mlp_pipeline_ms"]

    _, eval_tf = get_transforms(args.img_size)
    res["cnn"] = {}
    for arch in ("resnet18", "mobilenet_v3_small"):
        model, _ = build_cnn(arch, k, pretrained=False)
        model = model.to(device).eval()
        with torch.no_grad():
            for _ in range(3):
                model(torch.zeros(1, 3, args.img_size, args.img_size, device=device))
            t_only, t_crop = [], []
            for im, d in zip(imgs, dets):
                pil = Image.fromarray(im)
                t0 = _t.perf_counter()
                x = eval_tf(crop_for_cnn(pil, None, "none", args.img_size)).unsqueeze(0)
                model(x.to(device)).argmax(1).item()
                sync()
                t_only.append((_t.perf_counter() - t0) * 1000)
                t0 = _t.perf_counter()
                x = eval_tf(crop_for_cnn(pil, d["bbox"] if d is not None else None,
                                         "hand", args.img_size)).unsqueeze(0)
                model(x.to(device)).argmax(1).item()
                sync()
                t_crop.append((_t.perf_counter() - t0) * 1000)
        res["cnn"][arch] = {
            "cnn_seul_ms": _mean(t_only), "cnn_seul_fps": 1000 / _mean(t_only),
            "cnn_apres_detection_ms": _mean(t_crop),
            "pipeline_recadrage_main_ms": res["mediapipe_ms"] + _mean(t_crop),
            "pipeline_recadrage_main_fps": 1000 / (res["mediapipe_ms"] + _mean(t_crop)),
        }
    save_json(res, out / "benchmark.json")
    log.info("MediaPipe : %.1f ms | MLP : %.2f ms | pipeline MLP : %.1f images/s",
             res["mediapipe_ms"], res["mlp_ms"], res["mlp_pipeline_fps"])
    for arch, r in res["cnn"].items():
        log.info("CNN %-18s seul : %.1f images/s | avec détection+recadrage : %.1f images/s",
                 arch, r["cnn_seul_fps"], r["pipeline_recadrage_main_fps"])


# ================================================================= modèle final
def run_train_final(ctx, args):
    """Entraîne un modèle sur toutes les personnes pour la démonstration en direct."""
    out = Path(args.output_path)
    methods = ["mlp", "cnn"] if args.method == "both" else [args.method]
    k = len(ctx.class_names)
    for m in methods:
        if m == "mlp":
            a = copy.copy(args)
            res_file = out / "eval_mlp" / "results.json"
            if res_file.exists():  # nombre d'époques = médiane des meilleures époques du LOPO
                import json
                with open(res_file, encoding="utf-8") as f:
                    a.mlp_epochs = max(20, int(np.median(json.load(f)["best_epochs"])))
            log.info("Entraînement final du MLP sur toutes les personnes (%d époques)",
                     a.mlp_epochs)
            det, raw = ctx.lm["detected"], ctx.lm["landmarks"]
            model, _, _, t = train_mlp(raw[det], ctx.y[det], None, None, k, a, ctx.device,
                                       args.seed, args.norm_level, args.augment)
            meta = {"method": "mlp", "class_names": ctx.class_names,
                    "norm_level": args.norm_level, "hidden": list(args.mlp_hidden),
                    "dropout": float(args.mlp_dropout)}
        else:
            images = prepare_cnn_images(ctx.records, ctx.lm, args.crop, args.img_size)
            log.info("Entraînement final du CNN %s sur toutes les personnes", args.cnn_arch)
            model, _, _, t = train_cnn(images, ctx.y, None, None, k, args, ctx.device, args.seed)
            meta = {"method": "cnn", "class_names": ctx.class_names, "arch": args.cnn_arch,
                    "crop": args.crop, "img_size": int(args.img_size)}
        path = out / f"final_{m}.pt"
        save_checkpoint(path, model.cpu(), meta)
        log.info("Modèle enregistré : %s (%.1f s d'entraînement)", path, t)


# ================================================================= comparaison
def run_compare(args):
    import json
    out = Path(args.output_path)
    lines = ["| Méthode | Accuracy | F1 macro | Accuracy par personne (moy. ± écart-type) "
             "| Entraînement total (s) |", "|---|---|---|---|---|"]
    for name in ("eval_mlp", "eval_cnn"):
        p = out / name / "results.json"
        if not p.exists():
            continue
        with open(p, encoding="utf-8") as f:
            r = json.load(f)
        label = ("MediaPipe + MLP" if r["method"] == "mlp"
                 else f"CNN {r['hyperparameters']['cnn_arch']} affiné")
        lines.append(f"| {label} | {r['metrics']['accuracy']:.3f} | {r['metrics']['f1_macro']:.3f} "
                     f"| {r['accuracy_mean_over_persons']:.3f} ± {r['accuracy_std_over_persons']:.3f} "
                     f"| {r['total_train_time_s']:.0f} |")
    b = out / "benchmark" / "benchmark.json"
    if b.exists():
        with open(b, encoding="utf-8") as f:
            bench = json.load(f)
        lines += ["", f"Vitesse d'inférence ({bench['device']}) :", "",
                  "| Pipeline | ms / image | images / s |", "|---|---|---|",
                  f"| MediaPipe + MLP | {bench['mlp_pipeline_ms']:.1f} | {bench['mlp_pipeline_fps']:.1f} |"]
        for arch, r in bench["cnn"].items():
            lines.append(f"| MediaPipe + recadrage + {arch} | "
                         f"{r['pipeline_recadrage_main_ms']:.1f} | "
                         f"{r['pipeline_recadrage_main_fps']:.1f} |")
            lines.append(f"| {arch} seul (image entière) | {r['cnn_seul_ms']:.1f} | "
                         f"{r['cnn_seul_fps']:.1f} |")
    text = "\n".join(lines)
    (out / "comparaison.md").write_text(text, encoding="utf-8")
    log.info("\n%s", text)


# ================================================================= point d'entrée
def run(mode, args):
    if mode == "compare":
        return run_compare(args)
    if mode == "benchmark":
        return run_benchmark(args)
    ctx = build_context(args)
    out = Path(args.output_path)
    steps = (["extract", "eval_mlp", "eval_cnn", "ablation", "robustness"]
             if mode == "all" else [mode])
    for step in steps:
        if step == "extract":
            run_extract(ctx, args)
        elif step == "eval_mlp":
            run_lopo(ctx, args, "mlp", out / "eval_mlp")
        elif step == "eval_cnn":
            run_lopo(ctx, args, "cnn", out / "eval_cnn")
        elif step == "ablation":
            run_ablation(ctx, args)
        elif step == "robustness":
            run_robustness(ctx, args)
        elif step == "train_final":
            run_train_final(ctx, args)
    if mode == "all":
        run_benchmark(args)
        run_compare(args)
