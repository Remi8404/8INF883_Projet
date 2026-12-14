"""Graphiques et dessin des points-clés."""
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .data import load_pil

HAND_CONNECTIONS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9),
                    (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16),
                    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]


def draw_hand(frame_bgr, landmarks_iso):
    """Dessine le squelette de la main (coordonnées isotropes -> pixels)."""
    h, w = frame_bgr.shape[:2]
    s = max(h, w)
    pts = (landmarks_iso[:, :2] * s).astype(int)
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame_bgr, tuple(pts[a]), tuple(pts[b]), (0, 255, 0), 2)
    for p in pts:
        cv2.circle(frame_bgr, tuple(p), 3, (0, 0, 255), -1)
    return frame_bgr


def plot_history(history, path, title=""):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, key, name in ((axes[0], "loss", "Perte"), (axes[1], "acc", "Exactitude")):
        ax.plot(history[f"train_{key}"], label="entraînement")
        if history.get(f"val_{key}"):
            ax.plot(history[f"val_{key}"], label="validation")
        ax.set_xlabel("Époque")
        ax.set_ylabel(name)
        ax.legend()
        ax.grid(alpha=0.3)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_confusion_matrix(cm, class_names, path, title=""):
    cm = np.asarray(cm)
    k = len(class_names)
    labels_x = list(class_names)
    if cm.shape[1] > k and cm[:, k].sum() > 0:
        labels_x.append("aucune main")
    else:
        cm = cm[:, :k]
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    size = max(6, 0.55 * len(labels_x) + 3)
    fig, ax = plt.subplots(figsize=(size, size * 0.9))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels_x)))
    ax.set_xticklabels(labels_x, rotation=90)
    ax.set_yticks(range(k))
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Prédit")
    ax.set_ylabel("Réel")
    ax.set_title(title)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if cm[i, j] > 0:
                ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=8,
                        color="white" if norm[i, j] > 0.5 else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_errors(paths, y_true, y_pred, class_names, path, max_n=24, cols=6):
    """Grille d'exemples mal classés (analyse qualitative des erreurs)."""
    wrong = np.where(np.asarray(y_true) != np.asarray(y_pred))[0][:max_n]
    if len(wrong) == 0:
        return
    rows = int(np.ceil(len(wrong) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(2.2 * cols, 2.5 * rows))
    axes = np.atleast_2d(axes)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, i in zip(axes.ravel(), wrong):
        ax.imshow(load_pil(paths[i]))
        pred = class_names[y_pred[i]] if y_pred[i] >= 0 else "aucune main"
        ax.set_title(f"réel : {class_names[y_true[i]]}\nprédit : {pred}", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_grouped_bars(series, categories, ylabel, title, path):
    """series : {nom_série: [valeurs par catégorie]}."""
    fig, ax = plt.subplots(figsize=(max(7, 0.9 * len(categories) + 2), 4.5))
    width = 0.8 / max(len(series), 1)
    x = np.arange(len(categories))
    for i, (name, vals) in enumerate(series.items()):
        ax.bar(x + i * width - 0.4 + width / 2, vals, width, label=name)
    ax.set_xticks(x)
    ax.set_xticklabels(categories, rotation=45, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, 1.05)
    ax.set_title(title)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
