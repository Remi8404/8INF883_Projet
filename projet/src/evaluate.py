"""Métriques d'évaluation. Convention : prédiction -1 = aucune main détectée (compte comme erreur)."""
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, f1_score


def compute_metrics(y_true, y_pred, class_names):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    k = len(class_names)
    labels = list(range(k))
    detected = y_pred >= 0
    cm = confusion_matrix(y_true, y_pred, labels=labels + [-1])[:k]  # (K, K+1)
    rep = classification_report(y_true, y_pred, labels=labels, target_names=class_names,
                                output_dict=True, zero_division=0)
    per_class = {c: {"precision": rep[c]["precision"], "recall": rep[c]["recall"],
                     "f1": rep[c]["f1-score"], "support": int(rep[c]["support"])}
                 for c in class_names}
    acc_det = float((y_true[detected] == y_pred[detected]).mean()) if detected.any() else 0.0
    return {
        "n": int(len(y_true)),
        "accuracy": float((y_true == y_pred).mean()),
        "f1_macro": float(f1_score(y_true, y_pred, labels=labels, average="macro",
                                   zero_division=0)),
        "precision_macro": float(rep["macro avg"]["precision"]),
        "recall_macro": float(rep["macro avg"]["recall"]),
        "detection_rate": float(detected.mean()),
        "accuracy_on_detected": acc_det,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def top_confusions(cm, class_names, k=8):
    """Erreurs les plus fréquentes (vrai -> prédit)."""
    cm = np.asarray(cm)
    n = len(class_names)
    pairs = []
    for i in range(n):
        support = max(int(cm[i].sum()), 1)
        for j in range(n):
            if i != j and cm[i, j] > 0:
                pairs.append({"vrai": class_names[i], "predit": class_names[j],
                              "n": int(cm[i, j]), "taux": float(cm[i, j] / support)})
    pairs.sort(key=lambda d: -d["n"])
    return pairs[:k]


def similar_pairs(cm, class_names, k=8):
    """Paires de lettres qui se ressemblent (confusions cumulées dans les deux sens)."""
    cm = np.asarray(cm)
    n = len(class_names)
    pairs = []
    for i in range(n):
        for j in range(i + 1, n):
            total = int(cm[i, j] + cm[j, i])
            if total > 0:
                pairs.append({"lettres": [class_names[i], class_names[j]], "n": total})
    pairs.sort(key=lambda d: -d["n"])
    return pairs[:k]
