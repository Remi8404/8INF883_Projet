"""Modèles : MLP sur points-clés et CNN pré-entraîné (transfer learning / fine-tuning)."""
import torch
import torch.nn as nn
from torchvision import models


class LandmarkMLP(nn.Module):
    """Petit MLP : 63 entrées (21 points x 3) -> classes. Renvoie des logits (pas de Softmax)."""

    def __init__(self, in_dim=63, n_classes=10, hidden=(128, 64), dropout=0.3):
        super().__init__()
        self.n_classes = n_classes
        layers, d = [], in_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        layers.append(nn.Linear(d, n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def build_cnn(arch, n_classes, pretrained=True):
    """Retourne (modèle, groupes de paramètres) avec les groupes 'head' et 'last'."""
    if arch == "resnet18":
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        m = models.resnet18(weights=weights)
        m.fc = nn.Linear(m.fc.in_features, n_classes)
        groups = {"head": list(m.fc.parameters()), "last": list(m.layer4.parameters())}
    elif arch == "mobilenet_v3_small":
        weights = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        m = models.mobilenet_v3_small(weights=weights)
        m.classifier[3] = nn.Linear(m.classifier[3].in_features, n_classes)
        groups = {"head": list(m.classifier[3].parameters()),
                  "last": list(m.features[-3:].parameters()) + list(m.classifier[0].parameters())}
    else:
        raise ValueError(f"Architecture inconnue : {arch}")
    return m, groups


def save_checkpoint(path, model, meta):
    torch.save({"state_dict": model.state_dict(), "meta": meta}, path)


def load_checkpoint(path, device):
    ckpt = torch.load(path, map_location=device, weights_only=True)
    meta = ckpt["meta"]
    k = len(meta["class_names"])
    if meta["method"] == "mlp":
        model = LandmarkMLP(63, k, tuple(meta["hidden"]), meta["dropout"])
    else:
        model, _ = build_cnn(meta["arch"], k, pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), meta
