"""Entraînement et prédiction : MLP sur points-clés, CNN pré-entraîné."""
import copy
import logging
import time

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from .config import IMAGENET_MEAN, IMAGENET_STD
from .features import augment_landmarks, normalize_landmarks
from .models import LandmarkMLP, build_cnn
from .utils import set_seed

log = logging.getLogger("projet")


# ================================================================= MLP
def train_mlp(raw_train, y_train, raw_val, y_val, n_classes, args, device, seed, level, augment):
    """Entraîne le MLP. Sélection du meilleur modèle sur la perte de validation (si présente).

    Retourne (modèle, historique, meilleure époque, durée en secondes).
    """
    set_seed(seed)
    rng = np.random.default_rng(seed)
    model = LandmarkMLP(63, n_classes, tuple(args.mlp_hidden), args.mlp_dropout).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=args.mlp_lr, weight_decay=args.mlp_wd)
    loss_function = nn.CrossEntropyLoss()

    n = len(y_train)
    y_tr = torch.from_numpy(np.asarray(y_train)).long().to(device)
    x_static = torch.from_numpy(normalize_landmarks(raw_train, level)).to(device)
    has_val = raw_val is not None and len(raw_val) > 0
    if has_val:
        x_val = torch.from_numpy(normalize_landmarks(raw_val, level)).to(device)
        y_val_t = torch.from_numpy(np.asarray(y_val)).long().to(device)

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_loss, best_state, best_epoch, wait = float("inf"), None, 0, 0
    start = time.perf_counter()
    for epoch in range(1, args.mlp_epochs + 1):
        if augment:  # nouvelle version augmentée du jeu à chaque époque
            x_epoch = torch.from_numpy(
                normalize_landmarks(augment_landmarks(raw_train, rng), level)).to(device)
        else:
            x_epoch = x_static
        model.train()
        perm = torch.from_numpy(rng.permutation(n)).to(device)
        total, correct, seen = 0.0, 0, 0
        for i in range(0, n, args.mlp_batch):
            idx = perm[i:i + args.mlp_batch]
            if len(idx) < 2:  # BatchNorm1d exige au moins 2 exemples
                continue
            logits = model(x_epoch[idx])
            loss = loss_function(logits, y_tr[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(idx)
            correct += (logits.argmax(1) == y_tr[idx]).sum().item()
            seen += len(idx)
        history["train_loss"].append(total / max(seen, 1))
        history["train_acc"].append(correct / max(seen, 1))
        if has_val:
            model.eval()
            with torch.no_grad():
                lv = model(x_val)
                vloss = loss_function(lv, y_val_t).item()
                vacc = (lv.argmax(1) == y_val_t).float().mean().item()
            history["val_loss"].append(vloss)
            history["val_acc"].append(vacc)
            if vloss < best_loss - 1e-4:
                best_loss, best_epoch, wait = vloss, epoch, 0
                best_state = copy.deepcopy(model.state_dict())
            else:
                wait += 1
                if wait >= args.mlp_patience:
                    break
    if has_val and best_state is not None:
        model.load_state_dict(best_state)
    else:
        best_epoch = len(history["train_loss"])
    return model, history, best_epoch, time.perf_counter() - start


@torch.no_grad()
def predict_mlp(model, raw, detected, level, device):
    """Retourne (prédictions, probabilités). Prédiction = -1 si aucune main détectée."""
    model.eval()
    n = len(raw)
    probs = np.zeros((n, model.n_classes), dtype=np.float32)
    pred = np.full(n, -1, dtype=int)
    idx = np.where(detected)[0]
    if len(idx):
        x = torch.from_numpy(normalize_landmarks(raw[idx], level)).to(device)
        p = torch.softmax(model(x), dim=1).cpu().numpy()
        probs[idx] = p
        pred[idx] = p.argmax(1)
    return pred, probs


# ================================================================= CNN
def get_transforms(size):
    normalize = transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(size, scale=(0.75, 1.0), ratio=(0.9, 1.1)),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05),
        transforms.ToTensor(), normalize])
    eval_tf = transforms.Compose([
        transforms.Resize((size, size)), transforms.ToTensor(), normalize])
    return train_tf, eval_tf


class ImageDataset(Dataset):
    def __init__(self, images, labels, transform):
        self.images, self.labels, self.transform = images, labels, transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        return self.transform(self.images[i]), int(self.labels[i])


def _configure_stage(model, groups, stage, args):
    for p in model.parameters():
        p.requires_grad = False
    if stage == "head":
        param_groups = [{"params": groups["head"], "lr": args.cnn_lr_head}]
    elif stage == "finetune":
        param_groups = [{"params": groups["last"], "lr": args.cnn_lr_ft},
                        {"params": groups["head"], "lr": args.cnn_lr_head}]
    else:  # "scratch" : tout est entraîné
        param_groups = [{"params": list(model.parameters()), "lr": args.cnn_lr_head}]
    for g in param_groups:
        for p in g["params"]:
            p.requires_grad = True
    return optim.AdamW(param_groups, weight_decay=1e-4)


def _run_epoch(model, loader, loss_function, device, optimizer=None, freeze_bn=False):
    train = optimizer is not None
    model.train(train)
    if train and freeze_bn:  # BN gelées : moyennes mobiles d'ImageNet conservées
        for m in model.modules():
            if isinstance(m, nn.modules.batchnorm._BatchNorm):
                m.eval()
    total, correct, seen = 0.0, 0, 0
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = loss_function(out, y)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total += loss.item() * len(y)
            correct += (out.argmax(1) == y).sum().item()
            seen += len(y)
    return total / max(seen, 1), correct / max(seen, 1)


def train_cnn(images_train, y_train, images_val, y_val, n_classes, args, device, seed):
    """Transfer learning (tête seule) puis fine-tuning (dernier bloc + tête).

    Avec --no_pretrained : entraînement from scratch en une seule étape.
    Retourne (modèle, historique, meilleure époque, durée).
    """
    set_seed(seed)
    pretrained = not args.no_pretrained
    model, groups = build_cnn(args.cnn_arch, n_classes, pretrained=pretrained)
    model.to(device)
    train_tf, eval_tf = get_transforms(args.img_size)
    g = torch.Generator().manual_seed(seed)
    ds_train = ImageDataset(images_train, y_train, train_tf)
    drop_last = len(ds_train) % args.cnn_batch == 1
    loader_train = DataLoader(ds_train, batch_size=args.cnn_batch, shuffle=True,
                              generator=g, drop_last=drop_last)
    has_val = images_val is not None and len(images_val) > 0
    if has_val:
        loader_val = DataLoader(ImageDataset(images_val, y_val, eval_tf),
                                batch_size=args.cnn_batch, shuffle=False)
    loss_function = nn.CrossEntropyLoss()

    if pretrained:
        stages = [("head", args.cnn_epochs_head), ("finetune", args.cnn_epochs_ft)]
    else:
        stages = [("scratch", args.cnn_epochs_head + args.cnn_epochs_ft)]

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "stage": []}
    best_loss, best_state, best_epoch, epoch = float("inf"), None, 0, 0
    start = time.perf_counter()
    for stage, n_ep in stages:
        if n_ep <= 0:
            continue
        optimizer = _configure_stage(model, groups, stage, args)
        for _ in range(n_ep):
            epoch += 1
            tl, ta = _run_epoch(model, loader_train, loss_function, device, optimizer,
                                freeze_bn=(stage == "head"))
            history["train_loss"].append(tl)
            history["train_acc"].append(ta)
            history["stage"].append(stage)
            msg = f"  CNN [{stage}] époque {epoch} : perte={tl:.3f} acc={ta:.3f}"
            if has_val:
                vl, va = _run_epoch(model, loader_val, loss_function, device)
                history["val_loss"].append(vl)
                history["val_acc"].append(va)
                msg += f" | val perte={vl:.3f} acc={va:.3f}"
                if vl < best_loss:
                    best_loss, best_epoch = vl, epoch
                    best_state = copy.deepcopy(model.state_dict())
            log.info(msg)
    if has_val and best_state is not None:
        model.load_state_dict(best_state)
    else:
        best_epoch = epoch
    return model, history, best_epoch, time.perf_counter() - start


@torch.no_grad()
def predict_cnn(model, images, device, args, batch_size=64):
    """Retourne les probabilités (N, K)."""
    model.eval()
    _, eval_tf = get_transforms(args.img_size)
    outs = []
    for i in range(0, len(images), batch_size):
        x = torch.stack([eval_tf(im) for im in images[i:i + batch_size]]).to(device)
        outs.append(torch.softmax(model(x), dim=1).cpu().numpy())
    return np.concatenate(outs)
