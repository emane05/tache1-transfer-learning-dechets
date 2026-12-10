# =====================================================================
# TÂCHE 1 : Classification d'images par Transfer Learning (PyTorch)
# Modèles comparés : ResNet50, EfficientNet-B0, MobileNetV3-Large
# Stratégie : (1) Feature extraction  ->  (2) Fine-tuning
# Métriques : Accuracy, Top-5, Precision, Recall, F1 (macro/weighted),
#             IoU par classe + mIoU, matrice de confusion, courbes
# À utiliser dans Google Colab (GPU) : chaque bloc "# %%" = une cellule
# =====================================================================

# %% 0. Installation / imports
# !pip install -q scikit-learn seaborn pandas matplotlib

import os, time, json, random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms, models
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             classification_report, confusion_matrix)
import matplotlib.pyplot as plt
import seaborn as sns

# %% 1. Configuration  (À ADAPTER)
CFG = {
    "DATA_DIR": "/content/dataset",   # dossier avec 1 sous-dossier par classe
    "OUT_DIR": "/content/resultats_tache1",
    "IMG_SIZE": 224,
    "BATCH_SIZE": 32,
    "EPOCHS_HEAD": 5,       # phase 1 : on entraîne seulement la tête
    "EPOCHS_FT": 10,        # phase 2 : fine-tuning de tout le réseau
    "LR_HEAD": 1e-3,
    "LR_FT": 1e-4,
    "SEED": 42,
    "MODELS": ["resnet50", "efficientnet_b0", "mobilenet_v3_large"],
}
os.makedirs(CFG["OUT_DIR"], exist_ok=True)

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)
set_seed(CFG["SEED"])
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device :", device)

# %% 2. Données : split stratifié train/val/test = 70/15/15
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]   # stats ImageNet
S = CFG["IMG_SIZE"]
train_tf = transforms.Compose([
    transforms.RandomResizedCrop(S, scale=(0.7, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(0.2, 0.2, 0.2),
    transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
eval_tf = transforms.Compose([
    transforms.Resize(int(S * 1.14)), transforms.CenterCrop(S),
    transforms.ToTensor(), transforms.Normalize(MEAN, STD)])

full_train = datasets.ImageFolder(CFG["DATA_DIR"], transform=train_tf)
full_eval = datasets.ImageFolder(CFG["DATA_DIR"], transform=eval_tf)
class_names = full_train.classes
n_classes = len(class_names)
targets = np.array(full_train.targets)
idx = np.arange(len(targets))

tr_idx, tmp_idx = train_test_split(idx, test_size=0.30, stratify=targets,
                                   random_state=CFG["SEED"])
va_idx, te_idx = train_test_split(tmp_idx, test_size=0.50,
                                  stratify=targets[tmp_idx],
                                  random_state=CFG["SEED"])
print(f"{n_classes} classes | train={len(tr_idx)} val={len(va_idx)} test={len(te_idx)}")

kw = dict(batch_size=CFG["BATCH_SIZE"], num_workers=2, pin_memory=True)
train_loader = DataLoader(Subset(full_train, tr_idx), shuffle=True, **kw)
val_loader = DataLoader(Subset(full_eval, va_idx), shuffle=False, **kw)
test_loader = DataLoader(Subset(full_eval, te_idx), shuffle=False, **kw)

# Distribution des classes (à mettre dans le rapport)
pd.Series(targets).map(lambda i: class_names[i]).value_counts().plot(
    kind="bar", figsize=(10, 4), title="Distribution des classes")
plt.tight_layout(); plt.savefig(f"{CFG['OUT_DIR']}/distribution_classes.png", dpi=150)
plt.show()

# %% 3. Construction des modèles
def build_model(name, n_classes):
    if name == "resnet50":
        m = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        m.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(m.fc.in_features, n_classes))
        head = m.fc
    elif name == "efficientnet_b0":
        m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, n_classes)
        head = m.classifier
    elif name == "mobilenet_v3_large":
        m = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.DEFAULT)
        m.classifier[3] = nn.Linear(m.classifier[3].in_features, n_classes)
        head = m.classifier
    else:
        raise ValueError(name)
    return m, head

def set_trainable(model, head, only_head):
    for p in model.parameters():
        p.requires_grad = not only_head
    if only_head:
        for p in head.parameters():
            p.requires_grad = True

# %% 4. Entraînement / évaluation
def run_epoch(model, loader, criterion, optimizer=None, scaler=None):
    train = optimizer is not None
    model.train(train)
    tot_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            with torch.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                out = model(x)
                loss = criterion(out, y)
            if train:
                optimizer.zero_grad()
                scaler.scale(loss).backward()
                scaler.step(optimizer); scaler.update()
            tot_loss += loss.item() * x.size(0)
            correct += (out.argmax(1) == y).sum().item()
            n += x.size(0)
    return tot_loss / n, correct / n

def fit(model, head, name):
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))
    hist = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_acc, best_path = 0.0, f"{CFG['OUT_DIR']}/{name}_best.pt"

    phases = [("HEAD", True, CFG["EPOCHS_HEAD"], CFG["LR_HEAD"]),
              ("FINE-TUNING", False, CFG["EPOCHS_FT"], CFG["LR_FT"])]
    for phase, only_head, epochs, lr in phases:
        set_trainable(model, head, only_head)
        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        for ep in range(epochs):
            tl, ta = run_epoch(model, train_loader, criterion, optimizer, scaler)
            vl, va = run_epoch(model, val_loader, criterion)
            sched.step()
            for k, v in zip(hist, [tl, vl, ta, va]):
                hist[k].append(v)
            if va > best_acc:
                best_acc = va; torch.save(model.state_dict(), best_path)
            print(f"[{name}|{phase}] ep {ep+1}/{epochs} "
                  f"loss {tl:.3f}/{vl:.3f} acc {ta:.3f}/{va:.3f}")
    model.load_state_dict(torch.load(best_path))
    return hist

@torch.no_grad()
def predict(model, loader):
    model.eval(); ys, preds, probs = [], [], []
    for x, y in loader:
        out = model(x.to(device)).softmax(1).cpu()
        probs.append(out.numpy()); preds.append(out.argmax(1).numpy()); ys.append(y.numpy())
    return np.concatenate(ys), np.concatenate(preds), np.concatenate(probs)

def compute_metrics(y, p, probs, name):
    acc = accuracy_score(y, p)
    pm, rm, fm, _ = precision_recall_fscore_support(y, p, average="macro", zero_division=0)
    _, _, fw, _ = precision_recall_fscore_support(y, p, average="weighted", zero_division=0)
    cm = confusion_matrix(y, p, labels=range(n_classes))
    tp = np.diag(cm); fp = cm.sum(0) - tp; fn = cm.sum(1) - tp
    iou = tp / np.maximum(tp + fp + fn, 1)       # IoU (Jaccard) par classe
    top5 = None
    if n_classes >= 5:
        top5 = np.mean([y[i] in np.argsort(probs[i])[-5:] for i in range(len(y))])
    res = {"model": name, "accuracy": acc, "top5_acc": top5,
           "precision_macro": pm, "recall_macro": rm,
           "f1_macro": fm, "f1_weighted": fw, "mIoU": iou.mean()}
    return res, cm, iou

def save_plots(name, hist, cm, iou):
    out = CFG["OUT_DIR"]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(hist["train_loss"], label="train"); ax[0].plot(hist["val_loss"], label="val")
    ax[0].set_title(f"{name} - Loss"); ax[0].legend()
    ax[1].plot(hist["train_acc"], label="train"); ax[1].plot(hist["val_acc"], label="val")
    ax[1].set_title(f"{name} - Accuracy"); ax[1].legend()
    for a in ax:
        a.axvline(CFG["EPOCHS_HEAD"] - 0.5, color="gray", ls="--")  # début fine-tuning
        a.set_xlabel("Epoch")
    plt.tight_layout(); plt.savefig(f"{out}/{name}_courbes.png", dpi=150); plt.show()

    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    plt.figure(figsize=(max(6, n_classes * 0.6), max(5, n_classes * 0.5)))
    sns.heatmap(cmn, annot=n_classes <= 15, fmt=".2f", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names)
    plt.title(f"{name} - Matrice de confusion (normalisée)")
    plt.xlabel("Prédit"); plt.ylabel("Réel"); plt.tight_layout()
    plt.savefig(f"{out}/{name}_confusion.png", dpi=150); plt.show()

# %% 5. Boucle sur les modèles
all_results = []
for name in CFG["MODELS"]:
    print("\n" + "=" * 60 + f"\n  {name}\n" + "=" * 60)
    set_seed(CFG["SEED"])
    model, head = build_model(name, n_classes)
    model = model.to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6

    t0 = time.time()
    hist = fit(model, head, name)
    train_time = time.time() - t0

    t0 = time.time()
    y, p, probs = predict(model, test_loader)
    infer_ms = (time.time() - t0) / len(y) * 1000

    res, cm, iou = compute_metrics(y, p, probs, name)
    res.update({"params_M": round(n_params, 1),
                "train_time_min": round(train_time / 60, 1),
                "infer_ms_per_img": round(infer_ms, 2)})
    all_results.append(res)

    print(classification_report(y, p, target_names=class_names, digits=3, zero_division=0))
    rep = pd.DataFrame(classification_report(y, p, target_names=class_names,
                                             output_dict=True, zero_division=0)).T
    rep["IoU"] = list(iou) + [np.nan] * (len(rep) - n_classes)
    rep.to_csv(f"{CFG['OUT_DIR']}/{name}_rapport_classes.csv")
    save_plots(name, hist, cm, iou)

    del model; torch.cuda.empty_cache()

# %% 6. Tableau comparatif final (à copier dans le rapport et la PPT)
df = pd.DataFrame(all_results).round(4)
df.to_csv(f"{CFG['OUT_DIR']}/comparaison_modeles.csv", index=False)
print(df.to_string(index=False))

df.set_index("model")[["accuracy", "f1_macro", "mIoU"]].plot(
    kind="bar", figsize=(8, 4), ylim=(0, 1), title="Comparaison des modèles (test)")
plt.tight_layout(); plt.savefig(f"{CFG['OUT_DIR']}/comparaison_modeles.png", dpi=150)
plt.show()

# %% 7. (Bonus) Exemples de prédictions du meilleur modèle
best = df.sort_values("f1_macro", ascending=False).iloc[0]["model"]
model, _ = build_model(best, n_classes)
model.load_state_dict(torch.load(f"{CFG['OUT_DIR']}/{best}_best.pt")); model.to(device).eval()
inv = transforms.Normalize([-m / s for m, s in zip(MEAN, STD)], [1 / s for s in STD])
x, y = next(iter(test_loader))
with torch.no_grad():
    pred = model(x.to(device)).argmax(1).cpu()
fig, axs = plt.subplots(2, 4, figsize=(14, 7))
for i, a in enumerate(axs.ravel()):
    a.imshow(inv(x[i]).permute(1, 2, 0).clamp(0, 1))
    ok = pred[i] == y[i]
    a.set_title(f"Réel: {class_names[y[i]]}\nPrédit: {class_names[pred[i]]}",
                color="green" if ok else "red", fontsize=9)
    a.axis("off")
plt.tight_layout(); plt.savefig(f"{CFG['OUT_DIR']}/{best}_exemples.png", dpi=150); plt.show()
print("Meilleur modèle :", best, "| Résultats dans", CFG["OUT_DIR"])
