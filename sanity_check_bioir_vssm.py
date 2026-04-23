import os
import json
import csv
import random
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from torchvision.utils import save_image

from MambaRobustness.classification.models import build_vssm_models_
from MambaRobustness.classification.attacks.fgsm import FGSM
from net.model import BioIR


# =========================================================
# CONFIG
# =========================================================
DATA_DIR = "/storage/d23032/imagenet"
LABELS_JSON = "/storage/d23032/wrn_BioIr/labels.json"

INPUT_SIZE = 224
BATCH_SIZE = 1                 # keep 1 for per-sample saving/debugging
NUM_WORKERS = 2
NUM_SAMPLES = 15
RANDOM_SEED = 42

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

VSSM_MODEL_NAME = "vssm_tiny"
VSSM_CKPT = "/storage/d23032/wrn_BioIr/MambaRobustness/pretrained_weights/vmamba_tiny_e292.pth"

BIOIR_CKPT = "/storage/d23032/wrn_BioIr/bioir_clean_output_ddp_0123/checkpoints/epochepoch=04-val_lossval_loss=0.000020_sigma=0.5.ckpt"

EPS_PIXELS = 4  # choose 2 / 4 / 8 etc.

OUT_DIR = "/storage/d23032/wrn_BioIr/sanity_bioir_vssm"
SAVE_DIFF_IMAGES = True


# =========================================================
# NORMALIZATION HELPERS
# =========================================================
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def normalize_imagenet(x: torch.Tensor) -> torch.Tensor:
    mean = IMAGENET_MEAN.to(x.device, x.dtype)
    std = IMAGENET_STD.to(x.device, x.dtype)
    return (x - mean) / std


def denormalize_imagenet(x: torch.Tensor) -> torch.Tensor:
    mean = IMAGENET_MEAN.to(x.device, x.dtype)
    std = IMAGENET_STD.to(x.device, x.dtype)
    return x * std + mean


def clamp_01(x: torch.Tensor) -> torch.Tensor:
    return torch.clamp(x, 0.0, 1.0)


# =========================================================
# LABEL JSON + SUBSET HELPERS
# =========================================================
def load_labels_json(labels_json_path):
    with open(labels_json_path, "r") as f:
        data = json.load(f)

    class_names = []

    if isinstance(data, list):
        for item in data:
            if isinstance(item, str):
                class_names.append(item)
            elif isinstance(item, dict):
                for key in ["class_name", "folder", "synset", "wnid", "id"]:
                    if key in item and isinstance(item[key], str):
                        class_names.append(item[key])
                        break
    elif isinstance(data, dict):
        if "classes" in data and isinstance(data["classes"], list):
            class_names.extend([x for x in data["classes"] if isinstance(x, str)])
        elif "labels" in data and isinstance(data["labels"], list):
            class_names.extend([x for x in data["labels"] if isinstance(x, str)])
        else:
            class_names.extend([k for k in data.keys() if isinstance(k, str)])

    class_names = sorted(set(class_names))
    if not class_names:
        raise ValueError(f"Could not parse class names from {labels_json_path}")

    return set(class_names)


def make_subset(dataset, allowed_classes):
    selected_indices = []
    idx_to_class = {v: k for k, v in dataset.class_to_idx.items()}

    for i, (_, class_idx) in enumerate(dataset.samples):
        class_name = idx_to_class[class_idx]
        if class_name in allowed_classes:
            selected_indices.append(i)

    if len(selected_indices) == 0:
        raise ValueError("No validation samples matched labels.json classes.")

    return Subset(dataset, selected_indices)


# =========================================================
# DATASET
# IMPORTANT:
# We keep images in [0,1] here.
# We normalize only before VSSM.
# =========================================================
def get_imagenet100_subset_raw():
    val_dir = os.path.join(DATA_DIR, "val")
    if not os.path.isdir(val_dir):
        raise FileNotFoundError(f"Missing val dir: {val_dir}")

    raw_tf = transforms.Compose([
        transforms.Resize(int(INPUT_SIZE * 256 / 224)),
        transforms.CenterCrop(INPUT_SIZE),
        transforms.ToTensor(),   # NO normalize here
    ])

    full_val = datasets.ImageFolder(val_dir, transform=raw_tf)
    allowed_classes = load_labels_json(LABELS_JSON)
    subset = make_subset(full_val, allowed_classes)

    return subset, full_val


def build_random_subset_loader(dataset, num_samples=20, seed=42):
    random.seed(seed)
    indices = list(range(len(dataset)))
    chosen = random.sample(indices, min(num_samples, len(indices)))
    small_subset = Subset(dataset, chosen)

    loader = DataLoader(
        small_subset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE == "cuda"),
    )
    return loader, chosen


# =========================================================
# MODELS
# =========================================================
class BioIRModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = BioIR()

    def forward(self, x):
        return self.model(x)


def load_vssm(device):
    model = build_vssm_models_(cfg=VSSM_MODEL_NAME, ckpt=False)

    ckpt = torch.load(VSSM_CKPT, map_location="cpu", weights_only=False)
    if "model" in ckpt:
        state_dict = ckpt["model"]
    elif "model_ema" in ckpt:
        state_dict = ckpt["model_ema"]
    else:
        state_dict = ckpt

    msg = model.load_state_dict(state_dict, strict=False)
    print("VSSM checkpoint load info:", msg, flush=True)

    model = model.to(device)
    model.eval()
    return model


def load_bioir(device):
    purifier = BioIRModel().to(device)

    state = torch.load(BIOIR_CKPT, map_location=device)
    if "state_dict" in state:
        purifier.load_state_dict(state["state_dict"])
    else:
        purifier.load_state_dict(state)

    purifier.eval()
    return purifier


# =========================================================
# ATTACK
# We attack VSSM on normalized input, but keep actual images in [0,1].
# =========================================================
class NormalizedVictimWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x_01):
        x_norm = normalize_imagenet(x_01)
        return self.model(x_norm)


def build_fgsm_attack(victim_model, eps_pixels):
    if eps_pixels <= 0:
        return None
    eps = eps_pixels / 255.0
    wrapped = NormalizedVictimWrapper(victim_model)
    atk = FGSM(wrapped, eps=eps)
    return atk


# =========================================================
# UTILITIES
# =========================================================
def l2_logits(a: torch.Tensor, b: torch.Tensor) -> float:
    return torch.norm(a - b, p=2, dim=1).mean().item()


def mean_abs_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    return torch.mean(torch.abs(a - b)).item()


def get_top1_and_conf(logits: torch.Tensor):
    probs = torch.softmax(logits, dim=1)
    conf, pred = probs.max(dim=1)
    return pred.item(), conf.item()


def save_tensor_image(x_01: torch.Tensor, path: str):
    x_01 = clamp_01(x_01.detach().cpu())
    save_image(x_01, path)


def save_diff_map(a: torch.Tensor, b: torch.Tensor, path: str, amplify=8.0):
    diff = torch.abs(a - b)
    diff = diff / (diff.max() + 1e-8)
    diff = clamp_01(diff * amplify)
    save_image(diff.detach().cpu(), path)


# =========================================================
# MAIN SANITY CHECK
# =========================================================
def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    img_dir = os.path.join(OUT_DIR, "images")
    os.makedirs(img_dir, exist_ok=True)

    print("=" * 80)
    print(f"Device        : {DEVICE}")
    print(f"Num samples   : {NUM_SAMPLES}")
    print(f"FGSM eps      : {EPS_PIXELS}/255")
    print(f"Output dir    : {OUT_DIR}")
    print("=" * 80)

    subset_raw, full_val = get_imagenet100_subset_raw()
    loader, chosen_indices = build_random_subset_loader(
        subset_raw,
        num_samples=NUM_SAMPLES,
        seed=RANDOM_SEED
    )

    print(f"ImageNet100 subset size : {len(subset_raw)}")
    print(f"Chosen subset indices   : {chosen_indices}")

    victim = load_vssm(DEVICE)
    purifier = load_bioir(DEVICE)
    attack = build_fgsm_attack(victim, EPS_PIXELS)

    idx_to_class = {v: k for k, v in full_val.class_to_idx.items()}

    csv_path = os.path.join(OUT_DIR, f"sanity_results_eps_{EPS_PIXELS}.csv")
    rows = []

    for i, (x, y) in enumerate(loader):
        x = x.to(DEVICE)   # [0,1]
        y = y.to(DEVICE)

        sample_id = f"sample_{i:03d}"
        true_class_idx = y.item()
        true_class_name = idx_to_class[true_class_idx]

        # -------------------------
        # clean logits
        # -------------------------
        with torch.no_grad():
            logits_clean = victim(normalize_imagenet(x))
            pred_clean, conf_clean = get_top1_and_conf(logits_clean)

        # -------------------------
        # adversarial image
        # attack works on [0,1] via wrapped victim
        # -------------------------
        if attack is not None:
            with torch.enable_grad():
                x_adv = attack(x, y).detach()
        else:
            x_adv = x.clone()

        x_adv = clamp_01(x_adv)

        # -------------------------
        # purified image
        # IMPORTANT:
        # BioIR is fed [0,1] image.
        # Then VSSM receives normalized output.
        # -------------------------
        with torch.no_grad():
            x_pur = purifier(x_adv)
            x_pur = clamp_01(x_pur)

            logits_adv = victim(normalize_imagenet(x_adv))
            logits_pur = victim(normalize_imagenet(x_pur))

            pred_adv, conf_adv = get_top1_and_conf(logits_adv)
            pred_pur, conf_pur = get_top1_and_conf(logits_pur)

        # -------------------------
        # pixel diffs
        # -------------------------
        mad_adv_clean = mean_abs_diff(x_adv, x)
        mad_pur_adv = mean_abs_diff(x_pur, x_adv)
        mad_pur_clean = mean_abs_diff(x_pur, x)

        # -------------------------
        # logits diffs
        # -------------------------
        logits_adv_vs_clean = l2_logits(logits_adv, logits_clean)
        logits_pur_vs_clean = l2_logits(logits_pur, logits_clean)
        logits_pur_vs_adv = l2_logits(logits_pur, logits_adv)

        # -------------------------
        # correctness
        # -------------------------
        clean_correct = int(pred_clean == y.item())
        adv_correct = int(pred_adv == y.item())
        pur_correct = int(pred_pur == y.item())

        # -------------------------
        # save images
        # -------------------------
        sample_dir = os.path.join(img_dir, sample_id)
        os.makedirs(sample_dir, exist_ok=True)

        save_tensor_image(x[0], os.path.join(sample_dir, "clean.png"))
        save_tensor_image(x_adv[0], os.path.join(sample_dir, "adv.png"))
        save_tensor_image(x_pur[0], os.path.join(sample_dir, "purified.png"))

        if SAVE_DIFF_IMAGES:
            save_diff_map(x_adv[0], x[0], os.path.join(sample_dir, "diff_adv_vs_clean.png"))
            save_diff_map(x_pur[0], x_adv[0], os.path.join(sample_dir, "diff_pur_vs_adv.png"))
            save_diff_map(x_pur[0], x[0], os.path.join(sample_dir, "diff_pur_vs_clean.png"))

        # -------------------------
        # row for CSV
        # -------------------------
        row = {
            "sample_id": sample_id,
            "true_label_idx": y.item(),
            "true_class_name": true_class_name,

            "pred_clean": pred_clean,
            "conf_clean": conf_clean,
            "clean_correct": clean_correct,

            "pred_adv": pred_adv,
            "conf_adv": conf_adv,
            "adv_correct": adv_correct,

            "pred_pur": pred_pur,
            "conf_pur": conf_pur,
            "pur_correct": pur_correct,

            "mean_abs_xadv_minus_x": mad_adv_clean,
            "mean_abs_xpur_minus_xadv": mad_pur_adv,
            "mean_abs_xpur_minus_x": mad_pur_clean,

            "logits_l2_adv_vs_clean": logits_adv_vs_clean,
            "logits_l2_pur_vs_clean": logits_pur_vs_clean,
            "logits_l2_pur_vs_adv": logits_pur_vs_adv,
        }
        rows.append(row)

        print(
            f"[{i+1:02d}/{NUM_SAMPLES}] "
            f"true={y.item()} clean={pred_clean} adv={pred_adv} pur={pred_pur} | "
            f"|xadv-x|={mad_adv_clean:.6f}, |xpur-xadv|={mad_pur_adv:.6f}, |xpur-x|={mad_pur_clean:.6f}"
        )

    # -------------------------
    # CSV save
    # -------------------------
    fieldnames = list(rows[0].keys()) if rows else []
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    # -------------------------
    # summary
    # -------------------------
    if rows:
        avg_adv_clean = sum(r["mean_abs_xadv_minus_x"] for r in rows) / len(rows)
        avg_pur_adv = sum(r["mean_abs_xpur_minus_xadv"] for r in rows) / len(rows)
        avg_pur_clean = sum(r["mean_abs_xpur_minus_x"] for r in rows) / len(rows)

        clean_acc = 100.0 * sum(r["clean_correct"] for r in rows) / len(rows)
        adv_acc = 100.0 * sum(r["adv_correct"] for r in rows) / len(rows)
        pur_acc = 100.0 * sum(r["pur_correct"] for r in rows) / len(rows)

        print("\n" + "=" * 80)
        print("SUMMARY")
        print("=" * 80)
        print(f"Clean accuracy on {len(rows)} samples   : {clean_acc:.2f}%")
        print(f"Adv accuracy on {len(rows)} samples     : {adv_acc:.2f}%")
        print(f"Pur accuracy on {len(rows)} samples     : {pur_acc:.2f}%")
        print(f"Mean |x_adv - x|                        : {avg_adv_clean:.6f}")
        print(f"Mean |x_pur - x_adv|                    : {avg_pur_adv:.6f}")
        print(f"Mean |x_pur - x|                        : {avg_pur_clean:.6f}")
        print(f"CSV saved to                            : {csv_path}")
        print(f"Images saved to                         : {img_dir}")
        print("=" * 80)


if __name__ == "__main__":
    main()