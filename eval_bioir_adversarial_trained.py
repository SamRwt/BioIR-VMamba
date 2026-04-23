import os
import json
import csv
import argparse
from typing import Any, Set, List, Dict

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from tqdm import tqdm

try:
    from net.model import BioIR
except ImportError:
    from net.bioir import BioIR

from MambaRobustness.classification.models import build_vssm_models_
from MambaRobustness.classification.attacks.fgsm import FGSM
from MambaRobustness.classification.attacks.pgd import PGD


def load_labels_json(labels_json_path: str) -> Set[str]:
    with open(labels_json_path, "r") as f:
        data: Any = json.load(f)

    class_names: List[str] = []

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
        elif "labels" in data and isinstance(data["labels"] if "labels" in data else [], list):
            class_names.extend([x for x in data["labels"] if isinstance(x, str)])
        else:
            class_names.extend([k for k in data.keys() if isinstance(k, str)])

    class_names = sorted(set(class_names))
    if not class_names:
        raise ValueError(f"Could not parse class names from {labels_json_path}")
    return set(class_names)


def make_subset(dataset: datasets.ImageFolder, allowed_classes: Set[str]) -> Subset:
    selected_indices = []
    idx_to_class = {v: k for k, v in dataset.class_to_idx.items()}

    for i, (_, class_idx) in enumerate(dataset.samples):
        class_name = idx_to_class[class_idx]
        if class_name in allowed_classes:
            selected_indices.append(i)

    if len(selected_indices) == 0:
        raise ValueError("No validation samples matched labels.json classes.")

    return Subset(dataset, selected_indices)


def get_val_loader(data_dir, labels_json, image_size, batch_size, num_workers, device):
    val_dir = os.path.join(data_dir, "val")
    if not os.path.isdir(val_dir):
        raise FileNotFoundError(f"Missing val dir: {val_dir}")

    # LEGACY behavior: normalized in dataloader
    val_tf = transforms.Compose([
        transforms.Resize(int(image_size * 256 / 224)),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    full_val = datasets.ImageFolder(val_dir, transform=val_tf)
    allowed_classes = load_labels_json(labels_json)
    val_dataset = make_subset(full_val, allowed_classes)

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device == "cuda"),
    )
    return val_loader, val_dataset


def load_vssm(vssm_model_name: str, vssm_ckpt: str, device: str) -> nn.Module:
    model = build_vssm_models_(cfg=vssm_model_name, ckpt=False)

    ckpt = torch.load(vssm_ckpt, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and "model" in ckpt:
        state_dict = ckpt["model"]
    elif isinstance(ckpt, dict) and "model_ema" in ckpt:
        state_dict = ckpt["model_ema"]
    else:
        state_dict = ckpt

    msg = model.load_state_dict(state_dict, strict=False)
    print("VSSM checkpoint load info:", msg, flush=True)

    model = model.to(device)
    model.eval()
    return model


def extract_bioir_state_dict(ckpt_obj: Any) -> Dict[str, torch.Tensor]:
    if isinstance(ckpt_obj, dict):
        if "model_state_dict" in ckpt_obj:
            state_dict = ckpt_obj["model_state_dict"]
        elif "state_dict" in ckpt_obj:
            state_dict = ckpt_obj["state_dict"]
        else:
            state_dict = ckpt_obj
    else:
        state_dict = ckpt_obj

    cleaned = {}
    for k, v in state_dict.items():
        if k.startswith("model."):
            cleaned[k[len("model."):]] = v
        else:
            cleaned[k] = v
    return cleaned


def load_bioir(bioir_ckpt: str, device: str) -> nn.Module:
    purifier = BioIR().to(device)
    ckpt = torch.load(bioir_ckpt, map_location="cpu")
    state_dict = extract_bioir_state_dict(ckpt)
    msg = purifier.load_state_dict(state_dict, strict=False)
    print("BioIR checkpoint load info:", msg, flush=True)
    purifier.eval()
    return purifier


def build_attack(victim, attack_type, eps_pixels, alpha_pixels=1, pgd_steps=5, pgd_random_start=False):
    if eps_pixels <= 0:
        return None

    eps = eps_pixels / 255.0
    attack_type = attack_type.lower()

    if attack_type == "fgsm":
        return FGSM(victim, eps=eps)
    elif attack_type == "pgd":
        return PGD(
            victim,
            eps=eps,
            alpha=alpha_pixels / 255.0,
            steps=pgd_steps,
            random_start=pgd_random_start,
        )
    else:
        raise ValueError(f"Unsupported attack_type: {attack_type}")


def eval_vssm(loader, victim, device, attack_type, eps_pixels, alpha_pixels, pgd_steps, pgd_random_start):
    victim.eval()
    atk = build_attack(victim, attack_type, eps_pixels, alpha_pixels, pgd_steps, pgd_random_start)

    correct = 0
    total = 0

    for x, y in tqdm(loader, desc=f"VSSM {attack_type} eps={eps_pixels}/255", leave=False):
        x = x.to(device, non_blocking=(device == "cuda"))
        y = y.to(device, non_blocking=(device == "cuda"))

        if atk is not None:
            with torch.enable_grad():
                x_eval = atk(x, y).detach()
        else:
            x_eval = x

        with torch.no_grad():
            logits = victim(x_eval)
            pred = logits.argmax(dim=1)

        correct += (pred == y).sum().item()
        total += y.size(0)

    return 100.0 * correct / total


def eval_bioir_vssm(loader, victim, purifier, device, attack_type, eps_pixels, alpha_pixels, pgd_steps, pgd_random_start):
    victim.eval()
    purifier.eval()
    atk = build_attack(victim, attack_type, eps_pixels, alpha_pixels, pgd_steps, pgd_random_start)

    correct = 0
    total = 0

    for x, y in tqdm(loader, desc=f"BioIR+VSSM {attack_type} eps={eps_pixels}/255", leave=False):
        x = x.to(device, non_blocking=(device == "cuda"))
        y = y.to(device, non_blocking=(device == "cuda"))

        if atk is not None:
            with torch.enable_grad():
                x_in = atk(x, y).detach()
        else:
            x_in = x

        with torch.no_grad():
            x_pur = purifier(x_in)
            logits = victim(x_pur)
            pred = logits.argmax(dim=1)

        correct += (pred == y).sum().item()
        total += y.size(0)

    return 100.0 * correct / total


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--labels_json", type=str, required=True)

    parser.add_argument("--vssm_model_name", type=str, default="vssm_tiny")
    parser.add_argument("--vssm_ckpt", type=str, required=True)
    parser.add_argument("--bioir_ckpt", type=str, required=True)

    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--image_size", type=int, default=224)

    parser.add_argument("--attack_type", type=str, default="fgsm", choices=["fgsm", "pgd"])
    parser.add_argument("--eps_list", type=int, nargs="+", default=[0, 2, 4, 8])
    parser.add_argument("--alpha_pixels", type=int, default=1)
    parser.add_argument("--pgd_steps", type=int, default=5)
    parser.add_argument("--pgd_random_start", action="store_true")

    parser.add_argument("--save_csv", type=str, default="legacy_eval_results.csv")

    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    loader, val_dataset = get_val_loader(
        args.data_dir, args.labels_json, args.image_size,
        args.batch_size, args.num_workers, device
    )

    print(f"Subset val samples: {len(val_dataset)}", flush=True)
    print(f"Num batches      : {len(loader)}", flush=True)

    victim = load_vssm(args.vssm_model_name, args.vssm_ckpt, device)
    purifier = load_bioir(args.bioir_ckpt, device)

    rows = []

    print(f"\nEvaluating VSSM-only with {args.attack_type.upper()}...", flush=True)
    for eps in args.eps_list:
        acc = eval_vssm(loader, victim, device, args.attack_type, eps, args.alpha_pixels, args.pgd_steps, args.pgd_random_start)
        label = "clean" if eps == 0 else f"{args.attack_type}_eps{eps}_255"
        print(f"VSSM [{label}] = {acc:.3f}%", flush=True)
        rows.append({"model": "VSSM", "setting": label, "accuracy": acc})

    print(f"\nEvaluating BioIR + VSSM with {args.attack_type.upper()}...", flush=True)
    for eps in args.eps_list:
        acc = eval_bioir_vssm(loader, victim, purifier, device, args.attack_type, eps, args.alpha_pixels, args.pgd_steps, args.pgd_random_start)
        label = "clean" if eps == 0 else f"{args.attack_type}_eps{eps}_255"
        print(f"BioIR+VSSM [{label}] = {acc:.3f}%", flush=True)
        rows.append({"model": "BioIR+VSSM", "setting": label, "accuracy": acc})

    with open(args.save_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["model", "setting", "accuracy"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved results to: {args.save_csv}", flush=True)


if __name__ == "__main__":
    main()