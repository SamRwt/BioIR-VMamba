#!/usr/bin/env python3
import os
import csv
import json
import argparse
from collections import OrderedDict

import torch
import torch.nn as nn
from tqdm import tqdm

import utils
import utils2
from net.model import BioIR


# White-box attacks listed in the MambaRobustness README / generate_adv_images.py
ATTACK_NAMES = [
    "fgsm",
    "pgd",
    "bim",
    "mifgsm",
    "difgsm",
    "tpgd",
    "tifgsm",
    "vmifgsm",
]


def import_attack_classes():
    """Try the likely import locations used by local MambaRobustness checkouts."""
    import_errors = []
    candidates = [
        "MambaRobustness.classification.attacks",
        "classification.attacks",
        "attacks",
    ]

    wanted = {
        "fgsm": "FGSM",
        "pgd": "PGD",
        "bim": "BIM",
        "mifgsm": "MIFGSM",
        "difgsm": "DIFGSM",
        "tpgd": "TPGD",
        "tifgsm": "TIFGSM",
        "vmifgsm": "VMIFGSM",
    }

    for module_name in candidates:
        try:
            module = __import__(module_name, fromlist=list(wanted.values()))
            classes = {}
            missing = []
            for attack_name, class_name in wanted.items():
                if hasattr(module, class_name):
                    classes[attack_name] = getattr(module, class_name)
                else:
                    missing.append(class_name)
            if not missing:
                return classes, module_name
            import_errors.append(f"{module_name}: missing {missing}")
        except Exception as exc:
            import_errors.append(f"{module_name}: {exc}")

    joined = "\n".join(import_errors)
    raise ImportError(
        "Could not import attack classes from your MambaRobustness checkout. "
        "Tried:\n" + joined
    )


class DefendedModel(nn.Module):
    """
    Adaptive attack target: x -> BioIR -> VSSM.
    This is the only change that makes the attack defense-aware.
    """

    def __init__(self, purifier: nn.Module, victim: nn.Module):
        super().__init__()
        self.purifier = purifier
        self.victim = victim

    def forward(self, x):
        x_pur = self.purifier(x)
        return self.victim(x_pur)


def freeze_model(model: nn.Module):
    model.eval()
    for p in model.parameters():
        p.requires_grad = False


def load_bioir_checkpoint(ckpt_path: str, device: torch.device) -> nn.Module:
    purifier = BioIR().to(device)
    obj = torch.load(ckpt_path, map_location=device)

    if isinstance(obj, dict):
        if "model" in obj and isinstance(obj["model"], dict):
            state_dict = obj["model"]
        elif "state_dict" in obj and isinstance(obj["state_dict"], dict):
            state_dict = obj["state_dict"]
        else:
            state_dict = obj
    else:
        state_dict = obj

    cleaned = OrderedDict()
    for key, value in state_dict.items():
        new_key = key
        for prefix in ("model.", "net.", "module."):
            if new_key.startswith(prefix):
                new_key = new_key[len(prefix):]
        cleaned[new_key] = value

    msg = purifier.load_state_dict(cleaned, strict=False)
    print("BioIR checkpoint load info:", msg)
    freeze_model(purifier)
    return purifier


@torch.no_grad()
def evaluate_clean(victim: nn.Module, purifier: nn.Module, loader, device: torch.device, output_dir: str):
    victim.eval()
    purifier.eval()
    total = 0
    clean_correct = 0
    defended_clean_correct = 0
    rows = []

    for batch_idx, (x, y) in enumerate(tqdm(loader, desc="Clean eval")):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        logits_clean = victim(x)
        pred_clean = logits_clean.argmax(dim=1)

        logits_def_clean = victim(purifier(x))
        pred_def_clean = logits_def_clean.argmax(dim=1)

        clean_correct += (pred_clean == y).sum().item()
        defended_clean_correct += (pred_def_clean == y).sum().item()
        total += y.size(0)

        base_idx = batch_idx * loader.batch_size
        for i in range(y.size(0)):
            global_idx = base_idx + i
            rows.append(
                {
                    "sample_idx": global_idx,
                    "gt_label": int(y[i].item()),
                    "clean_pred": int(pred_clean[i].item()),
                    "clean_correct": int(pred_clean[i].item() == y[i].item()),
                    "defended_clean_pred": int(pred_def_clean[i].item()),
                    "defended_clean_correct": int(pred_def_clean[i].item() == y[i].item()),
                }
            )

    clean_acc = 100.0 * clean_correct / max(total, 1)
    defended_clean_acc = 100.0 * defended_clean_correct / max(total, 1)

    os.makedirs(output_dir, exist_ok=True)
    clean_csv = os.path.join(output_dir, "clean_baseline.csv")
    write_csv(clean_csv, rows)
    print(f"Plain clean accuracy   : {clean_acc:.4f}%")
    print(f"Defended clean accuracy: {defended_clean_acc:.4f}%")
    return clean_acc, defended_clean_acc, rows


@torch.no_grad()
def get_image_names_for_range(dataset, start_idx: int, count: int):
    names = []
    for idx in range(start_idx, start_idx + count):
        try:
            if hasattr(dataset, "indices") and hasattr(dataset, "dataset"):
                real_idx = dataset.indices[idx]
                path = dataset.dataset.samples[real_idx][0]
            elif hasattr(dataset, "samples"):
                path = dataset.samples[idx][0]
            else:
                path = f"img_{idx}"
            names.append(os.path.basename(path))
        except Exception:
            names.append(f"img_{idx}")
    return names


@torch.enable_grad()
def run_attack(attack, x, y):
    adv = attack(x, y)
    if isinstance(adv, tuple):
        adv = adv[0]
    return adv.detach()


@torch.no_grad()
def predict(model, x):
    logits = model(x)
    return logits.argmax(dim=1)


def build_attack(attack_name, attack_classes, target_model, eps, alpha, steps):
    Attack = attack_classes[attack_name]

    if attack_name == "fgsm":
        return Attack(target_model, eps=eps)
    if attack_name == "pgd":
        return Attack(target_model, eps=eps, alpha=alpha, steps=steps, random_start=True)
    if attack_name == "bim":
        return Attack(target_model, eps=eps, alpha=alpha, steps=steps)
    if attack_name == "mifgsm":
        return Attack(target_model, eps=eps, alpha=alpha, steps=steps, decay=1.0)
    if attack_name == "difgsm":
        return Attack(
            target_model,
            eps=eps,
            alpha=alpha,
            steps=steps,
            decay=0.0,
            resize_rate=0.9,
            diversity_prob=0.5,
            random_start=False,
        )
    if attack_name == "tpgd":
        return Attack(target_model, eps=eps, alpha=alpha, steps=steps)
    if attack_name == "tifgsm":
        return Attack(
            target_model,
            eps=eps,
            alpha=alpha,
            steps=steps,
            decay=0.0,
            resize_rate=0.9,
            diversity_prob=0.5,
            random_start=False,
            kernel_name="gaussian",
            len_kernel=15,
            nsig=3,
        )
    if attack_name == "vmifgsm":
        return Attack(target_model, eps=eps, alpha=alpha, steps=steps, decay=1.0, N=5, beta=1.5)

    raise ValueError(f"Unsupported attack: {attack_name}")


def write_csv(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not rows:
        with open(path, "w", newline="") as f:
            f.write("")
        return
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def evaluate_attack(
    attack_name,
    attack,
    victim,
    purifier,
    defended_model,
    loader,
    val_dataset,
    device,
    clean_rows,
    output_dir,
):
    victim.eval()
    purifier.eval()
    defended_model.eval()

    total = 0
    adv_correct_plain = 0
    adv_correct_defended = 0
    recovered_vs_plain = 0
    rows = []

    for batch_idx, (x, y) in enumerate(tqdm(loader, desc=f"Attack {attack_name}")):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        with torch.enable_grad():
            x_adv = run_attack(attack, x, y)

        with torch.no_grad():
            adv_pred_plain = predict(victim, x_adv)
            x_pur = purifier(x_adv)
            adv_pred_defended = predict(victim, x_pur)

        batch_plain_correct = adv_pred_plain == y
        batch_defended_correct = adv_pred_defended == y

        adv_correct_plain += batch_plain_correct.sum().item()
        adv_correct_defended += batch_defended_correct.sum().item()
        recovered_vs_plain += ((~batch_plain_correct) & batch_defended_correct).sum().item()
        total += y.size(0)

        base_idx = batch_idx * loader.batch_size
        names = get_image_names_for_range(val_dataset, base_idx, y.size(0))

        for i in range(x.size(0)):
            global_idx = base_idx + i
            clean_meta = clean_rows[global_idx]
            rows.append(
                {
                    "sample_idx": global_idx,
                    "image_name": names[i],
                    "gt_label": int(y[i].item()),
                    "clean_pred": int(clean_meta["clean_pred"]),
                    "clean_correct": int(clean_meta["clean_correct"]),
                    "defended_clean_pred": int(clean_meta["defended_clean_pred"]),
                    "defended_clean_correct": int(clean_meta["defended_clean_correct"]),
                    "adv_pred_plain": int(adv_pred_plain[i].item()),
                    "adv_correct_plain": int(batch_plain_correct[i].item()),
                    "adv_pred_defended": int(adv_pred_defended[i].item()),
                    "adv_correct_defended": int(batch_defended_correct[i].item()),
                    "recovered_vs_plain": int((not batch_plain_correct[i].item()) and batch_defended_correct[i].item()),
                }
            )

    plain_adv_acc = 100.0 * adv_correct_plain / max(total, 1)
    defended_adv_acc = 100.0 * adv_correct_defended / max(total, 1)
    recovery_rate_vs_plain = 100.0 * recovered_vs_plain / max(total, 1)

    attack_csv = os.path.join(output_dir, f"details_{attack_name}.csv")
    write_csv(attack_csv, rows)

    summary = {
        "attack": attack_name,
        "num_samples": total,
        "plain_adv_acc": plain_adv_acc,
        "defended_adv_acc": defended_adv_acc,
        "absolute_gain_vs_plain": defended_adv_acc - plain_adv_acc,
        "recovered_vs_plain_count": recovered_vs_plain,
        "recovery_rate_vs_plain": recovery_rate_vs_plain,
        "details_csv": attack_csv,
    }
    return summary


def parse_args():
    parser = argparse.ArgumentParser(
        description="Adaptive white-box evaluation of plain VSSM and BioIR+VSSM across MambaRobustness attacks."
    )
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--labels_json", type=str, default=None)
    parser.add_argument("--bioir_ckpt", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="results/bioir_mamba_eval_adaptive")
    parser.add_argument("--model_name", type=str, default="vssm_tiny")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--eps", type=float, default=8.0, help="Perturbation budget in pixel scale, e.g. 8 means 8/255")
    parser.add_argument("--alpha", type=float, default=2.0, help="Step size in pixel scale, e.g. 2 means 2/255")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument(
        "--attacks",
        type=str,
        nargs="+",
        default=ATTACK_NAMES,
        choices=ATTACK_NAMES,
        help="Subset of attacks to evaluate. Default is all repo white-box attacks.",
    )
    parser.add_argument(
        "--max_batches",
        type=int,
        default=-1,
        help="Use -1 for full validation loader. Set a small value for debugging.",
    )
    return parser.parse_args()


def maybe_truncate_loader(loader, max_batches):
    if max_batches is None or max_batches < 0:
        return loader

    class _Wrapper:
        def __init__(self, inner, max_batches):
            self.inner = inner
            self.max_batches = max_batches
            self.batch_size = inner.batch_size

        def __iter__(self):
            for idx, batch in enumerate(self.inner):
                if idx >= self.max_batches:
                    break
                yield batch

        def __len__(self):
            return min(len(self.inner), self.max_batches)

    return _Wrapper(loader, max_batches)


def main():
    args = parse_args()

    device_str = args.device
    if device_str == "cuda" and not torch.cuda.is_available():
        print("CUDA not available, falling back to CPU.")
        device_str = "cpu"
    device = torch.device(device_str)

    attack_classes, imported_from = import_attack_classes()
    print(f"Imported attacks from: {imported_from}")

    _, val_loader, _, val_dataset = utils2.get_imagenet_loaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        image_size=args.image_size,
        labels_json=args.labels_json,
    )
    val_loader = maybe_truncate_loader(val_loader, args.max_batches)

    victim = utils.get_model(args.model_name).to(device)
    freeze_model(victim)

    purifier = load_bioir_checkpoint(args.bioir_ckpt, device)
    defended_model = DefendedModel(purifier, victim).to(device)
    freeze_model(defended_model)

    eps = args.eps / 255.0
    alpha = args.alpha / 255.0

    os.makedirs(args.output_dir, exist_ok=True)
    clean_acc, defended_clean_acc, clean_rows = evaluate_clean(
        victim, purifier, val_loader, device, args.output_dir
    )

    summaries = []
    for attack_name in args.attacks:
        attack = build_attack(
            attack_name=attack_name,
            attack_classes=attack_classes,
            target_model=defended_model,
            eps=eps,
            alpha=alpha,
            steps=args.steps,
        )
        summary = evaluate_attack(
            attack_name=attack_name,
            attack=attack,
            victim=victim,
            purifier=purifier,
            defended_model=defended_model,
            loader=val_loader,
            val_dataset=val_dataset,
            device=device,
            clean_rows=clean_rows,
            output_dir=args.output_dir,
        )
        summary["clean_acc_plain"] = clean_acc
        summary["clean_acc_defended"] = defended_clean_acc
        summary["eps"] = args.eps
        summary["alpha"] = args.alpha
        summary["steps"] = args.steps
        summaries.append(summary)
        print(
            f"[{attack_name}] clean_plain={clean_acc:.4f}% | clean_defended={defended_clean_acc:.4f}% | "
            f"adv_plain={summary['plain_adv_acc']:.4f}% | adv_defended={summary['defended_adv_acc']:.4f}% | "
            f"gain_vs_plain={summary['absolute_gain_vs_plain']:.4f}%"
        )

    summary_csv = os.path.join(args.output_dir, "summary.csv")
    write_csv(summary_csv, summaries)

    config_path = os.path.join(args.output_dir, "run_config.json")
    with open(config_path, "w") as f:
        json.dump(vars(args), f, indent=2)

    print("\nDone.")
    print(f"Summary CSV: {summary_csv}")
    print(f"Config JSON : {config_path}")


if __name__ == "__main__":
    main()
