import os
import argparse
import torch
import matplotlib
matplotlib.use("Agg")   # important for server / no display
import matplotlib.pyplot as plt

from torchvision.io import read_image
from torchvision.transforms.functional import resize
from net.model import BioIR


def load_bioir_checkpoint(model, ckpt_path):
    obj = torch.load(ckpt_path, map_location="cpu")

    if "state_dict" in obj:
        state_dict = obj["state_dict"]
    elif "model" in obj:
        state_dict = obj["model"]
    else:
        state_dict = obj

    cleaned = {}
    for k, v in state_dict.items():
        if k.startswith("model."):
            cleaned[k[len("model."):]] = v
        else:
            cleaned[k] = v

    msg = model.load_state_dict(cleaned, strict=False)
    print("Checkpoint load info:", msg)


def save_map(arr, title, out_path, cmap="viridis"):
    plt.figure(figsize=(5, 5))
    plt.imshow(arr, cmap=cmap)
    plt.title(title)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()


def save_rgb(arr, title, out_path):
    plt.figure(figsize=(5, 5))
    plt.imshow(arr.clip(0, 1))
    plt.title(title)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ckpt_path",
        type=str,
        default = 'bioir_clean_output_ddp_0123/checkpoints/sigma=0.ckpt',
        help="Path to BioIR checkpoint"
    )
    parser.add_argument(
        "--img_path",
        type=str,
        required=True,
        help="Path to input image"
    )
    parser.add_argument(
        "--save_dir",
        type=str,
        default="./bioir_vis_final",
        help="Folder to save visualizations"
    )
    parser.add_argument(
        "--image_size",
        type=int,
        default=224
    )
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)

    # load model
    model = BioIR().to(device).eval()
    load_bioir_checkpoint(model, args.ckpt_path)

    # hooks
    acts = {}

    def hook_fn(name):
        def fn(module, inp, out):
            acts[name] = out.detach().cpu()
        return fn

    hooks = [
        model.patch_embed.register_forward_hook(hook_fn("patch_embed")),
        model.encoder_level1.register_forward_hook(hook_fn("enc1")),
        model.encoder_level2.register_forward_hook(hook_fn("enc2")),
        model.encoder_level3.register_forward_hook(hook_fn("enc3")),
        model.decoder_level3.register_forward_hook(hook_fn("dec3")),
        model.decoder_level2.register_forward_hook(hook_fn("dec2")),
        model.decoder_level1.register_forward_hook(hook_fn("dec1")),
        model.refinement.register_forward_hook(hook_fn("refine")),
    ]

    # load image
    x = read_image(args.img_path).float() / 255.0
    x = resize(x, [args.image_size, args.image_size]).unsqueeze(0).to(device)

    with torch.no_grad():
        y = model(x)

    for h in hooks:
        h.remove()

    # save input / output / residual
    x_cpu = x[0].detach().cpu().permute(1, 2, 0).numpy()
    y_cpu = y[0].detach().cpu().permute(1, 2, 0).numpy()
    res = (y[0] - x[0]).abs().mean(dim=0).detach().cpu().numpy()

    save_rgb(x_cpu, "Input", os.path.join(args.save_dir, "00_input.png"))
    save_rgb(y_cpu, "Output", os.path.join(args.save_dir, "01_output.png"))
    save_map(res, "|Output - Input|", os.path.join(args.save_dir, "02_residual.png"), cmap="hot")

    # combined panel
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 3, 1)
    plt.imshow(x_cpu.clip(0, 1))
    plt.title("Input")
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.imshow(y_cpu.clip(0, 1))
    plt.title("Output")
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.imshow(res, cmap="hot")
    plt.title("|Output - Input|")
    plt.axis("off")

    plt.tight_layout()
    plt.savefig(os.path.join(args.save_dir, "03_input_output_residual_panel.png"), dpi=220, bbox_inches="tight")
    plt.close()

    # feature maps
    stage_names = ["patch_embed", "enc1", "enc2", "enc3", "dec3", "dec2", "dec1", "refine"]

    for name in stage_names:
        feat = acts[name]   # [B, C, H, W]

        # mean activation map
        mean_map = feat[0].abs().mean(dim=0).numpy()
        save_map(
            mean_map,
            f"{name} mean activation",
            os.path.join(args.save_dir, f"{name}_mean_activation.png"),
            cmap="viridis"
        )

        # top-energy channel map
        ch_energy = feat[0].pow(2).mean(dim=(1, 2))
        ch = ch_energy.argmax().item()
        top_map = feat[0, ch].numpy()
        save_map(
            top_map,
            f"{name} top channel {ch}",
            os.path.join(args.save_dir, f"{name}_top_channel_{ch}.png"),
            cmap="viridis"
        )

    print(f"\nAll visualizations saved in: {args.save_dir}")


if __name__ == "__main__":
    main()