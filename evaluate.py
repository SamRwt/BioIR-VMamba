import torch
import pandas as pd
import os
import torch.nn as nn
import utils
import utils2
from net.model import BioIR
#from attacks.batch_attacks import PGD, batched_CW
from MambaRobustness.classification.attacks.pgd import PGD
from tqdm import tqdm
# -----------------------------
# CONFIG
# -----------------------------

data_dir = "../imagenet"
batch_size = 128
noise_type = "pgd"   # or 'cw'
device = "cuda"


# -----------------------------
# LOAD DATA
# -----------------------------
# train_loader, val_loader, train_dataset, val_dataset = utils.get_loaders_n_classes(
#     data_dir, batch_size, n_classes
# )

train_loader, val_loader, train_dataset, val_dataset = utils2.get_imagenet_loaders(
    data_dir="/storage/d23032/imagenet",
    batch_size=batch_size,
    num_workers=4,
    image_size=224,
    labels_json="./labels.json",
)
loader = val_loader   # use validation set

# -----------------------------
# LOAD MODELS
# -----------------------------
device = torch.device(device)

# purifier (BioIR)
class BioIRModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = BioIR() 
    def forward(self,x):
        return self.model(x)

for classifier in ['vssm_tiny', 'rn50_c1000']:
    for sigma in ['rn50_c1000','vssm_tiny']:
        for eps in [2,4,8]:
            attack_strength = eps / 255
            print(f'device: {device}, noise_type: {noise_type}, eps: {eps}, attack_strength: {attack_strength}')
            # victim classifier
            victim = utils.get_model(classifier).to(device)
            victim.eval()


            purifier = BioIR().to(device)
            
            # 🔥 load your trained weights here
            ckpt_path = f"resources/image_net/BioIr/pgd/{sigma}/best.ckpt"

            state_dict = torch.load(ckpt_path, map_location=device)["model"]
            purifier.load_state_dict(state_dict)

            purifier.eval()


            # -----------------------------
            # ATTACK
            # -----------------------------
            if noise_type == "pgd":
                atk = PGD(victim, eps=attack_strength)
            # else:
            #     atk = batched_CW(victim)


            # -----------------------------
            # CSV STORAGE
            # -----------------------------
            results = []


            # -----------------------------
            # HELPER: get image names
            # -----------------------------
            def get_image_names(dataset, indices):
                # works for ImageFolder-based datasets
                return [os.path.basename(dataset.dataset.samples[i][0]) for i in indices]


            # -----------------------------
            # MAIN LOOP
            # -----------------------------
            for batch_idx, (x, y) in enumerate(tqdm(loader)):
                x = x.to(device)
                y = y.to(device)

                # -------------------
                # Clean predictions
                # -------------------
                with torch.no_grad():
                    logits_clean = victim(x)
                    pred_clean = logits_clean.argmax(dim=1)
                    #top5_clean = logits_clean.topk(5, dim=1).indices

                # -------------------
                # Generate adversarial
                # -------------------
                if noise_type == "pgd":
                    #eps = (torch.rand(x.size(0), device=device) * 0.05).view(-1,1,1,1)
                    with torch.enable_grad():
                        x_adv = atk(x, y).detach()
                else:
                    x_adv = atk(x, y).detach()

                # -------------------
                # Adv predictions
                # -------------------
                with torch.no_grad():
                    logits_adv = victim(x_adv)
                    pred_adv = logits_adv.argmax(dim=1)
                    #top5_adv = logits_adv.topk(5, dim=1).indices

                # -------------------
                # Purify + predict
                # -------------------
                with torch.no_grad():
                    x_purified = purifier(x_adv)
                    logits_pur = victim(x_purified)
                    pred_pur = logits_pur.argmax(dim=1)
                    #top5_pur = logits_pur.topk(5, dim=1).indices

                # -------------------
                # Image names
                # -------------------
                start_idx = batch_idx * loader.batch_size
                end_idx = start_idx + x.size(0)
                indices = list(range(start_idx, end_idx))

                try:
                    names = get_image_names(val_dataset, indices)
                except:
                    names = [f"img_{i}" for i in indices]

                # -------------------
                # Store results
                # -------------------
                for i in range(x.size(0)):
                    results.append({
                        "image_name": names[i],
                        "gt_label": y[i].item(),
                        "clean_pred": pred_clean[i].item(),
                        "adv_pred": pred_adv[i].item(),
                        "purified_pred": pred_pur[i].item()
                    })

                # for i in range(x.size(0)):
                #     gt = y[i].item()

                #     clean_list = top5_clean[i].tolist()
                #     adv_list = top5_adv[i].tolist()
                #     pur_list = top5_pur[i].tolist()

                #     results.append({
                #         "image_name": names[i],
                #         "gt_label": gt,

                #         "clean_top5": clean_list,
                #         "adv_top5": adv_list,
                #         "purified_top5": pur_list,

                #         "clean_top5_correct": int(gt in clean_list),
                #         "adv_top5_correct": int(gt in adv_list),
                #         "purified_top5_correct": int(gt in pur_list),
                #     })


            # -----------------------------
            # SAVE CSV
            # -----------------------------
            df = pd.DataFrame(results)
            #df.to_csv(f"results/image_net/BioIr/class_pgd/vssm_tiny/bioir_eval_results@eps={eps},noise=0.25.csv", index=False)
            df.to_csv(f"results/image_net/BioIr/class_pgd/{classifier}/bioir_eval_results@eps={eps},adv_trained_on={sigma}.csv", index=False)
            print(f"CSV saved to results/image_net/BioIr/class_pgd/{classifier}/bioir_eval_results@eps={eps},adv_trained_on={sigma}.csv")