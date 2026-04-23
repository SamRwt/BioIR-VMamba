import torch
import torch.nn as nn
import torch.optim as optim
import lightning.pytorch as pl
from torch.utils.data import DataLoader
import lightning.pytorch as pl
import argparse
import utils
import utils2
from net.model import BioIR
from MambaRobustness.classification.attacks.pgd import PGD
from MambaRobustness.classification.attacks.fgsm import FGSM
import os

class FFTLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.criterion = nn.L1Loss()

    def forward(self, pred, target):
        # fix nan error for pytrch
        pred_32 = pred.float()
        target_32 = target.float()

        pred_fft = torch.fft.fft2(pred_32, dim=(-2, -1), norm="ortho")
        target_fft = torch.fft.fft2(target_32, dim=(-2, -1), norm="ortho")

        pred_fft = torch.view_as_real(pred_fft)
        target_fft = torch.view_as_real(target_fft)

        return self.criterion(pred_fft, target_fft)


class BioIRPurifier(pl.LightningModule):
    def __init__(self, opt):
        super().__init__()

        self.net = BioIR()
        self.opt = opt
        # losses
        self.l1 = nn.L1Loss()
        self.fft = FFTLoss()

        # victim model (classifier)
        self.victim = utils.get_model('vssm_tiny')

        self.victim.eval()
        for p in self.victim.parameters():
            p.requires_grad = False
        
        # attack
        if opt.noise_type == 'pgd':
            self.atk = PGD(self.victim,eps=opt.eps,alpha=opt.alpha,steps=opt.steps,random_start=True)
        else:
            self.atk = FGSM(self.victim, eps=opt.eps)

        self.noise_type = opt.noise_type
        self.lambda_cls = opt.lambda_cls
        self.lambda_fft = opt.lambda_fft

    def on_fit_start(self):
        self.victim.to(self.device)

    def forward(self, x):
        return self.net(x)

    def generate_adv(self, x, y):
        if self.noise_type == 'pgd':
            #eps = torch.full((x.size(0), 1, 1, 1), opt.eps, device=x.device)
            with torch.enable_grad():
                x_adv = self.atk(x, y).detach()
        else:
            x_adv = self.atk(x, y)

        return x_adv.detach()

    def _shared_step(self, batch, stage: str):
        x_clean, y = batch
        # x_clean = x_clean.cuda()
        # y = y.cuda()

        # 🔥 generate adversarial
        x_adv = self.generate_adv(x_clean, y)

        # 🔥 purify
        x_purified = self.net(x_adv)

        # -------------------
        # LOSSES
        # -------------------

        # 1. reconstruction
        loss_rec = self.l1(x_purified, x_clean)

        # 2. frequency
        loss_fft = self.fft(x_purified, x_clean)

        # 3. classifier consistency (VERY IMPORTANT)
        #logits = self.victim(x_purified)
        #loss_cls = nn.CrossEntropyLoss()(logits, y)

        loss = loss_rec + self.lambda_fft*loss_fft #+ self.lambda_cls * loss_cls

        self.log(
            f"{stage}_loss",
            loss,
            prog_bar= True, #(stage == "val"),
            on_step=True,
            on_epoch=True,
            batch_size=x_clean.size(0),
            sync_dist=True,
        )
        self.log(
            f"{stage}_rec",
            loss_rec,
            prog_bar=True,
            on_step=True,
            on_epoch=True,
            batch_size=x_clean.size(0),
            sync_dist=True,
        )
        self.log(
            f"{stage}_fft",
            loss_fft,
            prog_bar=True,
            on_step=True,
            on_epoch=True,
            batch_size=x_clean.size(0),
            sync_dist=True,
        )

        return loss

    def training_step(self, batch, batch_idx):
        return self._shared_step(batch, stage="train")

    def validation_step(self, batch, batch_idx):
        return self._shared_step(batch, stage="val")

    def configure_optimizers(self):
        optimizer = optim.AdamW(self.parameters(), lr=self.opt.lr, weight_decay=1e-6)

        scheduler = {
            "scheduler": optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode="min",
                factor=0.8,      # reduce LR by half
                patience=4,      # wait 2 bad epochs
                min_lr=1e-6,
                verbose=True
            ),
            "monitor": "val_loss",   # IMPORTANT
            "interval": "epoch",
            "frequency": 1
        }

        return {"optimizer": optimizer, "lr_scheduler": scheduler}
    
    def on_save_checkpoint(self, checkpoint):
        checkpoint.clear()  # remove everything Lightning would save
        checkpoint["model"] = self.net.state_dict()
    
# def validation_step(self, batch, batch_idx):
#     x, y = batch
#     x = x.cuda()
#     y = y.cuda()

#     # evaluate purifier on adversarial inputs (or use clean x if you prefer)
#     x_adv = self.generate_adv(x, y)
#     x_purified = self.net(x_adv)

#     loss_rec = self.l1(x_purified, x)
#     loss_fft = self.fft(x_purified, x)
#     loss = loss_rec + self.lambda_fft * loss_fft

#     logits = self.victim(x_purified)
#     preds = logits.argmax(dim=1)
#     acc = (preds == y).float().mean()

#     return {"val_loss": loss.detach(), "val_rec": loss_rec.detach(),
#             "val_fft": loss_fft.detach(), "val_acc": acc.detach()}

# def validation_epoch_end(self, outputs):
#     # outputs is list of dicts from validation_step
#     avg = {}
#     for k in outputs[0].keys():
#         avg[k] = torch.stack([o[k] for o in outputs]).mean()
#     self.log_dict({
#         "val_loss": avg["val_loss"],
#         "val_rec": avg["val_rec"],
#         "val_fft": avg["val_fft"],
#         "val_acc": avg["val_acc"]
#     }, prog_bar=True)
    

# -----------------------------
# MAIN TRAINING
# -----------------------------
def main():
    parser = argparse.ArgumentParser()

    parser.add_argument('--data_dir', type=str, default='../ImageNet-Val')
    parser.add_argument("--labels_json", type=str, default=None,
                        help="Path to the JSON file containing the ImageNet subset classes")
    parser.add_argument('--lr', type=float, default=2e-4)
    parser.add_argument('--lambda_cls', type=float, default=0.5)
    parser.add_argument('--lambda_fft', type=float, default=0.5)

    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument('--noise_type', type=str, choices=['pgd', 'cw'], default='pgd')
    parser.add_argument('--n_val', type=int, default=1)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch_size', type=int, default=1)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument('--n_classes', type=int, default=2)
    parser.add_argument('--patience', type=int, default=5)
    parser.add_argument('--eps', type=float, default=4/255)
    parser.add_argument('--alpha', type=float, default=2/255)
    parser.add_argument('--steps', type=float, default=5)

    parser.add_argument('--num_gpus', type=int, default=1)
    parser.add_argument("--strategy",type=str,default="ddp_find_unused_parameters_true",help="Lightning strategy")

    parser.add_argument("--accumulate_grad_batches", type=int, default=1)
    
    opt = parser.parse_args()
    save_dir = f'resources/image_net/BioIr/{opt.noise_type}/vssm_tiny'
    os.makedirs(save_dir, exist_ok=True)

    # -----------------------------
    # dataset (same as your old code)
    # -----------------------------
    #train_loader, val_loader, train_dataset, val_dataset  = utils.get_loaders_n_classes(opt.data_dir, opt.batch_size, opt.n_classes)

    train_loader, val_loader, train_dataset, val_dataset = utils2.get_imagenet_loaders(
        data_dir=opt.data_dir,
        batch_size=opt.batch_size,
        num_workers=opt.num_workers,
        image_size=opt.image_size,
        labels_json=opt.labels_json,
    )

    # orig_dataset = val_dataset.dataset  # ImageFolder
    # orig_indices = getattr(val_dataset, "indices", list(range(len(orig_dataset))))
    # selected = [i for i in orig_indices if orig_dataset.samples[i][1] < opt.n_classes]

    # filtered_val = Subset(orig_dataset, selected)
    # val_loader = DataLoader(filtered_val, batch_size=opt.batch_size, shuffle=False)


    # -----------------------------
    model = BioIRPurifier(opt)

    checkpoint_callback = pl.callbacks.ModelCheckpoint(
        dirpath=save_dir,
        filename="epoch{epoch:02d}-val_loss{val_loss:.4f}",
        save_top_k=3,
        monitor="val_loss",
        mode="min",
        every_n_epochs=1
    )

    early_stop_callback = pl.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=opt.patience,   # adjust based on dataset
        mode="min",
        min_delta=0.0001,
        verbose=True
    )
    lr_monitor = pl.callbacks.LearningRateMonitor(logging_interval="epoch")
    
    use_gpu = torch.cuda.is_available()
    accelerator = "gpu" if use_gpu else "cpu"
    devices = opt.num_gpus if use_gpu else 1
    strategy = opt.strategy if (use_gpu and devices > 1) else "auto"
    
    trainer = pl.Trainer(
        max_epochs=opt.epochs,
        accelerator="gpu",
        devices=devices,
        strategy=strategy,
        callbacks=[checkpoint_callback, early_stop_callback, lr_monitor],
        log_every_n_steps=100,
        check_val_every_n_epoch=opt.n_val,
        precision="16-mixed" if use_gpu else 32,
        benchmark=True,
        accumulate_grad_batches=opt.accumulate_grad_batches,
    )

    trainer.fit(model, train_loader, val_loader)


if __name__ == "__main__":
    main()