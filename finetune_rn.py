import os
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision.models as models
import utils
from tqdm.auto import tqdm

def train_epoch(model, device, loader, optimizer, criterion):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    pbar = tqdm(loader, desc="Train", leave=False)
    for x, y in pbar:
        x = x.to(device)
        y = y.to(device)
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * x.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == y).sum().item()
        total += x.size(0)

        pbar.set_postfix(loss=f"{loss.item():.4f}", acc=f"{(correct / total):.4f}")
    return running_loss / total, correct / total

def val_epoch(model, device, loader, criterion):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            running_loss += loss.item() * x.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == y).sum().item()
            total += x.size(0)
    return running_loss / total, correct / total

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, default='ImageNet-Val')
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--n_classes', type=int, default=5)
    parser.add_argument('--freeze_backbone', action='store_true')
    parser.add_argument('--save', type=str, default='resnet50_first5.pth')
    args = parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # use utils to get filtered loaders (first n_classes)
    train_loader, val_loader, _, _ = utils.get_loaders_n_classes(args.data_dir, args.batch_size, args.n_classes)

    # load pretrained resnet50 wrapped by utils (TransClassifier applies normalization)
    model_wrapped = utils.get_model('rn50_c1000')  # returns TransClassifier(transform, resnet)

    # access inner resnet and replace final fc
    base = model_wrapped.model if hasattr(model_wrapped, 'model') else model_wrapped
    in_features = base.fc.in_features
    base.fc = nn.Linear(in_features, args.n_classes)

    # move to device and set train mode
    model_wrapped = model_wrapped.to(device)
    model_wrapped.train()
    model = model_wrapped

    # handle freezing backbone: disable all then enable fc params
    if args.freeze_backbone:
        for p in model.parameters():
            p.requires_grad = False
        if hasattr(model, 'model'):
            for p in model.model.fc.parameters():
                p.requires_grad = True
        else:
            for p in model.fc.parameters():
                p.requires_grad = True

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr)

    best_val_acc = 0.0
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_epoch(model, device, train_loader, optimizer, criterion)
        val_loss, val_acc = val_epoch(model, device, val_loader, criterion)
        print(f"Epoch {epoch}/{args.epochs}  train_loss={train_loss:.4f} train_acc={train_acc:.4f}  val_loss={val_loss:.4f} val_acc={val_acc:.4f}")
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({'model_state': model.state_dict(), 'args': vars(args)}, args.save)

if __name__ == "__main__":
    main()