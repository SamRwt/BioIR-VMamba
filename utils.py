from collections import defaultdict
import pickle
import argparse
import torch
import random
import numpy as np
import torch.nn.functional as F
import torch.nn as nn
from torch.utils.data import DataLoader , Subset
from torchvision import transforms, datasets
import torchvision.models as models
from torchvision.datasets import ImageFolder
import os
from net.model import BioIR
import warnings

warnings.filterwarnings("ignore")
_DEFENSES = {}
_ATTACKS = {}

class TransClassifier(torch.nn.Module):
    def __init__(self, trans, classifier_model):
        super().__init__()
        self.model = classifier_model
        self.trans = trans

    def forward(self, x):
        return self.model(self.trans(x))
    
class RevDiff(torch.nn.Module):
    def __init__(self, diffusion):
        super().__init__()
        self.model = diffusion

    def forward(self, x, t):
        return self.model(t,x)


def register(cls=None, *, name=None, funcs='defenses'):
    """A decorator for registering model classes."""

    dic = eval('_' + funcs.upper())

    def _register(cls):
        if name is None:
            local_name = cls.__name__
        else:
            local_name = name
        if local_name in dic:
            raise ValueError(
                f'Already registered model with name: {local_name}')
        dic[local_name] = cls
        return cls

    if cls is None:
        return _register
    else:
        return _register(cls)


def set_seed(seed=1):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def update_log(log, dic, dim=0):
    for k, v in dic.items():
        v = v.detach()
        if k not in log:
            log[k] = v
        else:
            log[k] = torch.cat((log[k], v), dim)
    return log


def save_dict(dic, path):
    with open(path, 'wb') as f:
        pickle.dump(dic, f)


def load_dict(path):
    with open(path, 'rb') as f:
        dic = pickle.load(f)
    return dic


def clamp(x, ori_x, eps, p=2):
    if p == 'inf':
        return torch.clamp(x, ori_x - eps, ori_x + eps)
    else:
        norm = torch.norm(x - ori_x, dim=(1, 2, 3), p=p, keepdim=True)
        rescale = torch.min(eps / norm, torch.ones_like(norm)).detach()
        return rescale * (x - ori_x) + ori_x


def dlr_loss(logits, y):
    logits_sorted, ind_sorted = logits.sort(dim=1)
    ind = (ind_sorted[:, -1] == y).float()
    u = torch.arange(logits.shape[0])

    return -(logits[u, y] - logits_sorted[:, -2] * ind - logits_sorted[:, -1] * (
        1. - ind)) / (logits_sorted[:, -1] - logits_sorted[:, -3] + 1e-3)


def cw_loss(logits, y):
    idx_onehot = torch.nn.functional.one_hot(y, num_classes=logits.size()[1])
    loss = (logits - 1e5 * idx_onehot).max(1)[0] - (logits * idx_onehot).sum(1)
    return loss


def judge_success(logits, y, y_target=None):
    if y_target is None:
        return logits.max(1)[1] != y
    else:
        return logits.max(1)[1] == y_target


def get_model(model_name,conf=None):

    if model_name == 'BioIr_c1000':
        class BioIRModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.model = BioIR() 
            def forward(self,x):
                return self.model(x)

        model = BioIRModel()
        checkpoint = torch.load("bioir_clean_output_ddp_0123/checkpoints/epochepoch=01-val_lossval_loss=0.000021_sigma=0.ckpt", weights_only=False)
        model.load_state_dict(checkpoint['state_dict'])
        model.cuda().eval()
        return model
    elif model_name == 'BioIr_c1000_new':
        class BioIRModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.net = BioIR() 
            def forward(self,x):
                return self.net(x)

        model = BioIRModel()
        model.cuda()
        return model

    elif model_name == 'wrn_c10':
        mean = [0.4914, 0.4822, 0.4465]
        std = [0.2471, 0.2435, 0.2616]
        transform = transforms.Normalize(mean, std)
        model = torch.load("./resources/checkpoints/victims/wide-resnet-c10.t7", weights_only=False)['net']
        model.eval()
        model.to('cuda')
        # model_trans = lambda x: model(transform(x))
        model_trans = TransClassifier(transform, model)
        model_trans.eval()
        return model_trans
    elif model_name == 'wrn_c100':
        mean = [0.5071, 0.4867, 0.4408]
        std = [0.2675, 0.2565, 0.2761]
        transform = transforms.Normalize(mean, std)
        model = torch.load("./resources/checkpoints/victims/wide-resnet-c100.t7", weights_only=False)['net']
        model.eval()
        model.to('cuda')
        # model_trans = lambda x: model(transform(x))
        model_trans = TransClassifier(transform, model)
        model_trans.eval()
        return model_trans
    elif model_name == 'rn50_c1000':
        transform = transforms.Normalize(mean=[0.485, 0.456, 0.406],std=[0.229, 0.224, 0.225])
        model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        #model.fc=nn.Linear(model.fc.in_features, 5)  # ensure output is 1000 classes
        model.eval()
        model.to('cuda')
        model_trans = TransClassifier(transform, model)
        #model_trans.load_state_dict(torch.load("./resources/image_net/resnet50_first5.pth", weights_only=False)['model_state'])
        model_trans.eval()
        #print(out.shape)
        return model_trans
    elif model_name == 'rn18_c1000':
        transform = transforms.Normalize(mean=[0.485, 0.456, 0.406],std=[0.229, 0.224, 0.225])
        model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        model.eval()
        model.to('cuda')
        model_trans = TransClassifier(transform, model)
        model_trans.eval()
        return model_trans
    elif model_name == 'rn101_c1000':
        transform = transforms.Normalize(mean=[0.485, 0.456, 0.406],std=[0.229, 0.224, 0.225])
        model = models.resnet101(weights=models.ResNet101_Weights.IMAGENET1K_V2)
        model.eval()
        model.to('cuda')
        model_trans = TransClassifier(transform, model)
        model_trans.eval()
        return model_trans
    elif model_name == 'vssm_tiny':
        transform = transforms.Normalize(mean=[0.485, 0.456, 0.406],std=[0.229, 0.224, 0.225])
        from MambaRobustness.classification.models import build_vssm_models_
        model = build_vssm_models_(cfg='vssm_tiny', ckpt=False)
        ckpt_path = "/storage/d23032/wrn_BioIr/MambaRobustness/pretrained_weights/vmamba_tiny_e292.pth"
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if "model" in ckpt:
            state_dict = ckpt["model"]
        elif "model_ema" in ckpt:
            state_dict = ckpt["model_ema"]
        else:
            state_dict = ckpt
        model.load_state_dict(state_dict, strict=False)
        model.eval()
        model.to('cuda')
        model_trans = TransClassifier(transform, model)
        model_trans.eval()
        return model

def get_defense(defense_method):
    return _DEFENSES[defense_method]


def get_attacker(attack_method):
    return _ATTACKS[attack_method]


def get_loss_func(loss_name):
    if loss_name == 'CE':
        return torch.nn.CrossEntropyLoss(reduction='none')
    if loss_name == 'DLR':
        return dlr_loss
    if loss_name == 'CW':
        return cw_loss


# def get_val_loader(data_path, batch_size, n_samples):
#     transform = transforms.Compose([
#         transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
#         transforms.CenterCrop(224),
#         transforms.ToTensor(),
#     ])
#     n_samples_per_class = n_samples // 1000  # Assuming 1000 classes in ImageNet
#     val_dataset = ImageFolder(root=os.path.join(data_path, "val"), transform=transform)

#     # Group indices by class
#     class_to_indices = defaultdict(list)
#     for idx, (_, label) in enumerate(val_dataset.samples):
#         class_to_indices[label].append(idx)

#     # Select equal samples per class
#     selected_indices = []
#     for label, indices in class_to_indices.items():
#         selected = random.sample(indices, min(n_samples_per_class, len(indices)))
#         selected_indices.extend(selected)

#     # Create subset
#     val_dataset = Subset(val_dataset, selected_indices)

#     val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
#     return val_loader, val_dataset


def get_loaders_n_classes(data_path, batch_size, n_classes):

    transform = transforms.Compose([
        transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
    ])

    # ---- Train dataset ----
    train_dataset = ImageFolder(
        root=os.path.join(data_path, "train"),
        transform=transform
    )

    class_to_idx = train_dataset.class_to_idx
    sorted_classes = sorted(class_to_idx.items(), key=lambda x: x[1])

    selected_class_ids = set(cls_id for _, cls_id in sorted_classes[:n_classes])

    train_indices = [
        idx for idx, (_, label) in enumerate(train_dataset.samples)
        if label in selected_class_ids
    ]

    train_subset = Subset(train_dataset, train_indices)

    # ---- Validation dataset ----
    val_dataset = ImageFolder(
        root=os.path.join(data_path, "val"),
        transform=transform
    )

    val_indices = [
        idx for idx, (_, label) in enumerate(val_dataset.samples)
        if label in selected_class_ids
    ]

    val_subset = Subset(val_dataset, val_indices)

    # ---- Loaders ----
    train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_subset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, train_subset, val_subset


def get_dataloader(cfg,return_dataset=False):
    set_seed(cfg.SEED)
    if cfg.DATA.NAME == 'CIFAR10':
        dataset = get_CIFAR10_test(batch_size=cfg.DATA.BATCH_SIZE,return_dataset=True)
        test_loader = get_CIFAR10_test(batch_size=cfg.DATA.BATCH_SIZE)
        test_loader = [item for i, item in 
        enumerate(test_loader) if i < cfg.DATA.NUM // cfg.DATA.BATCH_SIZE]
    if cfg.DATA.NAME == 'CIFAR100':
        dataset = get_CIFAR100_test(batch_size=cfg.DATA.BATCH_SIZE,return_dataset=True)
        test_loader = get_CIFAR100_test(batch_size=cfg.DATA.BATCH_SIZE)
        test_loader = [item for i, item in 
        enumerate(test_loader) if i < cfg.DATA.NUM // cfg.DATA.BATCH_SIZE]
    if cfg.DATA.NAME == 'imagenette':
        transform = transforms.Compose(
            [transforms.Resize((256, 256)), transforms.ToTensor(),])
        dataset = datasets.ImageFolder("./resources/datasets/imagenette2-160/val/", 
            transform=transform)
        test_loader = DataLoader(
            dataset, batch_size=cfg.DATA.BATCH_SIZE, shuffle=True)
        test_loader = [item for i, item in 
            enumerate(test_loader) if i < cfg.DATA.NUM // cfg.DATA.BATCH_SIZE]
    if return_dataset:
        return Subset(dataset , indices = list(range(cfg.DATA.NUM)))
    return test_loader


def dict2namespace(config):
    namespace = argparse.Namespace()
    for key, value in config.items():
        if isinstance(value, dict):
            new_value = dict2namespace(value)
        else:
            new_value = value
        setattr(namespace, key, new_value)
    return namespace


def get_CIFAR10_test(batch_size=256, num_workers=0,
    pin_memory=True, transform=transforms.Compose([transforms.ToTensor(),]),return_dataset=False):
    dataset = datasets.CIFAR10(root='./resources/datasets/CIFAR10/', train=False, 
                               download=True, transform=transform)
    loader = DataLoader(dataset, batch_size=batch_size,
                        num_workers=num_workers, pin_memory=pin_memory, shuffle=False)
    if return_dataset:
        return dataset
    return loader


def get_CIFAR100_test(batch_size=256, num_workers=0,
    pin_memory=True, transform=transforms.Compose([transforms.ToTensor(),]),return_dataset=False):
    dataset = datasets.CIFAR100(root='./resources/datasets/CIFAR100/', train=False, 
                               download=True, transform=transform)
    loader = DataLoader(dataset, batch_size=batch_size,
                        num_workers=num_workers, pin_memory=pin_memory, shuffle=False)
    if return_dataset:
        return dataset
    return loader


def get_training_set(dataset, batch_size):
    if dataset == 'CIFAR10':
        dataset = datasets.CIFAR10(root='./resources/datasets/CIFAR10/', train=True, 
                                download=True, transform=transforms.ToTensor())
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    elif dataset == 'CIFAR100':
        dataset = datasets.CIFAR100(root='./resources/datasets/CIFAR100/', train=True, 
                                download=True, transform=transforms.ToTensor())
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    elif dataset == 'imagenet':
        #iske liye we have to manualy download the xip and put it in this location
        dataset = datasets.ImageNet(root='./resources/datasets/imagenet/', train=True,
                                    download=True, transform=transforms.ToTensor())
    else:
        raise Exception(f"{dataset} is not implemented!")
    #return Subset(dataset , indices = list(range(batch_size)))   #chnage it to loader later
    return loader
