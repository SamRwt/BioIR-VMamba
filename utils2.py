import os
import random
import numpy as np
import torch
from typing import Optional, List, Dict
import json
from torch.utils.data import DataLoader, Subset, DistributedSampler
from torchvision import transforms
from torchvision.datasets import ImageFolder


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

# def get_imagenet_loaders(data_dir: str, batch_size: int, num_workers: int = 4, image_size: int = 224):
#     """
#     DDP-safe ImageNet dataloaders.

#     Expected structure:
#         data_dir/
#             train/
#             val/

#     Returns:
#         train_loader, val_loader, train_dataset, val_dataset
#     """

#     train_dir = os.path.join(data_dir, "train")
#     val_dir = os.path.join(data_dir, "val")

#     if not os.path.isdir(train_dir):
#         raise FileNotFoundError(f"Train directory not found: {train_dir}")
#     if not os.path.isdir(val_dir):
#         raise FileNotFoundError(f"Val directory not found: {val_dir}")

#     transform = transforms.Compose([
#         transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
#         transforms.CenterCrop(image_size),
#         transforms.ToTensor(),
#     ])

#     train_dataset = ImageFolder(root=train_dir, transform=transform)
#     val_dataset = ImageFolder(root=val_dir, transform=transform)

#     # 🔥 Detect if running in distributed mode
#     is_distributed = torch.distributed.is_available() and torch.distributed.is_initialized()
#     print(f'available: {torch.distributed.is_available()}')
#     print(f'initialized: {torch.distributed.is_initialized()}')
#     print(f"Distributed mode: {is_distributed}")
#     if is_distributed:
#         train_sampler = DistributedSampler(train_dataset, shuffle=True)
#         val_sampler = DistributedSampler(val_dataset, shuffle=False)
#     else:
#         train_sampler = None
#         val_sampler = None

#     train_loader = DataLoader(
#         train_dataset,
#         batch_size=batch_size,
#         shuffle=(train_sampler is None),  # only shuffle if NOT distributed
#         sampler=train_sampler,
#         num_workers=num_workers,
#         pin_memory=True,
#         persistent_workers=(num_workers > 0),
#         drop_last=True,   # 🔥 important for DDP stability
#     )

#     val_loader = DataLoader(
#         val_dataset,
#         batch_size=batch_size,
#         shuffle=False,
#         sampler=val_sampler,
#         num_workers=num_workers,
#         pin_memory=True,
#         persistent_workers=(num_workers > 0),
#         drop_last=False,
#     )

#     return train_loader, val_loader, train_dataset, val_dataset

def get_imagenet_loaders(
    data_dir: str,
    batch_size: int,
    num_workers: int = 4,
    image_size: int = 224,
    labels_json: Optional[str] = None,  
    num_classes: Optional[int] = None,
    selection: str = "first",  # 'first' or 'random'
    seed: int = 42,
    return_class_names: bool = False,
):
    """
    Expects ImageNet directory structure like:

    data_dir/
        train/
            class1/
            class2/
            ...
        val/
            class1/
            class2/
            ...

    Returns:
        train_loader, val_loader, train_dataset, val_dataset
    """

    train_dir = os.path.join(data_dir, "train")
    val_dir = os.path.join(data_dir, "val")

    if not os.path.isdir(train_dir):
        raise FileNotFoundError(f"Train directory not found: {train_dir}")
    if not os.path.isdir(val_dir):
        raise FileNotFoundError(f"Val directory not found: {val_dir}")

    transform = transforms.Compose([
        transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
    ])

    train_dataset = ImageFolder(root=train_dir, transform=transform)
    # If user requested a subset of classes, select and build remapped subsets
    class RemappedSubset(Subset):
        """Subset that remaps original class ids to a contiguous 0..(K-1) range."""
        def __init__(self, dataset, indices: List[int], old_to_new: Dict[int, int]):
            super().__init__(dataset, indices)
            self.old_to_new = old_to_new

        def __getitem__(self, idx: int):
            x, y = self.dataset[self.indices[idx]]
            return x, self.old_to_new[int(y)]

    selected_class_names: Optional[List[str]] = None

    all_classes = list(train_dataset.classes)
    if labels_json is not None:
        if not os.path.isfile(labels_json):
            raise FileNotFoundError(f"Labels file not found: {labels_json}")
            
        with open(labels_json, 'r') as f:
            labels_data = json.load(f)
            
        # Handle depending on whether the JSON is a list of names or a dict mapping names to something else
        selected_class_names = list(labels_data.keys())

    elif num_classes is not None:
        if num_classes <= 0:
            raise ValueError("num_classes must be > 0")
        all_classes = list(train_dataset.classes)
        if num_classes > len(all_classes):
            raise ValueError(f"num_classes ({num_classes}) > available classes ({len(all_classes)})")

        rng = random.Random(seed)
        if selection == "random":
            selected_class_names = rng.sample(all_classes, num_classes)
        else:
            # deterministic ordering (alphabetical by class name as reported by ImageFolder)
            selected_class_names = all_classes[:num_classes]

        # map original class indices to new contiguous indices
        class_to_idx = train_dataset.class_to_idx
        selected_old_ids = [class_to_idx[cname] for cname in selected_class_names]
        old_to_new = {old: new for new, old in enumerate(selected_old_ids)}

        train_indices = [
            idx for idx, (_, label) in enumerate(train_dataset.samples) if label in old_to_new
        ]
        train_dataset = RemappedSubset(train_dataset, train_indices, old_to_new)

    if selected_class_names is not None:
        class_to_idx = train_dataset.class_to_idx
        selected_old_ids = [class_to_idx[cname] for cname in selected_class_names]
        old_to_new = {old: new for new, old in enumerate(selected_old_ids)}

        train_indices = [
            idx for idx, (_, label) in enumerate(train_dataset.samples) if label in old_to_new
        ]
        train_dataset = RemappedSubset(train_dataset, train_indices, old_to_new)

#############################################################################
    # class_to_idx = train_dataset.class_to_idx
    # sorted_classes = sorted(class_to_idx.items(), key=lambda x: x[1])

    # selected_class_ids = set(cls_id for _, cls_id in sorted_classes[:2])

    # train_indices = [
    #     idx for idx, (_, label) in enumerate(train_dataset.samples)
    #     if label in selected_class_ids
    # ]

    # train_subset = Subset(train_dataset, train_indices)
##################################################################################


    val_dataset = ImageFolder(root=val_dir, transform=transform)
    
    if selected_class_names is not None:
        class_to_idx_val = val_dataset.class_to_idx
        selected_old_ids_val = [class_to_idx_val[cname] for cname in selected_class_names]
        old_to_new_val = {old: new for new, old in enumerate(selected_old_ids_val)}

        val_indices = [
            idx for idx, (_, label) in enumerate(val_dataset.samples) if label in old_to_new_val
        ]
        val_dataset = RemappedSubset(val_dataset, val_indices, old_to_new_val)

    elif num_classes is not None:
        # apply same class selection and remapping to val
        if selected_class_names is None:
            # should not happen, but guard
            all_classes = list(val_dataset.classes)
            selected_class_names = all_classes[:num_classes]
        class_to_idx_val = val_dataset.class_to_idx
        # ensure classes exist in val (ImageNet val class names match train)
        selected_old_ids_val = [class_to_idx_val[cname] for cname in selected_class_names]
        old_to_new_val = {old: new for new, old in enumerate(selected_old_ids_val)}

        val_indices = [
            idx for idx, (_, label) in enumerate(val_dataset.samples) if label in old_to_new_val
        ]
        val_dataset = RemappedSubset(val_dataset, val_indices, old_to_new_val)
############################################################################
    # val_indices = [
    #     idx for idx, (_, label) in enumerate(val_dataset.samples)
    #     if label in selected_class_ids
    # ]

    # val_subset = Subset(val_dataset, val_indices)
#############################################################################
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
        drop_last=True,   # 🔥 important for DDP stability
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
        drop_last=False,
    )

    if return_class_names:
        return train_loader, val_loader, train_dataset, val_dataset, selected_class_names
    return train_loader, val_loader, train_dataset, val_dataset