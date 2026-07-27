import os

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from option import args
from data.make_label_noise import v6_get_noisy_label, noisify


class IndexedPathMNIST(Dataset):
    def __init__(self, split, root, transform=None, download=True):
        from medmnist import PathMNIST

        self.base = PathMNIST(
            split=split,
            root=root,
            transform=transform,
            download=download,
        )

        self.split = split
        self.transform = transform

        # labels vêm como array shape [N, 1]
        self.targets = self.base.labels.squeeze().astype(int).tolist()

        # Compatibilidade com funções de ruído do RTM_LNL,
        # que esperam datasets no estilo CIFAR com atributo .data
        if hasattr(self.base, "imgs"):
            self.data = self.base.imgs
        elif hasattr(self.base, "data"):
            self.data = self.base.data
        else:
            self.data = np.zeros((len(self.targets), 1))

    def __getitem__(self, index):
        img, _ = self.base[index]
        target = int(self.targets[index])
        return img, target, index

    def __len__(self):
        return len(self.targets)


def get_pathmnist_transforms():
    # PathMNIST é RGB 28x28
    train_transform = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(28, padding=4),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])

    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])

    return train_transform, test_transform


def get_pathmnist_data(flip_percentage):
    os.makedirs(args.data_path, exist_ok=True)

    train_transform, test_transform = get_pathmnist_transforms()

    raw_train_data = IndexedPathMNIST(
        split="train",
        root=args.data_path,
        transform=train_transform,
        download=True,
    )

    val_data = IndexedPathMNIST(
        split="val",
        root=args.data_path,
        transform=test_transform,
        download=True,
    )

    test_data = IndexedPathMNIST(
        split="test",
        root=args.data_path,
        transform=test_transform,
        download=True,
    )

    original_targets = torch.LongTensor(raw_train_data.targets)

    num_classes = 9

    if args.noise_type == "ILN":
        train_data_for_noise = IndexedPathMNIST(
            split="train",
            root=args.data_path,
            transform=transforms.ToTensor(),
            download=True,
        )
        new_targets = v6_get_noisy_label(
            flip_percentage,
            train_data_for_noise,
            train_data_for_noise.targets,
        )

    elif args.noise_type == "pairflip" or args.noise_type == "symmetric":
        new_targets, _ = noisify(num_classes, raw_train_data.targets)

    else:
        raise NotImplementedError(f"Noise type not implemented: {args.noise_type}")

    new_targets = torch.LongTensor(new_targets).view(-1)

    is_noise = (new_targets != original_targets).float().to(args.device)

    raw_train_data.targets = new_targets.cpu().numpy().astype(int).tolist()

    train_data_loader = DataLoader(
        dataset=raw_train_data,
        shuffle=True,
        pin_memory=False,
        batch_size=args.batch_size,
        num_workers=args.n_threads,
    )

    val_data_loader = DataLoader(
        dataset=val_data,
        shuffle=False,
        pin_memory=False,
        batch_size=args.batch_size,
        num_workers=args.n_threads,
    )

    test_data_loader = DataLoader(
        dataset=test_data,
        shuffle=False,
        pin_memory=False,
        batch_size=args.batch_size,
        num_workers=args.n_threads,
    )

    return raw_train_data, train_data_loader, val_data_loader, test_data_loader, is_noise