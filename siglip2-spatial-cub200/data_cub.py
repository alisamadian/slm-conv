"""CUB-200-2011 download, parsing, transforms and DataLoaders."""

import os
import random
import tarfile
import urllib.request
from typing import List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm.auto import tqdm

CUB_URL = "https://data.caltech.edu/records/65de6-vp158/files/CUB_200_2011.tgz"
CUB_NUM_TRAIN = 5994
CUB_NUM_TEST = 5794
CUB_NUM_CLASSES = 200

# Exact SigLIP 2 normalisation.
SIGLIP_MEAN = (0.5, 0.5, 0.5)
SIGLIP_STD = (0.5, 0.5, 0.5)


# --------------------------------------------------------------------------- #
# Download / extraction
# --------------------------------------------------------------------------- #
def _download(url: str, dst: str) -> None:
    """Stream-download ``url`` to ``dst`` with a progress bar (atomic via .part)."""
    part = dst + ".part"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req) as resp, open(part, "wb") as f:
        total = int(resp.headers.get("Content-Length", 0)) or None
        with tqdm(total=total, unit="B", unit_scale=True, unit_divisor=1024,
                  desc=f"Downloading {os.path.basename(dst)}") as pbar:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
                pbar.update(len(chunk))
    os.replace(part, dst)


def _safe_extract(archive: str, dst_dir: str) -> None:
    """Extract a tar archive while refusing path traversal / links outside dst_dir."""
    dst_real = os.path.realpath(dst_dir)
    with tarfile.open(archive, "r:gz") as tar:
        members = tar.getmembers()
        for m in members:
            target = os.path.realpath(os.path.join(dst_real, m.name))
            if os.path.commonpath([dst_real, target]) != dst_real:
                raise RuntimeError(f"Unsafe path in archive: {m.name}")
            if m.issym() or m.islnk() or m.isdev():
                raise RuntimeError(f"Unsupported link/device member in archive: {m.name}")
        if hasattr(tarfile, "data_filter"):  # Python >= 3.12 / patched 3.8+
            tar.extractall(dst_real, members=members, filter="data")
        else:
            tar.extractall(dst_real, members=members)


def ensure_cub200(data_dir: str) -> None:
    """Download and extract CUB-200-2011 unless ``<data_dir>/images.txt`` already exists."""
    if os.path.isfile(os.path.join(data_dir, "images.txt")):
        print(f"[data] CUB-200-2011 found at {data_dir}")
        return

    parent = os.path.dirname(os.path.abspath(data_dir))
    os.makedirs(parent, exist_ok=True)
    archive = os.path.join(parent, "CUB_200_2011.tgz")

    if not os.path.isfile(archive):
        print(f"[data] Downloading CUB-200-2011 to {parent}")
        _download(CUB_URL, archive)

    print(f"[data] Extracting {archive}")
    _safe_extract(archive, parent)
    os.remove(archive)

    if not os.path.isfile(os.path.join(data_dir, "images.txt")):
        raise FileNotFoundError(
            f"Extraction finished but {data_dir}/images.txt was not found. The archive "
            f"extracts to '{os.path.join(parent, 'CUB_200_2011')}'; make sure "
            f"Config.data_dir points there."
        )
    print(f"[data] CUB-200-2011 ready at {data_dir}")


# --------------------------------------------------------------------------- #
# Metadata
# --------------------------------------------------------------------------- #
def _read_pairs(path: str) -> List[Tuple[int, str]]:
    pairs = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            idx, value = line.split(" ", 1)
            pairs.append((int(idx), value.strip()))
    return pairs


def load_cub_class_names(data_dir: str) -> List[str]:
    """``"001.Black_footed_Albatross"`` -> ``"black footed albatross"`` (ordered by class id)."""
    pairs = sorted(_read_pairs(os.path.join(data_dir, "classes.txt")), key=lambda p: p[0])
    names = []
    for _, raw in pairs:
        name = raw.split(".", 1)[1] if "." in raw else raw
        names.append(" ".join(name.replace("_", " ").lower().split()))
    if len(names) != CUB_NUM_CLASSES:
        raise ValueError(f"Expected {CUB_NUM_CLASSES} classes, found {len(names)}")
    return names


# --------------------------------------------------------------------------- #
# Transforms / Dataset
# --------------------------------------------------------------------------- #
def build_transforms(image_size: int = 384, train: bool = True) -> transforms.Compose:
    if train:
        return transforms.Compose([
            transforms.RandomResizedCrop(image_size, scale=(0.75, 1.0)),
            transforms.RandomHorizontalFlip(0.5),
            transforms.ToTensor(),
            transforms.Normalize(SIGLIP_MEAN, SIGLIP_STD),
        ])
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(SIGLIP_MEAN, SIGLIP_STD),
    ])


class CUB200Dataset(Dataset):
    """Official CUB-200-2011 split: 5,994 train / 5,794 test images, labels 0..199."""

    def __init__(self, data_dir: str, train: bool = True, transform: Optional[transforms.Compose] = None):
        self.data_dir = data_dir
        self.train = train
        self.transform = transform

        images = dict(_read_pairs(os.path.join(data_dir, "images.txt")))
        labels = {i: int(v) - 1 for i, v in _read_pairs(os.path.join(data_dir, "image_class_labels.txt"))}
        split = {i: int(v) for i, v in _read_pairs(os.path.join(data_dir, "train_test_split.txt"))}

        want = 1 if train else 0
        self.samples: List[Tuple[str, int]] = [
            (os.path.join(data_dir, "images", images[i]), labels[i])
            for i in sorted(images)
            if split[i] == want
        ]

        expected = CUB_NUM_TRAIN if train else CUB_NUM_TEST
        if len(self.samples) != expected:
            raise ValueError(f"Expected {expected} {'train' if train else 'test'} images, found {len(self.samples)}")
        if not all(0 <= y < CUB_NUM_CLASSES for _, y in self.samples):
            raise ValueError("Labels outside 0..199 found")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        with Image.open(path) as img:
            img = img.convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, label


# --------------------------------------------------------------------------- #
# DataLoaders
# --------------------------------------------------------------------------- #
def _seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def build_dataloaders(cfg, generator: Optional[torch.Generator] = None, train: bool = True):
    """Return ``(train_loader, test_loader)``; ``train_loader`` is None when ``train=False``."""
    test_ds = CUB200Dataset(cfg.data_dir, train=False, transform=build_transforms(cfg.image_size, train=False))
    test_loader = DataLoader(
        test_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers,
        pin_memory=True, worker_init_fn=_seed_worker,
    )
    train_loader = None
    if train:
        train_ds = CUB200Dataset(cfg.data_dir, train=True, transform=build_transforms(cfg.image_size, train=True))
        train_loader = DataLoader(
            train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers,
            pin_memory=True, worker_init_fn=_seed_worker, generator=generator,
        )
    return train_loader, test_loader
