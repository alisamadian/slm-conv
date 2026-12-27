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
            transforms.RandomResizedCrop(image_size, scale=(0.6, 1.0)),
            transforms.RandomHorizontalFlip(0.5),
            transforms.ToTensor(),
            transforms.Normalize(SIGLIP_MEAN, SIGLIP_STD),
        ])
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(SIGLIP_MEAN, SIGLIP_STD),
    ])


def _official_split(data_dir: str) -> Tuple[List[Tuple[int, str, int]], List[Tuple[int, str, int]]]:
    """Return official (train, test) lists of ``(image_id, path, label)``; labels 0..199."""
    images = dict(_read_pairs(os.path.join(data_dir, "images.txt")))
    labels = {i: int(v) - 1 for i, v in _read_pairs(os.path.join(data_dir, "image_class_labels.txt"))}
    is_train = {i: int(v) for i, v in _read_pairs(os.path.join(data_dir, "train_test_split.txt"))}

    train, test = [], []
    for i in sorted(images):
        item = (i, os.path.join(data_dir, "images", images[i]), labels[i])
        (train if is_train[i] == 1 else test).append(item)

    if len(train) != CUB_NUM_TRAIN or len(test) != CUB_NUM_TEST:
        raise ValueError(f"Expected {CUB_NUM_TRAIN}/{CUB_NUM_TEST} train/test images, "
                         f"found {len(train)}/{len(test)}")
    if not all(0 <= y < CUB_NUM_CLASSES for _, _, y in train + test):
        raise ValueError("Labels outside 0..199 found")
    return train, test


def _stratified_val_ids(train: List[Tuple[int, str, int]], val_fraction: float, split_seed: int) -> set:
    """Pick ``round(val_fraction * n_c)`` (>= 1) image ids per class with a fixed seed."""
    rng = np.random.RandomState(split_seed)
    by_class = {}
    for image_id, _, label in train:
        by_class.setdefault(label, []).append(image_id)
    val_ids = set()
    for label in sorted(by_class):
        ids = sorted(by_class[label])
        k = max(1, int(round(val_fraction * len(ids))))
        val_ids.update(rng.choice(ids, size=k, replace=False).tolist())
    return val_ids


class CUB200Dataset(Dataset):
    """CUB-200-2011 with the official test split and a held-out validation split.

    ``split``:
      * ``"train"`` - official train images minus the validation images
      * ``"val"``   - ``val_fraction`` of each class's official train images (fixed ``split_seed``)
      * ``"test"``  - the 5,794 official test images (never used for training or model selection)
    """

    def __init__(self, data_dir: str, split: str = "train", transform: Optional[transforms.Compose] = None,
                 val_fraction: float = 0.1, split_seed: int = 0):
        if split not in ("train", "val", "test"):
            raise ValueError(f"split must be 'train', 'val' or 'test', got {split!r}")
        self.data_dir = data_dir
        self.split = split
        self.transform = transform

        train, test = _official_split(data_dir)
        if split == "test":
            items = test
        else:
            val_ids = _stratified_val_ids(train, val_fraction, split_seed) if val_fraction > 0 else set()
            items = [t for t in train if (t[0] in val_ids) == (split == "val")]
            if split == "val" and not items:
                raise ValueError("Validation split is empty; set val_fraction > 0")

        self.image_ids: List[int] = [i for i, _, _ in items]
        self.samples: List[Tuple[str, int]] = [(p, y) for _, p, y in items]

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


def build_dataloader(cfg, split: str, generator: Optional[torch.Generator] = None) -> DataLoader:
    """Train loader is shuffled + augmented; val/test loaders are ordered + deterministic."""
    is_train = split == "train"
    ds = CUB200Dataset(cfg.data_dir, split=split, transform=build_transforms(cfg.image_size, train=is_train),
                       val_fraction=cfg.val_fraction, split_seed=cfg.split_seed)
    return DataLoader(
        ds, batch_size=cfg.batch_size, shuffle=is_train, num_workers=cfg.num_workers, pin_memory=True,
        worker_init_fn=_seed_worker, generator=generator if is_train else None,
    )


def check_no_leakage(cfg) -> Tuple[int, int, int]:
    """Assert train / val / test are pairwise disjoint and train + val == official train."""
    ids = {s: set(CUB200Dataset(cfg.data_dir, split=s, val_fraction=cfg.val_fraction,
                                split_seed=cfg.split_seed).image_ids) for s in ("train", "val", "test")}
    assert not ids["train"] & ids["val"], "train/val overlap"
    assert not ids["train"] & ids["test"], "train/test overlap"
    assert not ids["val"] & ids["test"], "val/test overlap"
    assert len(ids["train"]) + len(ids["val"]) == CUB_NUM_TRAIN, "train + val != official train"
    assert len(ids["test"]) == CUB_NUM_TEST, "test != official test"
    return len(ids["train"]), len(ids["val"]), len(ids["test"])
