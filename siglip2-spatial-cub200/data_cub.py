"""Download, parsing, transforms and DataLoaders for the FGVC Big Three (CUB-200, FGVC-Aircraft, Stanford Cars)."""

import gc
import io
import json
import os
import random
import shutil
import tarfile
import urllib.request
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm.auto import tqdm

from config import DATASET_SPECS

CUB_URL = "https://data.caltech.edu/records/65de6-vp158/files/CUB_200_2011.tgz"
AIRCRAFT_TAR_URL = "https://www.robots.ox.ac.uk/~vgg/data/fgvc-aircraft/archives/fgvc-aircraft-2013b.tar.gz"

AIRCRAFT_HF_REPO = "dpdl-benchmark/fgvc_aircraft"
AIRCRAFT_HF_SHARDS = (
    ("train", "data/train-00000-of-00002.parquet", 1),
    ("train", "data/train-00001-of-00002.parquet", 1),
    ("val", "data/validation-00000-of-00002.parquet", 1),
    ("val", "data/validation-00001-of-00002.parquet", 1),
    ("test", "data/test-00000-of-00002.parquet", 0),
    ("test", "data/test-00001-of-00002.parquet", 0),
)

CARS_HF_REPO = "tanganke/stanford_cars"
CARS_HF_SHARDS = (
    ("train", "data/train-00000-of-00002.parquet", 1),
    ("train", "data/train-00001-of-00002.parquet", 1),
    ("test", "data/test-00000-of-00002.parquet", 0),
    ("test", "data/test-00001-of-00002.parquet", 0),
)

# Legacy module constants kept for backward compatibility (and synthetic CUB tests).
CUB_NUM_TRAIN = 5994
CUB_NUM_TEST = 5794
CUB_NUM_CLASSES = 200

# Exact SigLIP 2 and OpenAI CLIP image normalisations.
SIGLIP_MEAN = (0.5, 0.5, 0.5)
SIGLIP_STD = (0.5, 0.5, 0.5)
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def is_clip_backbone(model_id: str) -> bool:
    """True for CLIP-family checkpoints (e.g. openai/clip-vit-large-patch14-336), False for SigLIP."""
    mid = (model_id or "").lower()
    return ("clip" in mid) and ("siglip" not in mid)


def _expected_counts(dataset: str) -> Tuple[int, int, int]:
    if dataset == "cub200":
        return CUB_NUM_TRAIN, CUB_NUM_TEST, CUB_NUM_CLASSES
    spec = DATASET_SPECS[dataset]
    return int(spec["num_train"]), int(spec["num_test"]), int(spec["num_classes"])


# --------------------------------------------------------------------------- #
# Download / extraction / manifest helpers
# --------------------------------------------------------------------------- #
def _download(url: str, dst: str) -> None:
    """Stream-download ``url`` to ``dst`` with a progress bar (atomic via .part)."""
    part = dst + ".part"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as resp, open(part, "wb") as f:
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


def _compose_canonical_name(parent: str, child: str) -> str:
    """Prepend parent/manufacturer when not already present at the start of child."""
    p = " ".join(parent.replace("_", " ").split()).strip()
    c = " ".join(child.replace("_", " ").split()).strip()
    if not p or c.lower().startswith(p.lower()):
        return c
    return f"{p} {c}"


def _write_manifest(data_dir: str, class_names: Sequence[str],
                    records: Sequence[Tuple[str, int, int]],
                    canonical_names: Optional[Sequence[str]] = None) -> None:
    """Write CUB-style manifest atomically (``images.txt`` written last as ready marker).

    ``records`` is a sequence of ``(rel_image_path, zero_indexed_label, is_train)``.
    """
    os.makedirs(data_dir, exist_ok=True)
    canon = class_names if canonical_names is None else canonical_names

    def write_atomic(fname: str, lines: Sequence[str]) -> None:
        dst = os.path.join(data_dir, fname)
        tmp = dst + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        os.replace(tmp, dst)

    write_atomic("classes.txt", [f"{i} {name}" for i, name in enumerate(class_names, 1)])
    write_atomic("classes_canonical.txt", [f"{i} {name}" for i, name in enumerate(canon, 1)])
    write_atomic("image_class_labels.txt", [f"{i} {y + 1}" for i, (_, y, _) in enumerate(records, 1)])
    write_atomic("train_test_split.txt", [f"{i} {tr}" for i, (_, _, tr) in enumerate(records, 1)])
    # Write images.txt last so an interrupted download is never mistaken for a ready dataset.
    write_atomic("images.txt", [f"{i} {rel}" for i, (rel, _, _) in enumerate(records, 1)])


def _extract_hf_class_names(schema, label_col: str, repo_id: Optional[str] = None) -> List[str]:
    """Read ClassLabel names from Parquet Arrow ``huggingface`` schema metadata (API fallback)."""
    meta = getattr(schema, "metadata", None) or {}
    raw = meta.get(b"huggingface")
    if raw is not None:
        info = json.loads(raw.decode("utf-8")).get("info", {})
        feat = info.get("features", {}).get(label_col, {})
        names = feat.get("names")
        if isinstance(names, list) and names:
            return [str(n) for n in names]
        if isinstance(names, dict) and names:
            return [str(names[str(i)]) for i in range(len(names))]

    if repo_id:
        with urllib.request.urlopen(f"https://huggingface.co/api/datasets/{repo_id}", timeout=30) as r:
            card = json.loads(r.read().decode("utf-8")).get("cardData", {}).get("dataset_info", {})
        for feat in card.get("features", []):
            if feat.get("name") == label_col:
                names = feat.get("dtype", {}).get("class_label", {}).get("names")
                if isinstance(names, list):
                    return [str(n) for n in names]
                if isinstance(names, dict):
                    return [str(names[str(i)]) for i in range(len(names))]
    raise RuntimeError(f"Could not extract class names for column {label_col!r}")


def _unpack_hf_parquet_dataset(
    data_dir: str,
    repo_id: str,
    shard_plan: Sequence[Tuple[str, str, int]],
    label_col: str,
    expected_classes: int,
    expected_train: int,
    expected_test: int,
    local_shard_dir: Optional[str] = None,
    parent_col: Optional[str] = None,
) -> None:
    """Download/read HuggingFace Parquet shards one by one, save raw images, write manifest."""
    import pyarrow.parquet as pq

    img_dir = os.path.join(data_dir, "images")
    shard_dir = os.path.join(data_dir, "_shards")
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(shard_dir, exist_ok=True)

    class_names: Optional[List[str]] = None
    parent_names: Optional[List[str]] = None
    parent_for_label = {}
    records: List[Tuple[str, int, int]] = []
    n_train = n_test = 0
    cols = ["image", label_col] + ([parent_col] if parent_col else [])

    try:
        for tag, rel_shard, is_train in shard_plan:
            if local_shard_dir is not None:
                shard_path = os.path.join(local_shard_dir, os.path.basename(rel_shard))
                cleanup_shard = False
            else:
                shard_path = os.path.join(shard_dir, os.path.basename(rel_shard))
                url = f"https://huggingface.co/datasets/{repo_id}/resolve/main/{rel_shard}"
                _download(url, shard_path)
                cleanup_shard = True

            table = pq.read_table(shard_path, columns=cols)
            if class_names is None:
                class_names = _extract_hf_class_names(table.schema, label_col, repo_id if not local_shard_dir else None)
            if parent_col and parent_names is None:
                parent_names = _extract_hf_class_names(table.schema, parent_col, repo_id if not local_shard_dir else None)

            img_col = table["image"].to_pylist()
            lbl_col = table[label_col].to_pylist()
            par_col = table[parent_col].to_pylist() if parent_col else [None] * len(lbl_col)
            for img_cell, lbl, par in zip(img_col, lbl_col, par_col):
                idx = len(records) + 1
                rel_name = f"{tag}_{idx:05d}.jpg"
                dst = os.path.join(img_dir, rel_name)
                raw_bytes = img_cell.get("bytes") if isinstance(img_cell, dict) else img_cell
                if raw_bytes is not None:
                    with open(dst, "wb") as f:
                        f.write(raw_bytes)
                elif isinstance(img_cell, dict) and img_cell.get("path"):
                    with Image.open(img_cell["path"]) as im:
                        im.convert("RGB").save(dst, format="JPEG", quality=95)
                else:
                    raise RuntimeError(f"Missing image bytes at row {idx} of {rel_shard}")

                y = int(lbl)
                if parent_names is not None and par is not None and y not in parent_for_label:
                    parent_for_label[y] = parent_names[int(par)]
                records.append((rel_name, y, int(is_train)))
                if is_train == 1:
                    n_train += 1
                else:
                    n_test += 1

            del table, img_col, lbl_col, par_col
            gc.collect()
            if cleanup_shard and os.path.isfile(shard_path):
                os.remove(shard_path)
    finally:
        shutil.rmtree(shard_dir, ignore_errors=True)

    if class_names is None or len(class_names) != expected_classes:
        raise ValueError(f"Expected {expected_classes} classes, got {0 if class_names is None else len(class_names)}")
    if n_train != expected_train or n_test != expected_test:
        raise ValueError(f"Expected {expected_train}/{expected_test} train/test images, got {n_train}/{n_test}")

    canonical_names = (
        [_compose_canonical_name(parent_for_label.get(i, ""), name) for i, name in enumerate(class_names)]
        if parent_col else list(class_names)
    )
    _write_manifest(data_dir, class_names, records, canonical_names=canonical_names)


# --------------------------------------------------------------------------- #
# Dataset ensure_* entry points
# --------------------------------------------------------------------------- #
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


def _ensure_aircraft_oxford_tarball(data_dir: str) -> None:
    """Fallback downloader using the official Oxford VGG tarball."""
    parent = os.path.dirname(os.path.abspath(data_dir))
    os.makedirs(parent, exist_ok=True)
    archive = os.path.join(parent, "fgvc-aircraft-2013b.tar.gz")
    if not os.path.isfile(archive):
        print(f"[data] Downloading FGVC-Aircraft (Oxford fallback) to {parent}")
        _download(AIRCRAFT_TAR_URL, archive)

    print(f"[data] Extracting {archive}")
    _safe_extract(archive, parent)
    os.remove(archive)

    raw_data = os.path.join(parent, "fgvc-aircraft-2013b", "data")
    with open(os.path.join(raw_data, "variants.txt"), "r", encoding="utf-8") as f:
        variants = [line.strip() for line in f if line.strip()]
    v2id = {v: i for i, v in enumerate(variants)}

    dst_images = os.path.join(data_dir, "images")
    os.makedirs(data_dir, exist_ok=True)
    if not os.path.isdir(dst_images):
        shutil.move(os.path.join(raw_data, "images"), dst_images)

    manuf_by_img = {}
    manuf_path = os.path.join(raw_data, "images_manufacturer_trainval.txt")
    if os.path.isfile(manuf_path):
        with open(manuf_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    img_id, mname = line.split(" ", 1)
                    manuf_by_img[img_id] = mname.strip()

    parent_for_label = {}
    records: List[Tuple[str, int, int]] = []
    for fname, is_train in (("images_variant_trainval.txt", 1), ("images_variant_test.txt", 0)):
        with open(os.path.join(raw_data, fname), "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                img_id, variant = line.split(" ", 1)
                y = v2id[variant.strip()]
                if img_id in manuf_by_img and y not in parent_for_label:
                    parent_for_label[y] = manuf_by_img[img_id]
                records.append((f"{img_id}.jpg", y, is_train))

    canonical_names = [_compose_canonical_name(parent_for_label.get(i, ""), v) for i, v in enumerate(variants)]
    shutil.rmtree(os.path.join(parent, "fgvc-aircraft-2013b"), ignore_errors=True)
    _write_manifest(data_dir, variants, records, canonical_names=canonical_names)


def ensure_aircraft(data_dir: str) -> None:
    """Prepare FGVC-Aircraft (100 variants, 6,667 trainval / 3,333 test) via HF CDN with Oxford fallback."""
    if (os.path.isfile(os.path.join(data_dir, "images.txt"))
            and os.path.isfile(os.path.join(data_dir, "classes_canonical.txt"))):
        print(f"[data] FGVC-Aircraft found at {data_dir}")
        return

    spec = DATASET_SPECS["aircraft"]
    try:
        print(f"[data] Downloading FGVC-Aircraft from HuggingFace CDN ({AIRCRAFT_HF_REPO}) to {data_dir}")
        _unpack_hf_parquet_dataset(
            data_dir=data_dir,
            repo_id=AIRCRAFT_HF_REPO,
            shard_plan=AIRCRAFT_HF_SHARDS,
            label_col="variant",
            expected_classes=int(spec["num_classes"]),
            expected_train=int(spec["num_train"]),
            expected_test=int(spec["num_test"]),
            parent_col="manufacturer",
        )
    except Exception as exc:
        print(f"[warn] HF FGVC-Aircraft download failed ({exc}); falling back to official Oxford tarball.")
        shutil.rmtree(data_dir, ignore_errors=True)
        _ensure_aircraft_oxford_tarball(data_dir)
    print(f"[data] FGVC-Aircraft ready at {data_dir}")


def ensure_stanford_cars(data_dir: str) -> None:
    """Prepare Stanford Cars (196 classes, 8,144 train / 8,041 test) via HuggingFace CDN."""
    if os.path.isfile(os.path.join(data_dir, "images.txt")):
        print(f"[data] Stanford Cars found at {data_dir}")
        return

    spec = DATASET_SPECS["cars"]
    print(f"[data] Downloading Stanford Cars from HuggingFace CDN ({CARS_HF_REPO}) to {data_dir}")
    _unpack_hf_parquet_dataset(
        data_dir=data_dir,
        repo_id=CARS_HF_REPO,
        shard_plan=CARS_HF_SHARDS,
        label_col="label",
        expected_classes=int(spec["num_classes"]),
        expected_train=int(spec["num_train"]),
        expected_test=int(spec["num_test"]),
    )
    print(f"[data] Stanford Cars ready at {data_dir}")


def ensure_dataset(cfg) -> None:
    """Download/unpack the dataset named by ``cfg.dataset`` if not already present."""
    if cfg.dataset == "cub200":
        ensure_cub200(cfg.data_dir)
    elif cfg.dataset == "aircraft":
        ensure_aircraft(cfg.data_dir)
    elif cfg.dataset == "cars":
        ensure_stanford_cars(cfg.data_dir)
    else:
        raise ValueError(f"Unsupported dataset: {cfg.dataset!r}")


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


def load_class_names(data_dir: str, dataset: str = "cub200",
                     expected_classes: Optional[int] = None,
                     canonical: bool = True) -> List[str]:
    """Load ordered lowercase class names (uses full canonical parent+subtype names when enabled)."""
    canon_path = os.path.join(data_dir, "classes_canonical.txt")
    src_path = canon_path if (canonical and os.path.isfile(canon_path)) else os.path.join(data_dir, "classes.txt")
    pairs = sorted(_read_pairs(src_path), key=lambda p: p[0])
    names = []
    for _, raw in pairs:
        if dataset == "cub200" and "." in raw and raw.split(".", 1)[0].isdigit():
            name = raw.split(".", 1)[1]
        else:
            name = raw
        names.append(" ".join(name.replace("_", " ").lower().split()))
    want = _expected_counts(dataset)[2] if expected_classes is None else expected_classes
    if len(names) != want:
        raise ValueError(f"Expected {want} classes for {dataset}, found {len(names)}")
    return names


def load_cub_class_names(data_dir: str) -> List[str]:
    """``"001.Black_footed_Albatross"`` -> ``"black footed albatross"`` (ordered by class id)."""
    return load_class_names(data_dir, dataset="cub200", expected_classes=CUB_NUM_CLASSES)


# --------------------------------------------------------------------------- #
# Transforms / Dataset
# --------------------------------------------------------------------------- #
def build_transforms(image_size: int = 384, train: bool = True, model_id: str = "") -> transforms.Compose:
    mean, std = (CLIP_MEAN, CLIP_STD) if is_clip_backbone(model_id) else (SIGLIP_MEAN, SIGLIP_STD)
    if train:
        return transforms.Compose([
            transforms.RandomResizedCrop(image_size, scale=(0.6, 1.0)),
            transforms.RandomHorizontalFlip(0.5),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])


def _official_split(data_dir: str, dataset: str = "cub200",
                    expected_train: Optional[int] = None,
                    expected_test: Optional[int] = None,
                    expected_classes: Optional[int] = None) -> Tuple[List[Tuple[int, str, int]], List[Tuple[int, str, int]]]:
    """Return official (train, test) lists of ``(image_id, path, label)``; labels 0..C-1."""
    def_tr, def_te, def_cls = _expected_counts(dataset)
    want_tr = def_tr if expected_train is None else expected_train
    want_te = def_te if expected_test is None else expected_test
    want_cls = def_cls if expected_classes is None else expected_classes

    images = dict(_read_pairs(os.path.join(data_dir, "images.txt")))
    labels = {i: int(v) - 1 for i, v in _read_pairs(os.path.join(data_dir, "image_class_labels.txt"))}
    is_train = {i: int(v) for i, v in _read_pairs(os.path.join(data_dir, "train_test_split.txt"))}

    train, test = [], []
    for i in sorted(images):
        item = (i, os.path.join(data_dir, "images", images[i]), labels[i])
        (train if is_train[i] == 1 else test).append(item)

    if len(train) != want_tr or len(test) != want_te:
        raise ValueError(f"Expected {want_tr}/{want_te} train/test images for {dataset}, "
                         f"found {len(train)}/{len(test)}")
    if not all(0 <= y < want_cls for _, _, y in train + test):
        raise ValueError(f"Labels outside 0..{want_cls - 1} found for {dataset}")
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


class FineGrainedDataset(Dataset):
    """Unified dataset for CUB-200-2011, FGVC-Aircraft, and Stanford Cars with held-out val split.

    ``split``:
      * ``"train"`` - official train/trainval images minus the validation images
      * ``"val"``   - ``val_fraction`` of each class's official train images (fixed ``split_seed``)
      * ``"test"``  - official test images (never used for training or model selection)
    """

    def __init__(self, data_dir: str, split: str = "train", transform: Optional[transforms.Compose] = None,
                 val_fraction: float = 0.1, split_seed: int = 0, dataset: str = "cub200",
                 expected_train: Optional[int] = None, expected_test: Optional[int] = None,
                 expected_classes: Optional[int] = None, crop_bottom_px: Optional[int] = None):
        if split not in ("train", "val", "test"):
            raise ValueError(f"split must be 'train', 'val' or 'test', got {split!r}")
        self.data_dir = data_dir
        self.split = split
        self.dataset = dataset
        self.transform = transform
        self.crop_bottom_px = (
            int(DATASET_SPECS[dataset]["crop_bottom_px"]) if crop_bottom_px is None else int(crop_bottom_px)
        )

        train, test = _official_split(
            data_dir, dataset=dataset, expected_train=expected_train,
            expected_test=expected_test, expected_classes=expected_classes,
        )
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
        if self.crop_bottom_px > 0 and img.height > 2 * self.crop_bottom_px:
            img = img.crop((0, 0, img.width, img.height - self.crop_bottom_px))
        if self.transform is not None:
            img = self.transform(img)
        return img, label


# Backward-compatible alias.
CUB200Dataset = FineGrainedDataset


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
    model_id = getattr(cfg, "model_id", "")
    ds = FineGrainedDataset(
        cfg.data_dir, split=split,
        transform=build_transforms(cfg.image_size, train=is_train, model_id=model_id),
        val_fraction=cfg.val_fraction, split_seed=cfg.split_seed, dataset=cfg.dataset,
    )
    return DataLoader(
        ds, batch_size=cfg.batch_size, shuffle=is_train, num_workers=cfg.num_workers, pin_memory=True,
        worker_init_fn=_seed_worker, generator=generator if is_train else None,
    )


def check_no_leakage(cfg) -> Tuple[int, int, int]:
    """Assert train / val / test are pairwise disjoint and match official dataset counts."""
    want_tr, want_te, _ = _expected_counts(cfg.dataset)
    ids = {
        s: set(FineGrainedDataset(
            cfg.data_dir, split=s, val_fraction=cfg.val_fraction,
            split_seed=cfg.split_seed, dataset=cfg.dataset,
        ).image_ids)
        for s in ("train", "val", "test")
    }
    assert not ids["train"] & ids["val"], "train/val overlap"
    assert not ids["train"] & ids["test"], "train/test overlap"
    assert not ids["val"] & ids["test"], "val/test overlap"
    assert len(ids["train"]) + len(ids["val"]) == want_tr, "train + val != official train"
    assert len(ids["test"]) == want_te, "test != official test"
    return len(ids["train"]), len(ids["val"]), len(ids["test"])
