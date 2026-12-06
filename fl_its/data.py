"""Dataset loading (GTSRB) and partitioning across vehicles (FL clients).

GTSRB = German Traffic Sign Recognition Benchmark: 43 classes, ~39k train / 12.6k test images.
Images are resized once to 32x32 and cached as uint8 tensors so later runs are fast.
"""
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import TensorDataset

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
NUM_CLASSES = 43
MEAN = torch.tensor([0.34, 0.31, 0.32]).view(1, 3, 1, 1)
STD = torch.tensor([0.27, 0.26, 0.27]).view(1, 3, 1, 1)


def _build_cache(split: str, path: Path):
    from torchvision import transforms
    from torchvision.datasets import GTSRB

    ds = GTSRB(str(DATA_DIR), split=split, download=True,
               transform=transforms.Compose([transforms.Resize((32, 32)), transforms.PILToTensor()]))
    xs, ys = [], []
    for i in range(len(ds)):
        x, y = ds[i]
        xs.append(x)
        ys.append(y)
        if i % 5000 == 0:
            print(f"  caching {split}: {i}/{len(ds)}")
    x = torch.stack(xs)  # uint8 N x 3 x 32 x 32
    y = torch.tensor(ys, dtype=torch.long)
    torch.save((x, y), path)
    return x, y


def load_split(split: str):
    """Return (X float normalized, y) for 'train' or 'test'."""
    path = DATA_DIR / f"gtsrb_{split}_32.pt"
    if path.exists():
        x, y = torch.load(path)
    else:
        print(f"Building cache for GTSRB {split} (one time only)...")
        x, y = _build_cache(split, path)
    x = (x.float() / 255.0 - MEAN) / STD
    return x, y


def load_gtsrb(max_train: int | None = None, seed: int = 0):
    x_tr, y_tr = load_split("train")
    x_te, y_te = load_split("test")
    if max_train and max_train < len(y_tr):
        idx = torch.randperm(len(y_tr), generator=torch.Generator().manual_seed(seed))[:max_train]
        x_tr, y_tr = x_tr[idx], y_tr[idx]
    return TensorDataset(x_tr, y_tr), TensorDataset(x_te, y_te)


def partition_iid(labels: np.ndarray, n_clients: int, seed: int = 0):
    """Each vehicle gets a random, uniform share of the data."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(labels))
    return [part.tolist() for part in np.array_split(idx, n_clients)]


def partition_dirichlet(labels: np.ndarray, n_clients: int, alpha: float = 0.5, seed: int = 0):
    """Non-IID split: per class, proportions drawn from Dirichlet(alpha).

    Small alpha (e.g. 0.1) = very skewed (each vehicle sees only a few sign types,
    like a car that only drives in the city vs. one that only drives on highways).
    """
    rng = np.random.default_rng(seed)
    parts = [[] for _ in range(n_clients)]
    for c in np.unique(labels):
        idx_c = rng.permutation(np.where(labels == c)[0])
        props = rng.dirichlet(alpha * np.ones(n_clients))
        cuts = (np.cumsum(props) * len(idx_c)).astype(int)[:-1]
        for k, chunk in enumerate(np.split(idx_c, cuts)):
            parts[k].extend(chunk.tolist())
    # guarantee every client has at least a few samples
    for k in range(n_clients):
        if len(parts[k]) < 10:
            donor = int(np.argmax([len(p) for p in parts]))
            parts[k].extend(parts[donor][:20])
            parts[donor] = parts[donor][20:]
    return parts
