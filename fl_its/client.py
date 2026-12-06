"""A vehicle (FL client): trains the global model on its own local images.

Raw images never leave the vehicle - only the model update (weights delta) is sent.
Optional behaviours from the survey:
  * differential privacy (Sec. V-D-2): clip the update + add Gaussian noise
  * malicious vehicle (Sec. V-D-1): label flipping / model poisoning

Attacks ("malicious" argument):
  label_flip : every label y -> 42 - y (untargeted)
  targeted   : "Speed limit 30" (class 1) relabelled "Speed limit 80" (class 5); other classes untouched
  sleeper    : honest until SLEEPER_START, then label_flip (tries to build a reputation first)
  noise      : sends a random update 5x larger than its real one
"""
import hashlib

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from .data import NUM_CLASSES
from .model import TrafficSignCNN, flatten, get_weights, set_weights, unflatten

TARGET_SRC, TARGET_DST = 1, 5      # Speed limit 30 -> Speed limit 80
SLEEPER_START = 8


class Vehicle:
    def __init__(self, cid: int, dataset, indices, batch_size=32, lr=0.01,
                 malicious: str | None = None, dp_clip: float | None = None, dp_sigma: float = 0.0):
        self.cid = cid
        self.n_samples = len(indices)
        self.loader = DataLoader(Subset(dataset, indices), batch_size=batch_size, shuffle=True)
        self.lr = lr
        self.malicious = malicious      # None | "label_flip" | "noise"
        self.dp_clip = dp_clip          # L2 clipping norm for the update (None = no DP)
        self.dp_sigma = dp_sigma        # noise multiplier (std = sigma * clip)
        self.model = TrafficSignCNN()

    def fit(self, global_weights, local_epochs=1, rnd=1):
        """Local training. Returns the weights delta (local - global), flattened."""
        flip = self.malicious == "label_flip" or (self.malicious == "sleeper" and rnd >= SLEEPER_START)
        set_weights(self.model, global_weights)
        self.model.train()
        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr)  # fresh optimizer state each round
        loss_fn = nn.CrossEntropyLoss()
        for _ in range(local_epochs):
            for x, y in self.loader:
                if flip:
                    y = (NUM_CLASSES - 1) - y          # poison the labels
                elif self.malicious == "targeted":
                    y = torch.where(y == TARGET_SRC, torch.full_like(y, TARGET_DST), y)
                opt.zero_grad()
                loss_fn(self.model(x), y).backward()
                opt.step()

        g = flatten(global_weights)
        delta = flatten(get_weights(self.model)) - g

        if self.malicious == "noise":                  # send a random, huge update
            delta = torch.randn_like(delta) * delta.norm() * 5

        if self.dp_clip is not None:                   # client-side DP
            norm = delta.norm().item()
            delta = delta * min(1.0, self.dp_clip / (norm + 1e-12))
            delta = delta + torch.randn_like(delta) * self.dp_sigma * self.dp_clip
        return delta


def hash_update(delta: torch.Tensor) -> str:
    """SHA-256 fingerprint of an update, recorded on the blockchain."""
    return hashlib.sha256(delta.numpy().tobytes()).hexdigest()


__all__ = ["Vehicle", "hash_update", "unflatten"]

