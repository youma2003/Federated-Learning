"""Small CNN for 32x32 traffic sign images (fast enough to train on a laptop CPU)."""
import torch
import torch.nn as nn

from .data import NUM_CLASSES


class TrafficSignCNN(nn.Module):
    def __init__(self, num_classes: int = NUM_CLASSES):
        super().__init__()
        # GroupNorm instead of BatchNorm: BatchNorm's running statistics break under FL
        # with non-IID clients (Hsieh et al. 2020), GroupNorm has no running state.
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.GroupNorm(8, 32), nn.ReLU(), nn.MaxPool2d(2),   # 16x16
            nn.Conv2d(32, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.ReLU(), nn.MaxPool2d(2),  # 8x8
            nn.Conv2d(64, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.ReLU(), nn.MaxPool2d(2),  # 4x4
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(64 * 4 * 4, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def get_weights(model: nn.Module) -> list[torch.Tensor]:
    return [p.detach().clone() for p in model.state_dict().values()]


def set_weights(model: nn.Module, weights: list[torch.Tensor]):
    keys = list(model.state_dict().keys())
    model.load_state_dict({k: w.clone() for k, w in zip(keys, weights)})


def flatten(weights: list[torch.Tensor]) -> torch.Tensor:
    return torch.cat([w.float().flatten() for w in weights])


def unflatten(vec: torch.Tensor, like: list[torch.Tensor]) -> list[torch.Tensor]:
    out, i = [], 0
    for w in like:
        n = w.numel()
        out.append(vec[i:i + n].view_as(w).to(w.dtype))
        i += n
    return out


def model_size_bytes(model: nn.Module) -> int:
    return sum(p.numel() * p.element_size() for p in model.state_dict().values())


@torch.no_grad()
def evaluate(model: nn.Module, loader) -> tuple[float, float]:
    model.eval()
    loss_fn = nn.CrossEntropyLoss(reduction="sum")
    correct, total, loss = 0, 0, 0.0
    for x, y in loader:
        out = model(x)
        loss += loss_fn(out, y).item()
        correct += (out.argmax(1) == y).sum().item()
        total += len(y)
    return correct / total, loss / total
