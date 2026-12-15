"""Models compared in the experiments. All take (B, T=30, D) and return class logits."""
import torch
import torch.nn as nn


class ActionMLP(nn.Module):
    """Course baseline: flatten the whole window and use fully connected layers (no notion of time order)."""
    def __init__(self, input_dim, num_classes, seq_len=30, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(), nn.Linear(seq_len * input_dim, 128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(dropout), nn.Linear(64, num_classes))

    def forward(self, x):
        return self.net(x)


class ActionCNN(nn.Module):
    """1D temporal convolution: looks at short motion patterns (e.g. a hand stopping, a turn) anywhere in time."""
    def __init__(self, input_dim, num_classes, hidden=64, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(input_dim, hidden, 5, padding=2), nn.BatchNorm1d(hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Conv1d(hidden, hidden, 5, padding=2), nn.BatchNorm1d(hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Conv1d(hidden, hidden, 3, padding=1), nn.BatchNorm1d(hidden), nn.ReLU())
        self.head = nn.Linear(hidden * 2, num_classes)

    def forward(self, x):
        h = self.net(x.transpose(1, 2))              # (B, H, T)
        h = torch.cat([h.mean(-1), h.amax(-1)], 1)   # average + max over time
        return self.head(h)


class ActionGRU(nn.Module):
    """Bidirectional GRU: reads the window frame by frame and keeps a memory of what happened."""
    def __init__(self, input_dim, num_classes, hidden=64, dropout=0.3):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(input_dim, hidden), nn.ReLU())
        self.gru = nn.GRU(hidden, hidden, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden * 2, num_classes)

    def forward(self, x):
        h, _ = self.gru(self.proj(x))
        return self.head(self.drop(h.mean(1)))


def build_model(name, input_dim, num_classes):
    if name == "mlp":
        return ActionMLP(input_dim, num_classes)
    if name == "mlp_drop":
        return ActionMLP(input_dim, num_classes, dropout=0.3)
    if name == "cnn":
        return ActionCNN(input_dim, num_classes)
    if name == "gru":
        return ActionGRU(input_dim, num_classes)
    raise ValueError(name)
