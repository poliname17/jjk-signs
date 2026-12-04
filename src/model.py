"""MLP-классификатор: обучение и использование в демо."""
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from features import add_flag, hands_to_features

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "classifier.pt"
EPOCHS = 40


class MLP(nn.Module):
    def __init__(self, in_dim, n_classes, hidden=128, p=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(p),
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(p),
            nn.Linear(hidden, n_classes),
        )

    def forward(self, x):
        return self.net(x)


def train_model(X_tr, y_tr, n_classes, seed):
    """Обучает MLP; возвращает модель и статистики стандартизации (считаются по train)."""
    torch.manual_seed(seed)
    mean = X_tr.mean(axis=0).astype(np.float32)
    std = (X_tr.std(axis=0) + 1e-6).astype(np.float32)
    X = torch.from_numpy((X_tr - mean) / std).float()
    y = torch.from_numpy(y_tr).long()

    model = MLP(X.shape[1], n_classes)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    loader = DataLoader(TensorDataset(X, y), batch_size=128, shuffle=True)

    for _ in range(EPOCHS):
        model.train()
        for xb, yb in loader:
            opt.zero_grad()
            loss_fn(model(xb), yb).backward()
            opt.step()
    model.eval()
    return model, mean, std


def fit_predict(X_tr, y_tr, X_te, n_classes, seed):
    model, mean, std = train_model(X_tr, y_tr, n_classes, seed)
    x = torch.from_numpy((X_te - mean) / std).float()
    with torch.no_grad():
        return model(x).argmax(dim=1).numpy()


class Classifier:
    """Загружает сохранённую модель; по рукам с камеры выдаёт вероятности классов."""

    def __init__(self, path=MODEL_PATH):
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        self.classes = list(ckpt["classes"])
        self.mean = ckpt["mean"].numpy()
        self.std = ckpt["std"].numpy()
        self.model = MLP(ckpt["in_dim"], len(self.classes))
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()

    def predict_proba(self, hands):
        x = add_flag(hands_to_features(hands)[None])        # те же признаки, что при обучении
        x = torch.from_numpy((x - self.mean) / self.std).float()
        with torch.no_grad():
            return torch.softmax(self.model(x), dim=1)[0].numpy()
