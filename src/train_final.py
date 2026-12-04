"""Обучает финальную модель (MLP + flag + mirror) на ВСЕХ данных: python src/train_final.py"""
import numpy as np
import torch

from features import add_flag, mirror
from model import MODEL_PATH, train_model
from train_baseline import load_data

SEED = 0


def main():
    X, y, groups = load_data()
    classes = sorted(set(y))
    y_idx = np.array([classes.index(c) for c in y])

    X = np.vstack([X, mirror(X)])                 # аугментация: зеркальные копии
    y_idx = np.concatenate([y_idx, y_idx])
    X = add_flag(X)

    model, mean, std = train_model(X, y_idx, len(classes), SEED)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": model.state_dict(),
        "mean": torch.from_numpy(mean),
        "std": torch.from_numpy(std),
        "classes": classes,
        "in_dim": int(X.shape[1]),
    }, MODEL_PATH)
    print(f"Сохранено: {MODEL_PATH}")
    print(f"людей: {len(set(groups))}, примеров (с аугментацией): {len(X)}, классы: {classes}")


if __name__ == "__main__":
    main()
