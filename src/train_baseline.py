from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, f1_score
from sklearn.model_selection import LeaveOneGroupOut, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"


def load_data():
    paths = sorted((ROOT / "data" / "raw").glob("*.csv"))
    df = pd.concat((pd.read_csv(p) for p in paths), ignore_index=True)
    feat_cols = [c for c in df.columns if c.startswith("f")]
    return df[feat_cols].to_numpy(np.float32), df["label"].to_numpy(), df["person"].to_numpy()


MODELS = {
    "majority": DummyClassifier(strategy="most_frequent"),
    "logreg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
    "random_forest": RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=42),
}


def evaluate_lopo(model, X, y, groups):
    y_true, y_pred, per_person = [], [], {}
    for train_idx, test_idx in LeaveOneGroupOut().split(X, y, groups):
        model.fit(X[train_idx], y[train_idx])
        pred = model.predict(X[test_idx])
        person = groups[test_idx][0]
        per_person[person] = f1_score(y[test_idx], pred, average="macro", zero_division=0)
        y_true.append(y[test_idx])
        y_pred.append(pred)
    return per_person, np.concatenate(y_true), np.concatenate(y_pred)


def evaluate_random_split(model, X, y):
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    model.fit(X_tr, y_tr)
    return f1_score(y_te, model.predict(X_te), average="macro", zero_division=0)


def save_confusion(name, y_true, y_pred):
    REPORTS.mkdir(exist_ok=True)
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, normalize="true", xticks_rotation=30, values_format=".2f"
    )
    plt.title(f"{name}: leave-one-person-out")
    plt.tight_layout()
    plt.savefig(REPORTS / f"confusion_{name}.png", dpi=150)
    plt.close()


def main():
    X, y, groups = load_data()
    print(f"samples: {len(X)}, features: {X.shape[1]}, people: {sorted(set(groups))}\n")

    for name, model in MODELS.items():
        per_person, y_true, y_pred = evaluate_lopo(model, X, y, groups)
        print(f"=== {name} ===")
        print("macro-F1, тест = человек, которого модель не видела:")
        for person, score in per_person.items():
            print(f"  {person}: {score:.3f}")
        print(f"  среднее: {np.mean(list(per_person.values())):.3f}")
        print(f"macro-F1 при случайном split по кадрам: "
              f"{evaluate_random_split(model, X, y):.3f}  (завышенная оценка)")
        print(classification_report(y_true, y_pred, digits=3, zero_division=0))
        save_confusion(name, y_true, y_pred)


if __name__ == "__main__":
    main()