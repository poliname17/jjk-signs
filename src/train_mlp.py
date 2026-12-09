"""MLP-эксперименты (ablation): python src/train_mlp.py  ->  reports/results_mlp.csv

Оценка leave-one-person-out: тест = человек, которого модель не видела.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import LeaveOneGroupOut

from features import add_flag, mirror
from model import fit_predict
from train_baseline import MODELS, REPORTS, evaluate_lopo, load_data, save_confusion

SEEDS = [0, 1, 2]                      # у нейросети результат зависит от seed -> усредняем
VARIANTS = {
    "mlp": dict(flag=False, mirror=False),
    "mlp+flag": dict(flag=True, mirror=False),
    "mlp+flag+mirror": dict(flag=True, mirror=True),
}


def run_variant(cfg, X, y_idx, groups, n_classes):
    per_person, y_true_all, y_pred_all = {}, [], []
    for train_idx, test_idx in LeaveOneGroupOut().split(X, y_idx, groups):
        X_tr, y_tr = X[train_idx], y_idx[train_idx]
        X_te, y_te = X[test_idx], y_idx[test_idx]

        if cfg["mirror"]:                              # аугментация только для train
            X_tr = np.vstack([X_tr, mirror(X_tr)])
            y_tr = np.concatenate([y_tr, y_tr])
        if cfg["flag"]:
            X_tr, X_te = add_flag(X_tr), add_flag(X_te)

        scores = []
        for seed in SEEDS:
            pred = fit_predict(X_tr, y_tr, X_te, n_classes, seed)
            scores.append(f1_score(y_te, pred, average="macro", zero_division=0))
            if seed == SEEDS[0]:
                y_true_all.append(y_te)
                y_pred_all.append(pred)
        per_person[groups[test_idx][0]] = float(np.mean(scores))
    return per_person, np.concatenate(y_true_all), np.concatenate(y_pred_all)


def main():
    X, y, groups = load_data()
    classes = sorted(set(y))
    y_idx = np.array([classes.index(c) for c in y])

    rows = []
    for name in ("majority", "logreg"):                # baseline-строки для сравнения
        per_person, _, _ = evaluate_lopo(MODELS[name], X, y, groups)
        rows.append({"model": name, **per_person, "mean": np.mean(list(per_person.values()))})

    predictions = {}
    for name, cfg in VARIANTS.items():
        print(f"обучаю {name} ...")
        per_person, y_true, y_pred = run_variant(cfg, X, y_idx, groups, len(classes))
        rows.append({"model": name, **per_person, "mean": np.mean(list(per_person.values()))})
        predictions[name] = (y_true, y_pred)

    table = pd.DataFrame(rows).round(3)
    print("\n" + table.to_string(index=False))
    REPORTS.mkdir(exist_ok=True)
    table.to_csv(REPORTS / "results_mlp.csv", index=False)

    best = max((r for r in rows if r["model"] in predictions), key=lambda r: r["mean"])["model"]
    y_true, y_pred = predictions[best]
    save_confusion(best.replace("+", "_"), np.array(classes)[y_true], np.array(classes)[y_pred])
    print(f"\nЛучший MLP-вариант: {best} (матрица ошибок сохранена в reports/)")
    print(classification_report(y_true, y_pred, target_names=classes, digits=3, zero_division=0))


if __name__ == "__main__":
    main()