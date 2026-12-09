import glob
import pandas as pd

df = pd.concat(pd.read_csv(p) for p in glob.glob("data/raw/*.csv"))
print(df.groupby(["person", "label"]).size())

two_hands = df[[f"f{i}" for i in range(63, 126)]].abs().sum(axis=1) > 0
print("\nдоля кадров с двумя руками:")
print(two_hands.groupby(df["label"]).mean().round(2))