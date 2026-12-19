import pandas as pd

df = pd.read_csv("data/ds4_train.csv")

total = len(df)
n_unlabeled = (df["z"] == -1).sum()
n_labeled = (df["z"] != -1).sum()

print(f"Total:     {total}")
print(f"Labeled:   {n_labeled}")
print(f"Unlabeled: {n_unlabeled}")
