"""Create the de-identified analysis file (data/NAFLD_cohort_data.csv) for journal data access.
Usage: python scripts/00_prepare_data.py path/to/original.xlsx
Keeps only: a random study ID, the three outcome labels and the 47 candidate predictors used by the pipeline.
Drops every other sheet, column, note, date or free-text field, and replaces Patient_ID by a study ID."""
import sys, os, numpy as np, pandas as pd
sys.path.insert(0, os.getcwd())
from src import config as C, data as D
src = sys.argv[1]
df = D.load(src)
keep = [C.ID_COL] + C.LABELS + [c for c in df.columns if c not in [C.ID_COL] + C.LABELS]
unused = [c for c in df.columns if c not in keep]
rng = np.random.default_rng(C.SEED)
df = df[keep].copy()
df[C.ID_COL] = [f"S{ i+1:04d}" for i in rng.permutation(len(df))]
assert df.shape == (1500, 51), df.shape
os.makedirs("data", exist_ok=True)
df.to_csv(C.DATA_PATH, index=False)
pd.DataFrame({"variable": df.columns, "type": ["categorical" if not pd.api.types.is_numeric_dtype(df[c]) else "numeric" for c in df.columns]}).to_csv("data/data_dictionary.csv", index=False)
print("wrote", C.DATA_PATH, df.shape, "dropped:", unused)
