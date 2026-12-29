"""Print the structure and coverage of the raw US dataset."""
from pathlib import Path

import pandas as pd

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"

pd.set_option("display.width", 220, "display.max_columns", 80, "display.max_rows", 200, "display.max_colwidth", 90)

US = RAW / "kaggle_us"
dictionary = pd.read_csv(US / "data_dictionary.csv")
print(dictionary.to_string())
for name in ("games", "closing_odds"):
    df = pd.read_parquet(US / f"{name}.parquet")
    print(f"\n=== {name} {df.shape}")
    print(pd.DataFrame({"dtype": df.dtypes, "non_null": df.notna().sum(), "nunique": df.nunique()}).to_string())
    print(df.sample(4, random_state=1).T.to_string())
    for col in df.columns:
        if df[col].nunique() <= 40:
            print(f"-- {col}: {df[col].value_counts(dropna=False).head(40).to_dict()}")
