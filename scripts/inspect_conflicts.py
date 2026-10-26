"""Inspect conflicting pairs and label texts."""

import pandas as pd
import tdc.utils
from tdc.multi_pred import DDI

conflicts = pd.read_csv("data/processed/conflicts.csv")
lmap = tdc.utils.get_label_map(name="DrugBank", path="data/raw", task="DDI")
ddi = DDI(name="DrugBank", path="data/raw")
df_raw = ddi.get_data()

print(f"Total conflicting pairs: {len(conflicts)}")
print("=" * 80)

examples = conflicts.head(10)
for i, r in examples.iterrows():
    d1 = r["drug1_id"]
    d2 = r["drug2_id"]
    rows = df_raw[
        ((df_raw["Drug1_ID"] == d1) & (df_raw["Drug2_ID"] == d2))
        | ((df_raw["Drug1_ID"] == d2) & (df_raw["Drug2_ID"] == d1))
    ]
    print(f"Example {i+1}: Pair ({d1}, {d2})")
    for _, raw_row in rows.iterrows():
        y = raw_row["Y"]
        print(f"   Order: ({raw_row['Drug1_ID']}, {raw_row['Drug2_ID']}) -> Y={y}: \"{lmap[y]}\"")
    print("-" * 80)
