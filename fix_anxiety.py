import pandas as pd

df = pd.read_csv("data/anxiety.csv", encoding='latin-1')
print(f"Rows: {len(df)}")
print(f"Columns: {list(df.columns)}")
print(df.head(2))
df.to_csv("data/anxiety_fixed.csv", index=False, encoding='utf-8')
print("Fixed and saved!")
