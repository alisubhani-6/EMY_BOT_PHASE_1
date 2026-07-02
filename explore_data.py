import pandas as pd
import os

data_folder = "data"

files = [f for f in os.listdir(data_folder) 
         if f.endswith('.csv') or f.endswith('.xlsx')]

for file in files:
    print("\n" + "="*60)
    print(f"FILE: {file}")
    print("="*60)
    
    try:
        filepath = os.path.join(data_folder, file)
        
        if file.endswith('.xlsx'):
            df = pd.read_excel(filepath)
        else:
            df = pd.read_csv(filepath, low_memory=False)
        
        print(f"Rows:    {len(df)}")
        print(f"Columns: {list(df.columns)}")
        print(f"\nFirst 2 rows:")
        print(df.head(2))
        
    except Exception as e:
        print(f"Could not read {file}: {e}")

print("\n" + "="*60)
print("EXPLORATION COMPLETE")
print("="*60)
