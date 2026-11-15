import pandas as pd
for f in ["data/merge1.csv", "data/merge2.csv"]:
    df = pd.read_csv(f, header=None, dtype=str)
    print(f, df.shape)
