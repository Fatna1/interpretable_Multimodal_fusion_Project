import pandas as pd
import os


decision_df = pd.DataFrame(columns = ['decision', 'Reason', 'Impact', 'Evidence', 'Status'])

rows = {}
for col in decision_df.columns:
    rows[col] = input(f"what is your {col}: ")

decision_df =  pd.concat([decision_df, pd.DataFrame([rows])], ignore_index=True)

print(decision_df.head())
decision_df.to_csv("./audit/analysis_decisions.csv", index = False)
os.mkdir("./audit", exist_ok = True)

