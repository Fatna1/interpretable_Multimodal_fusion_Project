import pandas as pd
import scipy.io

# for f in ["data/merge1.csv", "data/merge2.csv", "data/labels.csv"]:
#     df = pd.read_csv(f, header=None, dtype=str)
#     print(f, df.columns)


#inspect the ADNIFullDataset
mat_data = scipy.io.loadmat("./data/ADNIFullDataset.mat")

# columns =[key for key in mat_data.keys() if not key.startswith("__")]
# print("Variables:", columns)

# variable = mat_data["ADNIFullData"]
# print("shape:", variable.shape)
# print(variable[:1])
