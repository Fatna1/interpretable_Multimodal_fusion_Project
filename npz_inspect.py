#this file is to inspect the npz cohort that we got after we splitted the data using 5 folds-splitting

import numpy as np

data = np.load("./outputs/aligned_cohort.npz")
#participant_fold_ds = np.load("./outputs/participant_folds.npz")

for key in data.files:
    array = data[key]
    print(key)
    print("Data type: ", array.dtype)
    print("Data shape", array.shape)
    print(array)

# for key in data.files:
#     array = data[key]
#     print(key)
#     min = np.min(array)
#     print(f"the minimum value among {key} is: {min}")
#     max = np.max(array)
#     print(f"The maximum value among {key} is: {max}")
#     percentile = np.percentile(array, [25, 50, 75])
#     print(f"The quartiles of {key} are {percentile}")
#     std = np.std(array, axis = 0)
#     print(f"The standard deviation across columns: {std}")


