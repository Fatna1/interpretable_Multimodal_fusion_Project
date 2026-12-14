#this file is to inspect the npz cohort that we got after we splitted the data using 5 folds-splitting

import numpy as np

data = np.load("./outputs/aligned_cohort.npz")


for key in data.files:
    array = data[key]
    print(key)
    print("Data type: ", array.dtype)
    print("Data shape", array.shape)
    print(array)
