#create a stratified participant level 5 fold splits
import os
import numpy as np
from sklearn.model_selection import StratifiedKFold



data = np.load("./outputs/aligned_cohort.npz")
rid = data["rid"]
label = data["y"]

assert len(label) == len(rid), "y and RID lengths do not match"
assert len(np.unique(rid)) == len(rid)

cv = StratifiedKFold(n_splits = 5, shuffle=True, random_state =  42)

fold_id = np.full(len(label), -1, dtype = int)

for fold, (train_idx, test_idx) in enumerate(
    cv.split(np.zeros(len(label)), label, groups = rid)
):
    train_rids = set(rid[train_idx])
    test_rids = set(rid[test_idx])
    assert train_rids.isdisjoint(test_rids)

    fold_id[test_idx] = fold

    print(f"\nFold {fold + 1}")
    print("Train class counts:", dict(zip(*np.unique(label[train_idx], return_counts=True))))
    print("Test class counts: ", dict(zip(*np.unique(label[test_idx], return_counts=True))))
    print("Train participants:", len(train_idx))
    print("Test participants: ", len(test_idx))

assert np.all(fold_id >= 0), "Some participants were not assigned a fold"

OUT_DIR = os.environ.get("OUTPUT_DIR", "outputs")
os.makedirs(OUT_DIR, exist_ok=True)
np.savez(
    os.path.join(OUT_DIR, "participant_folds.npz"),
    rid=rid,
    y=label,
    fold_id=fold_id
)

print("\nSaved fold assignments to outputs/participant_folds.npz")
