import numpy as np
import os
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    f1_score,
    balanced_accuracy_score,
    roc_auc_score
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def load_data_splits(
        cohort_path: str = "./outputs/aligned_cohort.npz",
        folds_path: str = "./outputs/participant_folds.npz",
):
    cohort = np.load(cohort_path, allow_pickle = True)
    folds_data = np.load(folds_path, allow_pickle = True)

    rid = cohort["rid"]
    fold_rid = folds_data["rid"]
    if not np.array_equal(rid, fold_rid):
        print("RID order does not match between cohort and folds")

    y = cohort["y"]
    y_fold = folds_data["y"]
    if not np.array_equal(y, y_fold):
        print("labels do not match between cohort and fold")

    X_mri = cohort["X_mri"]
    X_snp = cohort["X_snp"] if "X_snp" in cohort else None
    snp_names = (
         list(cohort["snp_names"])
         if "snp_names" in cohort
         else ([f"SNP_{i}" for i in range(X_snp.shape[1])] if X_snp is not None else None)
     )
    mri_names = [f"MRI_feat_{i:02d}" for i in range(X_mri.shape[1])]
    snp_mri_names = [f"SNP_MRI_feat_{i:02d}" for i in range(X_mri.shape[1])]
    fold_id = folds_data["fold_id"]

    return {
        "rid": rid,
        "y": y,
        "fold_id": fold_id,
        "X_mri": X_mri,
        "mri_names": mri_names,
        "X_snp": X_snp,
        "snp_names": snp_names,
    }


def run_l2_logreg_cv(
    X: np.ndarray,
    y: np.ndarray,
    fold_id: np.ndarray,
    feature_names: list[str],
    c_grid: list[float] | None = None,
    max_iter: int = 2000,
    class_weight: str | None = None,
    random_state: int = 42,
):
    if c_grid is None:
        c_grid = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]

    unique_folds = np.sort(np.unique(fold_id))
    n_classes = len(np.unique(y))
    is_binary = n_classes == 2

    summary_rows = []
    oof_probs_by_c = {}
    coefs_by_c = {}

    for c_val in c_grid:
        bal_acc_scores = []
        macro_f1_scores = []
        auc_scores = []
        fold_coefs = []

        oof_preds = np.empty_like(y)
        if is_binary:
            oof_probs = np.full(len(y), np.nan, dtype=float)
        else:
            oof_probs = np.full((len(y), n_classes), np.nan, dtype=float)

        for k in unique_folds:
            val_mask = fold_id == k
            train_mask = ~val_mask

            X_train, y_train = X[train_mask], y[train_mask]
            X_val, y_val = X[val_mask], y[val_mask]

            # Pipeline ensures imputer and scaler are fit strictly on X_train inside each fold
            model = Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    (
                        "clf",
                        LogisticRegression(
                            C=c_val,
                            class_weight=class_weight,
                            max_iter=max_iter,
                            random_state=random_state,
                        ),
                    ),
                ]
            )
            model.fit(X_train, y_train)

            y_val_pred = model.predict(X_val)
            y_val_prob = model.predict_proba(X_val)

            oof_preds[val_mask] = y_val_pred
            if is_binary:
                oof_probs[val_mask] = y_val_prob[:, 1]
                auc = roc_auc_score(y_val, y_val_prob[:, 1])
            else:
                oof_probs[val_mask] = y_val_prob
                auc = roc_auc_score(
                    y_val, y_val_prob, multi_class="ovr", average="macro"
                )

            bal_acc_scores.append(balanced_accuracy_score(y_val, y_val_pred))
            macro_f1_scores.append(f1_score(y_val, y_val_pred, average="macro"))
            auc_scores.append(auc)

            clf_step = model.named_steps["clf"]
            fold_coefs.append(clf_step.coef_.copy())

        summary_rows.append(
            {
                "C": c_val,
                "bal_acc_mean": np.mean(bal_acc_scores),
                "bal_acc_std": np.std(bal_acc_scores),
                "macro_f1_mean": np.mean(macro_f1_scores),
                "macro_f1_std": np.std(macro_f1_scores),
                "roc_auc_mean": np.mean(auc_scores),
                "roc_auc_std": np.std(auc_scores),
            }
        )

        oof_probs_by_c[c_val] = oof_probs
        coefs_by_c[c_val] = np.array(fold_coefs)

    summary_df = pd.DataFrame(summary_rows)
    return summary_df, oof_probs_by_c, coefs_by_c, feature_names


def summarize_weights(coefs_3d: np.ndarray, feature_names: list[str], top_n: int = 15):
    # coefs_3d shape: (n_folds, n_coef_rows, n_features)
    weights_per_fold = coefs_3d.mean(axis=1)
    mean_w = weights_per_fold.mean(axis=0)
    std_w = weights_per_fold.std(axis=0)
    sign_consistency = np.mean(
        np.sign(weights_per_fold) == np.sign(mean_w)[None, :], axis=0
    )

    df = pd.DataFrame(
        {
            "feature": feature_names,
            "mean_weight": mean_w,
            "std_weight": std_w,
            "abs_mean_weight": np.abs(mean_w),
            "sign_consistency": sign_consistency,
        }
    ).sort_values("abs_mean_weight", ascending=False)

    return df.head(top_n)


if __name__ == "__main__":
    data = load_data_splits(
        cohort_path=os.path.join("./outputs/aligned_cohort.npz"),
        folds_path=os.path.join("./outputs/participant_folds.npz"),
    )

    print("Loaded cohort subjects:", len(data["rid"]))
    #print("X_mri shape:", data["X_mri"].shape)
    # print("X_snp shape:", data["X_snp"].shape)
    # print("Classes:", dict(zip(*np.unique(data["y"], return_counts=True))))

    c_grid = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]

    #sMRI-only L2 Logistic Regression baseline
    # summary_mri, oof_mri, coefs_mri, mri_names = run_l2_logreg_cv(
    #     X=data["X_mri"],
    #     y=data["y"],
    #     fold_id=data["fold_id"],
    #     feature_names=data["mri_names"],
    #     c_grid=c_grid,
    #     max_iter=2000,
    # )


    #SNP-only L2 Logistic Regression baseline
    # summary_snp, oof_snp, coefs_snp, snp_names = run_l2_logreg_cv(
    #         X=data["X_snp"],
    #         y=data["y"],
    #         fold_id=data["fold_id"],
    #         feature_names=data["snp_names"],
    #         c_grid=c_grid,
    #         max_iter=2000,
    #     )

    #SNP and MRI L2 Logistic Regression baseline 
    summary_snp_mri, oof_snp_mri, coefs_snp_mri, snp_mri_names = run_l2_logreg_cv(
                X=np.hstack([data["X_snp"], data["X_mri"]]),
                y=data["y"],
                fold_id=data["fold_id"],
                feature_names=np.hstack([data["snp_names"],data["mri_names"]]),
                c_grid=c_grid,
                max_iter=2000,
            )



    # print("\nsMRI-Only 5-Fold CV Summary")
    # print(summary_mri.to_string(index=False))

    # best_c = summary_mri.sort_values("roc_auc_mean", ascending=False).iloc[0]["C"]
    # print(f"\nBest C (by mean ROC-AUC): {best_c}")

    # print("\nTop sMRI features by |mean weight| across folds:")
    # print(summarize_weights(coefs_mri[best_c], mri_names, top_n=15).to_string(index=False))

    print("\nSNP and MRI 5-Fold CV Summary")
    print(summary_snp_mri.to_string(index=False))

    best_c = summary_snp_mri.sort_values("roc_auc_mean", ascending=False).iloc[0]["C"]
    print(f"\nBest C (by mean ROC-AUC): {best_c}")

    print("\nTop SNP and MRI features by |mean weight| across folds:")
    print(summarize_weights(coefs_snp_mri[best_c], snp_mri_names, top_n=15).to_string(index=False))