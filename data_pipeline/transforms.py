"""
Things that are FIT on the train years only (2012-2021) and then applied to every row:
  - block_type: K-Means on each forest block's 12-month fire profile + forest_frac
  - pca_*: StandardScaler + PCA on the 14 weather columns (keeps ~90% of the variance)
"""
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data_pipeline import config as C


# Cluster forest blocks by when in the year they burn. Type 0 = "quiet" (no fire in the train years).
def fit_block_types(fire_day, days, forest_frac, train_days):
    months = days.month.to_numpy()
    profile = np.stack([fire_day[:, train_days & (months == m)].sum(axis=1) for m in range(1, 13)], axis=1)
    total = profile.sum(axis=1)
    active = total > 0
    X = np.column_stack([profile[active] / total[active, None], forest_frac[active]])

    scores, best = {}, None
    for k in C.BLOCK_TYPE_K_OPTIONS:
        km = KMeans(n_clusters=k, n_init=10, random_state=C.RANDOM_SEED).fit(X)
        scores[k] = float(silhouette_score(X, km.labels_, random_state=C.RANDOM_SEED))
        if best is None or scores[k] > scores[best.n_clusters]:
            best = km

    # Renumber clusters 1..k by size (largest first) so the labels are stable between runs.
    order = np.argsort(-np.bincount(best.labels_))
    relabel = {old: new + 1 for new, old in enumerate(order)}
    labels = np.zeros(len(fire_day), dtype=int)
    labels[active] = [relabel[x] for x in best.labels_]

    types = []
    for t in range(best.n_clusters + 1):
        prof = profile[labels == t].sum(axis=0)
        types.append({
            "block_type": t,
            "blocks": int((labels == t).sum()),
            "train_fire_days": int(prof.sum()),
            "peak_month": int(prof.argmax() + 1) if prof.sum() else None,
            "share_may_jun": round(float(prof[4:6].sum() / prof.sum()), 3) if prof.sum() else None,
            "share_nov_feb": round(float(prof[[10, 11, 0, 1]].sum() / prof.sum()), 3) if prof.sum() else None,
        })
    info = {"k_chosen": best.n_clusters, "silhouette": scores, "types": types}
    return labels, info


# Fit scaler + PCA on the weather features of train days (one sample per weather point per day).
def fit_pca(wfeat, columns, train_days):
    X = np.column_stack([wfeat[c][:, train_days].ravel() for c in columns])
    model = make_pipeline(StandardScaler(), PCA(n_components=C.PCA_VARIANCE, svd_solver="full",
                                                random_state=C.RANDOM_SEED))
    model.fit(X)
    pca = model[-1]
    info = {"input_columns": columns, "n_components": int(pca.n_components_),
            "explained_variance": [round(float(v), 4) for v in pca.explained_variance_ratio_],
            "total_explained": round(float(pca.explained_variance_ratio_.sum()), 4)}
    return model, info


# Apply the fitted PCA to every point-day, then copy each block's point values into rows: pca_1..pca_k.
def add_pca(model, wfeat, columns, p_of_cell, keep):
    n_points, n_days = wfeat[columns[0]].shape
    X = np.column_stack([wfeat[c].ravel() for c in columns])
    Z = model.transform(X).reshape(n_points, n_days, -1)
    return {f"pca_{j + 1}": Z[p_of_cell][:, keep, j].ravel().astype("float32") for j in range(Z.shape[2])}
