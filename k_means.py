import os
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
K_MEANS_N_CLUSTERS = 5  # Number of clusters for K-Means
RANDOM_STATE = 42  # Random state for reproducibility


feature = pd.read_csv(os.path.join(OUT_DIR, "ecg_features.csv"))

def load_features():
    df = pd.read_csv(os.path.join(OUT_DIR, "eeg_features.csv"))
    feature_cols = [c for c in df.columns if c not in ["file", "label"]]
    # mean of the signal is not useful for brain state, drop it
    feature_cols.remove("mean")
    return df, feature_cols


def run_elbow(X, k_min=2, k_max=10):
    result = []
    for k in range(k_min, k_max + 1):
        model = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)
        labels = model.fit_predict(X)
        sil = silhouette_score(X, labels)
        result.append([k, model.inertia_, sil])
        print("k =", k, " inertia =", round(model.inertia_, 2), " silhouette =", round(sil, 4))
    return pd.DataFrame(result, columns=["k", "inertia", "silhouette"])

