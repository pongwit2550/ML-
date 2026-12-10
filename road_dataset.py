# load_data_mitbih.py
# Step 1: Load heartbeat ECG segments from the MIT-BIH Arrhythmia Dataset (Kaggle version)
# Each row of mitbih_train.csv = 1 heartbeat (187 samples, 125 Hz, ~1.5 sec) + 1 label column
# Output: results/ecg_raw.csv  (1 row = 1 heartbeat)

import os
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(BASE_DIR, "Dataset", "mitbih_train.csv")
OUT_DIR = os.path.join(BASE_DIR, "results")

# class id (last column in the csv) -> [class code, description]
# อ้างอิิงclass ตามเอกสารของ MIT-BIH Arrhythmia Dataset: https://www.kaggle.com/datasets/shayanfazeli/heartbeat
CLASS_INFO = {
    0: ["N", "Normal beat"],
    1: ["S", "Supraventricular ectopic beat"],
    2: ["V", "Ventricular ectopic beat"],
    3: ["F", "Fusion beat"],
    4: ["Q", "Unknown beat"],
}


def load_all_data():
    # file has no header: columns 0..186 = signal, column 187 = class id
    raw = pd.read_csv(DATA_FILE, header=None)

    n_points = raw.shape[1] - 1
    signals = raw.iloc[:, :n_points].to_numpy(dtype=np.float32)
    class_ids = raw.iloc[:, n_points].astype(int).to_numpy()

    # sanity check: every class id must be known
    unknown = set(class_ids) - set(CLASS_INFO)
    if unknown:
        raise ValueError("Unknown class id in data: " + str(sorted(unknown)))

    df = pd.DataFrame(signals, columns=["x" + str(i) for i in range(n_points)])
    df.insert(0, "label", [CLASS_INFO[c][0] for c in class_ids])
    df.insert(0, "class_id", class_ids)
    df.insert(0, "file", ["beat_" + str(i) for i in range(len(df))])
    return df


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    print("================Loading MIT-BIH Arrhythmia Dataset================")
    print("Loading data from:", DATA_FILE)

    df = load_all_data()
    print("Data shape:", df.shape)

    counts = df["class_id"].value_counts().sort_index()
    for class_id, n in counts.items():
        code, desc = CLASS_INFO[class_id]
        print("Class", class_id, "(" + code + ")", desc, ":", n, "beats")

    out_path = os.path.join(OUT_DIR, "ecg_raw.csv")
    df.to_csv(out_path, index=False)
    print("Saved ->", out_path)