# tune_mitbih.py
# ขั้นที่ 5: ปรับพารามิเตอร์ของ K-Means แล้วดูว่าผลดีขึ้นไหม
#
# แนวคิด: K-Means มี "ปุ่ม" ให้ปรับหลายอัน เราลองทุกชุดผสมแล้วเปรียบเทียบผล (grid search)
#
# Experiment 1 - Grid search (3 x 5 x 2 x 3 = 90 รอบ)
#   scaler : standard, minmax, robust  (วิธีปรับ scale ของ feature ก่อนทำ K-Means)
#   k      : 2, 3, 4, 5, 6             (จำนวนกลุ่ม)
#   init   : k-means++, random         (วิธีวางธงเริ่มต้น)
#   n_init : 1, 10, 20                 (สุ่มจุดเริ่มต้นกี่รอบ แล้วเก็บรอบที่ดีที่สุด)
#   max_iter=300 และ algorithm=lloyd ตายตัว เพราะในโปรเจกต์ EEG ทดลองแล้วว่าไม่ต่างกัน
#   และข้อมูลชุดนี้ใหญ่กว่าเดิมมาก (ลดจำนวนรอบเพื่อไม่ให้รันนานเกินไป)
#
# Experiment 2 - Stability test
#   รันการตั้งค่าเดียวกันด้วย seed ต่างกัน 10 ค่า ดูว่าผลแกว่งแค่ไหน
#   ถ้า n_init น้อย ผลจะขึ้นกับโชคของการสุ่มจุดเริ่มต้น
#
# เลือกการตั้งค่าที่ดีที่สุดด้วย silhouette (ไม่ต้องใช้ label) เพราะในงานจริง clustering ไม่มีเฉลย
# ส่วน ARI / NMI / purity ใช้เป็นแค่ตัวตรวจสอบ
# ข้อควรระวัง: silhouette ของ scaler ต่างชนิดเทียบกันตรงๆ ไม่ได้ เพราะวัดในปริภูมิที่ scale ต่างกัน
# จึงเปรียบเทียบเฉพาะภายใน scaler เดียวกัน
#
# Input : results/ecg_features.csv, results/ecg_cluster_result.csv
# Output: results/ecg_tuning_result.csv
#         results/ecg_tuning_best_per_k.csv
#         results/ecg_tuning_stability.csv
#         results/ecg_cluster_result_tuned.csv
#         results/ecg_crosstab_tuned.csv

import os
import time
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score, normalized_mutual_info_score
from evaluation import purity_score

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "results")
RANDOM_STATE = 42
SIL_SAMPLE = 5000
ID_COLS = ["file", "class_id", "label"]
CLASS_ORDER = ["N", "S", "V", "F", "Q"]

K_LIST = [2, 3, 4, 5, 6]
INIT_LIST = ["k-means++", "random"]
N_INIT_LIST = [1, 10, 20]
SCALER_LIST = ["standard", "minmax", "robust"]
MAX_ITER = 300
ALGORITHM = "lloyd"


def get_scaler(name):
    # standard : (x - mean) / std                ไวต่อค่าโดด (outlier)
    # minmax   : (x - min) / (max - min)         บีบเข้าช่วง 0..1 ค่าโดดตัวเดียวทำให้ที่เหลืออัดแน่น
    # robust   : (x - median) / IQR              ใช้ median กับ IQR จึงทนต่อค่าโดด (เช่น kurtosis สูงมาก)
    if name == "standard":
        return StandardScaler()
    if name == "minmax":
        return MinMaxScaler()
    return RobustScaler()


def run_one(X, label_5, label_2, k, init, n_init, seed):
    # รัน K-Means 1 ครั้งด้วยการตั้งค่าที่กำหนด แล้วคืนค่าคะแนนทุกแบบ
    start = time.time()
    model = KMeans(n_clusters=k, init=init, n_init=n_init, max_iter=MAX_ITER,
                   algorithm=ALGORITHM, random_state=seed)
    cluster = model.fit_predict(X)
    used_time = time.time() - start

    return {
        "inertia": model.inertia_,
        "n_iter": model.n_iter_,
        "time_sec": used_time,
        "silhouette": silhouette_score(X, cluster, sample_size=SIL_SAMPLE, random_state=RANDOM_STATE),
        "ARI_5class": adjusted_rand_score(label_5, cluster),
        "NMI_5class": normalized_mutual_info_score(label_5, cluster),
        "purity_5class": purity_score(label_5, cluster),
        "ARI_binary": adjusted_rand_score(label_2, cluster),
        "purity_binary": purity_score(label_2, cluster),
    }, cluster


if __name__ == "__main__":
    df = pd.read_csv(os.path.join(OUT_DIR, "ecg_features.csv"))
    feature_cols = [c for c in df.columns if c not in ID_COLS]
    label_5 = df["label"]
    label_2 = df["label"].apply(lambda x: "normal" if x == "N" else "abnormal")

    # fit scaler แต่ละชนิดเพียงครั้งเดียว แล้วใช้ซ้ำทุกรอบ (ประหยัดเวลา)
    X_scaled = {}
    for s in SCALER_LIST:
        X_scaled[s] = get_scaler(s).fit_transform(df[feature_cols])

    # ---------- Experiment 1: grid search ----------
    print("=== Experiment 1: Grid search ===")
    rows = []
    total = len(SCALER_LIST) * len(K_LIST) * len(INIT_LIST) * len(N_INIT_LIST)
    count = 0
    # วนลูปซ้อนครบทุกชุดผสมของพารามิเตอร์
    for scaler in SCALER_LIST:
        for k in K_LIST:
            for init in INIT_LIST:
                for n_init in N_INIT_LIST:
                    score, _ = run_one(X_scaled[scaler], label_5, label_2,
                                       k, init, n_init, RANDOM_STATE)
                    row = {"scaler": scaler, "k": k, "init": init, "n_init": n_init}
                    row.update(score)
                    rows.append(row)
                    count += 1
        print("scaler", scaler, "done (", count, "/", total, ")")

    tuning = pd.DataFrame(rows).round(4)
    tuning.to_csv(os.path.join(OUT_DIR, "ecg_tuning_result.csv"), index=False)

    # เลือกชุดที่ดีที่สุดของแต่ละ (scaler, k) ด้วย silhouette สูงสุด
    # หลายชุดให้กลุ่มเหมือนกันจึงเสมอกัน ถ้าเสมอให้เลือกชุดที่ปลอดภัยกว่า (n_init มากกว่า)
    sorted_tuning = tuning.sort_values(["silhouette", "n_init"], ascending=False)
    best_per_k = sorted_tuning.drop_duplicates(["scaler", "k"])
    best_per_k = best_per_k.sort_values(["scaler", "k"]).reset_index(drop=True)
    best_per_k.to_csv(os.path.join(OUT_DIR, "ecg_tuning_best_per_k.csv"), index=False)

    print("\nBest setting for each scaler and k (by silhouette):")
    show_cols = ["scaler", "k", "init", "n_init", "silhouette",
                 "ARI_5class", "purity_5class", "ARI_binary", "purity_binary"]
    print(best_per_k[show_cols].to_string(index=False))

    # ---------- Experiment 2: ความนิ่งของผลเมื่อสุ่ม seed 10 ค่า ----------
    print("\n=== Experiment 2: Stability (10 seeds, standard scaler, k=5) ===")
    rows = []
    for init in INIT_LIST:
        for n_init in N_INIT_LIST:
            for seed in range(10):
                score, _ = run_one(X_scaled["standard"], label_5, label_2,
                                   5, init, n_init, seed)
                row = {"init": init, "n_init": n_init, "seed": seed}
                row.update(score)
                rows.append(row)
    stability = pd.DataFrame(rows).round(4)
    stability.to_csv(os.path.join(OUT_DIR, "ecg_tuning_stability.csv"), index=False)

    # สรุปค่าเฉลี่ยและส่วนเบี่ยงเบนมาตรฐาน: std ต่ำ = ผลนิ่ง
    summary = stability.groupby(["init", "n_init"]).agg(
        inertia_mean=("inertia", "mean"), inertia_std=("inertia", "std"),
        silhouette_mean=("silhouette", "mean"), silhouette_std=("silhouette", "std"),
        ARI_mean=("ARI_5class", "mean"), ARI_std=("ARI_5class", "std"),
    ).round(4)
    print(summary)

    # ---------- Train โมเดลที่ปรับแล้ว (k=5) ----------
    # เลือกชุดที่ดีที่สุดของ standard scaler k=5 เพื่อเทียบกับ k_mean_mitbih.py ได้ตรงๆ
    tuned = best_per_k[(best_per_k["scaler"] == "standard") & (best_per_k["k"] == 5)].iloc[0]
    print("\nTuned model (standard, k=5): init =", tuned["init"], ", n_init =", int(tuned["n_init"]))

    _, cluster = run_one(X_scaled["standard"], label_5, label_2, 5, tuned["init"],
                         int(tuned["n_init"]), RANDOM_STATE)

    # เอา pc1, pc2 จาก k_mean_mitbih.py มาใช้วาดกราฟ (ไม่ต้องคำนวณ PCA ซ้ำ)
    base = pd.read_csv(os.path.join(OUT_DIR, "ecg_cluster_result.csv"))
    result = base[["file", "label", "pc1", "pc2"]].copy()
    result["cluster_tuned"] = cluster
    result.to_csv(os.path.join(OUT_DIR, "ecg_cluster_result_tuned.csv"), index=False)

    ct = pd.crosstab(result["label"], result["cluster_tuned"]).reindex(CLASS_ORDER)
    ct.to_csv(os.path.join(OUT_DIR, "ecg_crosstab_tuned.csv"))
    print(ct)

    print("\nSaved -> results/ecg_tuning_result.csv, ecg_tuning_best_per_k.csv, ecg_tuning_stability.csv,")
    print("         ecg_cluster_result_tuned.csv, ecg_crosstab_tuned.csv")