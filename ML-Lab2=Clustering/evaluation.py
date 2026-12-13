# evaluation_mitbih.py
# ขั้นที่ 4: ตรวจผลการจัดกลุ่ม
#
# K-Means แบ่งกลุ่มโดยไม่เห็น label ดังนั้นเราตรวจผลได้ 2 แบบ
#
#   A) metric ภายใน (ไม่ต้องใช้เฉลย) ดูว่ากลุ่มที่ได้ "แน่นและห่างกัน" แค่ไหน
#       - Silhouette        (สูงดี, ช่วง -1 ถึง 1)
#       - Davies-Bouldin    (ต่ำดี) อัตราส่วนความฟุ้งของกลุ่มต่อระยะห่างระหว่างกลุ่ม
#       - Calinski-Harabasz (สูงดี) อัตราส่วน variance ระหว่างกลุ่ม ต่อ variance ภายในกลุ่ม
#
#   B) metric ภายนอก (เทียบกับเฉลย label จริง)
#       - ARI    (Adjusted Rand Index) กลุ่มที่แบ่งตรงกับ label แค่ไหน
#                หักส่วนที่ตรงโดยบังเอิญออกแล้ว: 0 = ดีเท่าการสุ่ม, 1 = ตรงเป๊ะ
#       - NMI    (Normalized Mutual Information) รู้กลุ่มแล้วรู้ label มากแค่ไหน (0 ถึง 1)
#       - Purity ในแต่ละกลุ่ม นับ label ที่พบมากที่สุดว่าเป็น "คำตอบ" แล้วนับว่าถูกกี่แถว
#
# ข้อควรระวัง: ข้อมูลไม่สมดุล (N ประมาณ 83%) purity มีค่าต่ำสุดที่ทายมั่วได้เสมอ
# เรียกว่า baseline = สัดส่วนของคลาสที่มากที่สุด (ทายว่าทุกอันเป็น N ก็ได้ ~0.83 แล้ว)
# ดังนั้น purity ที่ดูสูงอาจไม่ได้ดีจริง ให้เทียบกับ baseline และดู ARI เป็นหลัก
#
# Input : results/ecg_features.csv, results/ecg_cluster_result.csv
# Output: results/ecg_evaluation.csv
#         results/ecg_crosstab_k5.csv
#         results/ecg_crosstab_k2.csv

import os
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (silhouette_score, davies_bouldin_score,
                             calinski_harabasz_score, adjusted_rand_score,
                             normalized_mutual_info_score)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "results")
RANDOM_STATE = 42
SIL_SAMPLE = 5000                       # silhouette สุ่มมาแค่บางส่วนเพื่อให้เร็ว
ID_COLS = ["file", "class_id", "label"]
CLASS_ORDER = ["N", "S", "V", "F", "Q"]  # ลำดับแถวในตาราง crosstab


def purity_score(true_label, cluster):
    # สร้างตาราง: แถว = cluster, คอลัมน์ = label จริง, ช่อง = จำนวนที่ตรงกัน
    table = pd.crosstab(cluster, true_label)
    # แต่ละ cluster เอาช่องที่มากที่สุด (label ที่ชนะ) มารวมกัน แล้วหารด้วยจำนวนทั้งหมด
    return table.max(axis=1).sum() / table.values.sum()


def baseline_purity(true_label):
    # purity ที่ได้ถ้าไม่ทำอะไรเลย: ทายทุกแถวเป็นคลาสที่พบมากที่สุด
    return true_label.value_counts().max() / len(true_label)


def evaluate(X, true_label, cluster, name):
    return {
        "model": name,
        "n_clusters": len(set(cluster)),
        # --- metric ภายใน ---
        "silhouette": silhouette_score(X, cluster, sample_size=SIL_SAMPLE, random_state=RANDOM_STATE),
        "davies_bouldin": davies_bouldin_score(X, cluster),
        "calinski_harabasz": calinski_harabasz_score(X, cluster),
        # --- metric ภายนอก ---
        "ARI": adjusted_rand_score(true_label, cluster),
        "NMI": normalized_mutual_info_score(true_label, cluster),
        "purity": purity_score(true_label, cluster),
        # ค่าที่ purity ต้องชนะให้ได้ ถึงจะบอกได้ว่า clustering ช่วยอะไรจริง
        "baseline_purity": baseline_purity(true_label),
    }


if __name__ == "__main__":
    features = pd.read_csv(os.path.join(OUT_DIR, "ecg_features.csv"))
    result = pd.read_csv(os.path.join(OUT_DIR, "ecg_cluster_result.csv"))

    # สองไฟล์ต้องเรียงแถวตรงกัน ไม่งั้นจะเอา cluster ไปเทียบกับ label ของแถวอื่น
    assert (features["file"] == result["file"]).all(), "row order of the two files differs"

    # ใช้ feature และ scaler เดียวกับ k_mean_mitbih.py เพื่อให้วัดผลในปริภูมิเดียวกัน
    feature_cols = [c for c in features.columns if c not in ID_COLS]
    X = StandardScaler().fit_transform(features[feature_cols])

    # label แบบ 5 คลาส (N, S, V, F, Q)
    label_5 = result["label"]
    # label แบบ 2 คลาส: N = ปกติ, ที่เหลือ (S, V, F, Q) = ผิดปกติ
    label_2 = result["label"].apply(lambda x: "normal" if x == "N" else "abnormal")

    scores = []
    scores.append(evaluate(X, label_5, result["cluster_k5"], "KMeans k=5 vs N/S/V/F/Q"))
    scores.append(evaluate(X, label_2, result["cluster_k2"], "KMeans k=2 vs normal/abnormal"))
    scores = pd.DataFrame(scores).round(4)
    scores.to_csv(os.path.join(OUT_DIR, "ecg_evaluation.csv"), index=False)

    print("=== Evaluation ===")
    print(scores.to_string(index=False))

    # crosstab: ตารางนับ label จริง (แถว) เทียบกับ cluster (คอลัมน์)
    # อ่านง่ายที่สุดว่า cluster ไหนเก็บคลาสไหนไว้
    ct5 = pd.crosstab(result["label"], result["cluster_k5"]).reindex(CLASS_ORDER)
    ct2 = pd.crosstab(label_2, result["cluster_k2"]).reindex(["normal", "abnormal"])
    ct5.to_csv(os.path.join(OUT_DIR, "ecg_crosstab_k5.csv"))
    ct2.to_csv(os.path.join(OUT_DIR, "ecg_crosstab_k2.csv"))

    print("\n=== True label vs Cluster (k=5) ===")
    print(ct5)
    print("\n=== Normal/abnormal vs Cluster (k=2) ===")
    print(ct2)
    print("\nSaved -> results/ecg_evaluation.csv, results/ecg_crosstab_k5.csv, results/ecg_crosstab_k2.csv")