# k_mean_mitbih.py
# ขั้นที่ 3: จัดกลุ่มการเต้นของหัวใจด้วย K-Means
#
# แนวคิด K-Means: ข้อมูลแต่ละแถวคือจุดหนึ่งจุดในปริภูมิ 9 มิติ (9 feature)
#   1) วาง "ธง" (centroid) k จุด
#   2) ทุกจุดเลือกเข้ากลุ่มของธงที่ใกล้ที่สุด (ระยะ Euclidean)
#   3) ย้ายธงไปอยู่ตรงกลาง (ค่าเฉลี่ย) ของสมาชิกในกลุ่ม
#   ทำข้อ 2-3 ซ้ำจนไม่มีจุดใดย้ายกลุ่ม  สิ่งที่ถูกทำให้ต่ำสุดคือ inertia
#   (ผลรวมระยะทางกำลังสองจากแต่ละจุดถึงธงของมัน)
#   K-Means ไม่เคยเห็น label เลย แบ่งกลุ่มจากรูปร่างของข้อมูลอย่างเดียว
#
#   3.1 ปรับ scale ของ feature ให้ mean = 0, std = 1
#   3.2 ใช้ elbow method + silhouette กับ k = 2..10 เพื่อช่วยเลือก k
#   3.3 train K-Means ด้วย k = 5 (5 คลาส N, S, V, F, Q) และ k = 2 (ปกติ vs ผิดปกติ)
#   3.4 ลดมิติเหลือ 2 มิติด้วย PCA (ใช้สำหรับวาดกราฟเท่านั้น)
#
# ข้อมูลมี 87,554 แถว silhouette ต้องคำนวณระยะทางทุกคู่จุด ถ้าใช้ข้อมูลทั้งหมดจะช้ามาก
# จึงสุ่มมาคำนวณครั้งละ SIL_SAMPLE แถว (K-Means ยัง train ด้วยข้อมูลทั้งหมด)
#
# Input : results/ecg_features.csv
# Output: results/ecg_elbow_result.csv
#         results/ecg_cluster_result.csv
#         results/ecg_cluster_centers.csv

import os
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "results")
K_MAIN = 5
RANDOM_STATE = 42
SIL_SAMPLE = 5000   # จำนวนแถวที่สุ่มมาคำนวณ silhouette
ID_COLS = ["file", "class_id", "label"]


def load_features():
    df = pd.read_csv(os.path.join(OUT_DIR, "ecg_features.csv"))
    # ทุกคอลัมน์ที่ไม่ใช่ข้อมูลระบุตัวตนคือ feature
    feature_cols = [c for c in df.columns if c not in ID_COLS]
    return df, feature_cols


def silhouette(X, labels):
    # silhouette ของจุดหนึ่ง = (b - a) / max(a, b)
    #   a = ระยะเฉลี่ยถึงสมาชิกในกลุ่มเดียวกัน
    #   b = ระยะเฉลี่ยถึงกลุ่มที่ใกล้ที่สุดถัดไป
    # ใกล้ 1 = อยู่ในกลุ่มที่ใช่ชัดเจน, ใกล้ 0 = อยู่ตรงรอยต่อ, ติดลบ = น่าจะอยู่ผิดกลุ่ม
    # sample_size = สุ่มมาแค่บางส่วนเพื่อให้เร็ว
    return silhouette_score(X, labels, sample_size=SIL_SAMPLE, random_state=RANDOM_STATE)


def run_elbow(X, k_min=2, k_max=10):
    # ลองแบ่งทีละ k แล้วบันทึก inertia และ silhouette
    # elbow: inertia ลดลงเสมอเมื่อ k เพิ่ม ให้ดูจุดที่เส้นเริ่มลดช้าลง (ข้อศอก)
    # เพราะหลังจุดนั้นการเพิ่มกลุ่มไม่คุ้มแล้ว
    result = []
    for k in range(k_min, k_max + 1):
        # n_init=10: สุ่มจุดเริ่มต้นใหม่ 10 รอบแล้วเก็บรอบที่ inertia ต่ำสุด
        # เพราะ K-Means อาจติดอยู่ในคำตอบที่ไม่ดีที่สุด (local minimum)
        model = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)
        labels = model.fit_predict(X)
        sil = silhouette(X, labels)
        result.append([k, model.inertia_, sil])
        print("k =", k, " inertia =", round(model.inertia_, 2), " silhouette =", round(sil, 4))
    return pd.DataFrame(result, columns=["k", "inertia", "silhouette"])


if __name__ == "__main__":
    df, feature_cols = load_features()
    print("Use", len(feature_cols), "features:", feature_cols)
    print("Data:", df.shape)

    # ปรับ scale: feature แต่ละตัวมีหน่วยต่างกัน (วินาที, สัดส่วน, ค่าไม่มีหน่วย)
    # K-Means วัดระยะด้วย Euclidean ถ้าไม่ scale ตัวที่มีค่ากว้างที่สุด (เช่น kurtosis)
    # จะครอบงำการวัดระยะทาง StandardScaler: z = (x - mean) / std
    scaler = StandardScaler()
    X = scaler.fit_transform(df[feature_cols])

    # elbow method
    print("\n--- Elbow method ---")
    elbow = run_elbow(X)
    elbow.to_csv(os.path.join(OUT_DIR, "ecg_elbow_result.csv"), index=False)

    # K-Means k = 5 (เทียบกับ 5 คลาส)
    print("\n--- Train K-Means k =", K_MAIN, "---")
    km5 = KMeans(n_clusters=K_MAIN, n_init=10, random_state=RANDOM_STATE)
    cluster_k5 = km5.fit_predict(X)

    # K-Means k = 2 (เทียบกับ ปกติ N vs ผิดปกติ S/V/F/Q)
    print("--- Train K-Means k = 2 ---")
    km2 = KMeans(n_clusters=2, n_init=10, random_state=RANDOM_STATE)
    cluster_k2 = km2.fit_predict(X)

    # PCA 2 มิติสำหรับวาดกราฟ: หมุนแกนให้แกนแรกชี้ไปทางที่ข้อมูลกระจายมากที่สุด
    # แล้วเก็บแค่ 2 แกน (clustering ทำในมิติเต็มของ feature ไม่ได้ใช้ผลนี้)
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    X_pca = pca.fit_transform(X)
    print("PCA explained variance:", pca.explained_variance_ratio_.round(3))

    # บันทึกผลการจัดกลุ่ม (เก็บ label จริงไว้ข้างๆ เพื่อใช้ตรวจในขั้น evaluation)
    result = df[ID_COLS].copy()
    result["cluster_k5"] = cluster_k5
    result["cluster_k2"] = cluster_k2
    result["pc1"] = X_pca[:, 0]
    result["pc2"] = X_pca[:, 1]
    result.to_csv(os.path.join(OUT_DIR, "ecg_cluster_result.csv"), index=False)

    # บันทึกจุดศูนย์กลางของแต่ละกลุ่ม แปลงกลับเป็นหน่วยเดิมเพื่อให้อ่านความหมายได้
    # เช่น cluster ที่ peak_width สูงน่าจะเป็นกลุ่มของ V beat
    centers = scaler.inverse_transform(km5.cluster_centers_)
    centers = pd.DataFrame(centers, columns=feature_cols)
    centers.insert(0, "cluster", range(K_MAIN))
    centers.to_csv(os.path.join(OUT_DIR, "ecg_cluster_centers.csv"), index=False)

    print("\nCluster centers (k=5, original units):")
    print(centers.round(3).to_string(index=False))

    print("\nTrue label vs cluster (k=5):")
    print(pd.crosstab(result["label"], result["cluster_k5"]))

    print("\nSaved -> results/ecg_elbow_result.csv, results/ecg_cluster_result.csv, results/ecg_cluster_centers.csv")