# plot_mitbih.py
# ขั้นที่ 6: อ่านไฟล์ csv ผลลัพธ์ทุกขั้น แล้ววาดเป็นกราฟ
#
# สคริปต์นี้ไม่คำนวณอะไรใหม่ แค่อ่านผลที่ขั้นก่อนๆ บันทึกไว้แล้ววาดรูป
# จึงต้องรันขั้น 1-5 ให้ครบก่อน
#
# Input : results/*.csv
# Output: figures/*.png

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "results")
FIG_DIR = os.path.join(BASE_DIR, "figures")
FS = 125                      # sampling rate (Hz) ใช้แปลงจำนวนจุดเป็นวินาที
N_PLOT = 10000                # ข้อมูลมี 87,554 จุด วาดทั้งหมดจะช้าและทึบ จึงสุ่มมาแค่นี้
RANDOM_STATE = 42

CLASS_ORDER = ["N", "S", "V", "F", "Q"]
CLASS_NAME = {
    "N": "N: Normal",
    "S": "S: Supraventricular ectopic",
    "V": "V: Ventricular ectopic",
    "F": "F: Fusion",
    "Q": "Q: Unknown",
}
COLORS = ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple"]


def plot_example_beats():
    # วาดตัวอย่างการเต้น 1 ครั้งของแต่ละคลาส เพื่อให้เห็นว่ารูปคลื่นต่างกันอย่างไร
    raw = pd.read_csv(os.path.join(OUT_DIR, "ecg_raw.csv"))
    signal_cols = [c for c in raw.columns if c.startswith("x")]

    fig, axes = plt.subplots(5, 1, figsize=(10, 11), sharex=True)
    for i, lab in enumerate(CLASS_ORDER):
        row = raw[raw["label"] == lab].iloc[0]
        # trim_zeros(..., "b") ตัดศูนย์ที่เติมท้ายแถวออก ไม่ให้เส้นกราฟลากยาวเป็นเส้นตรง
        beat = np.trim_zeros(row[signal_cols].to_numpy(dtype=float), "b")
        time = np.arange(len(beat)) / FS
        axes[i].plot(time, beat, color=COLORS[i], linewidth=1.2)
        axes[i].set_title(CLASS_NAME[lab] + "  (" + row["file"] + ")", fontsize=10)
        axes[i].set_ylabel("normalized amplitude")
    axes[-1].set_xlabel("Time (s)")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "1_example_beats.png"), dpi=150)
    plt.close()


def plot_feature_boxplot():
    # boxplot ของแต่ละ feature แยกตามคลาส ดูว่า feature ไหนแยกคลาสได้
    # กล่องคือช่วง 25-75% ขีดกลางคือ median ถ้ากล่องของสองคลาสไม่ทับกัน แปลว่า feature นั้นแยกได้ดี
    feat = pd.read_csv(os.path.join(OUT_DIR, "ecg_features.csv"))
    cols = ["rr_sec", "mean", "std", "skewness", "kurtosis",
            "line_length", "peak_pos", "peak_width", "late_max"]

    fig, axes = plt.subplots(3, 3, figsize=(14, 10))
    axes = axes.flatten()
    for i, col in enumerate(cols):
        data = [feat[feat["label"] == lab][col] for lab in CLASS_ORDER]
        # showfliers=False ซ่อนจุดค่าโดด ไม่อย่างนั้นกล่องจะเล็กจนอ่านไม่ออก
        axes[i].boxplot(data, showfliers=False)
        axes[i].set_xticklabels(CLASS_ORDER)
        axes[i].set_title(col)
        axes[i].set_xlabel("Class")
    plt.suptitle("Feature distribution by class (outliers hidden)")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "2_feature_boxplot.png"), dpi=150)
    plt.close()


def plot_elbow():
    # กราฟ elbow: แกนซ้าย inertia (ยิ่งต่ำยิ่งแน่น), แกนขวา silhouette (ยิ่งสูงยิ่งดี)
    elbow = pd.read_csv(os.path.join(OUT_DIR, "ecg_elbow_result.csv"))

    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.plot(elbow["k"], elbow["inertia"], "o-", color="tab:blue")
    ax1.set_xlabel("Number of clusters (k)")
    ax1.set_ylabel("Inertia (WCSS)", color="tab:blue")

    ax2 = ax1.twinx()
    ax2.plot(elbow["k"], elbow["silhouette"], "s--", color="tab:red")
    ax2.set_ylabel("Silhouette score", color="tab:red")

    plt.title("Elbow method and Silhouette score")
    fig.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "3_elbow.png"), dpi=150)
    plt.close()


def plot_cluster_pca():
    res = pd.read_csv(os.path.join(OUT_DIR, "ecg_cluster_result.csv"))
    # สุ่มมาวาดแค่บางส่วน (ใช้ seed เดิมทุกครั้งให้ได้รูปเหมือนเดิม)
    res = res.sample(n=N_PLOT, random_state=RANDOM_STATE)

    # k = 5: ซ้าย = label จริง, ขวา = กลุ่มที่ K-Means แบ่งได้
    # ถ้าสองรูปหน้าตาเหมือนกัน แปลว่า clustering แบ่งตรงกับความจริง
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    for i, lab in enumerate(CLASS_ORDER):
        sub = res[res["label"] == lab]
        axes[0].scatter(sub["pc1"], sub["pc2"], s=6, alpha=0.5, color=COLORS[i], label=CLASS_NAME[lab])
    axes[0].set_title("True label (N, S, V, F, Q)")
    axes[0].set_xlabel("PC1")
    axes[0].set_ylabel("PC2")
    axes[0].legend(fontsize=8, markerscale=3)

    for c in sorted(res["cluster_k5"].unique()):
        sub = res[res["cluster_k5"] == c]
        axes[1].scatter(sub["pc1"], sub["pc2"], s=6, alpha=0.5, color=COLORS[c], label="Cluster " + str(c))
    axes[1].set_title("K-Means result (k=5)")
    axes[1].set_xlabel("PC1")
    axes[1].set_ylabel("PC2")
    axes[1].legend(fontsize=8, markerscale=3)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "4_cluster_pca_k5.png"), dpi=150)
    plt.close()

    # k = 2: ซ้าย = ปกติ/ผิดปกติจริง, ขวา = กลุ่มที่ K-Means แบ่งได้
    res["binary"] = res["label"].apply(lambda x: "normal" if x == "N" else "abnormal")
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    for i, name in enumerate(["normal", "abnormal"]):
        sub = res[res["binary"] == name]
        axes[0].scatter(sub["pc1"], sub["pc2"], s=6, alpha=0.5, color=COLORS[i], label=name)
    axes[0].set_title("True: normal vs abnormal")
    axes[0].set_xlabel("PC1")
    axes[0].set_ylabel("PC2")
    axes[0].legend(markerscale=3)

    for c in sorted(res["cluster_k2"].unique()):
        sub = res[res["cluster_k2"] == c]
        axes[1].scatter(sub["pc1"], sub["pc2"], s=6, alpha=0.5, color=COLORS[c], label="Cluster " + str(c))
    axes[1].set_title("K-Means result (k=2)")
    axes[1].set_xlabel("PC1")
    axes[1].set_ylabel("PC2")
    axes[1].legend(markerscale=3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "5_cluster_pca_k2.png"), dpi=150)
    plt.close()


def plot_crosstab(file_name, title, out_name):
    # heatmap ของตาราง crosstab: แถว = label จริง, คอลัมน์ = cluster
    # ช่องที่เข้มคือจำนวนมาก ถ้า clustering ตรงกับความจริง จะเห็นช่องเข้มเรียงเป็นเส้นทแยง
    ct = pd.read_csv(os.path.join(OUT_DIR, file_name), index_col=0)

    fig, ax = plt.subplots(figsize=(8, 5))
    im = ax.imshow(ct.values, cmap="Blues")
    ax.set_xticks(range(len(ct.columns)))
    ax.set_xticklabels(["Cluster " + str(c) for c in ct.columns])
    ax.set_yticks(range(len(ct.index)))
    ax.set_yticklabels(ct.index)
    for i in range(ct.shape[0]):
        for j in range(ct.shape[1]):
            v = ct.values[i, j]
            # ช่องเข้มใช้ตัวอักษรขาว ช่องอ่อนใช้ตัวอักษรดำ เพื่อให้อ่านออก
            color = "white" if v > ct.values.max() / 2 else "black"
            ax.text(j, i, format(int(v), ","), ha="center", va="center", color=color)
    ax.set_xlabel("K-Means cluster")
    ax.set_ylabel("True label")
    ax.set_title(title)
    plt.colorbar(im)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, out_name), dpi=150)
    plt.close()


def plot_evaluation():
    # แท่งเปรียบเทียบ metric ของ k=5 กับ k=2
    # เส้นประคือ baseline purity (ทายว่าทุกอันเป็น N) purity ต้องสูงกว่าเส้นนี้ถึงจะมีความหมาย
    ev = pd.read_csv(os.path.join(OUT_DIR, "ecg_evaluation.csv"))
    metrics = ["silhouette", "ARI", "NMI", "purity"]

    fig, ax = plt.subplots(figsize=(8, 5))
    width = 0.35
    x = range(len(metrics))
    for i in range(len(ev)):
        values = ev.loc[i, metrics].values.astype(float)
        pos = [p + i * width for p in x]
        bars = ax.bar(pos, values, width, label=ev.loc[i, "model"])
        for b, v in zip(bars, values):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, str(round(v, 2)), ha="center", fontsize=8)
    ax.axhline(ev.loc[0, "baseline_purity"], color="gray", linestyle="--", linewidth=1,
               label="baseline purity (all N)")
    ax.set_xticks([p + width / 2 for p in x])
    ax.set_xticklabels(metrics)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Clustering evaluation")
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "8_evaluation.png"), dpi=150)
    plt.close()


def plot_tuning_scaler_k():
    # ผลของ scaler และ k: แต่ละเส้นคือ scaler หนึ่งชนิด แกน x คือ k
    best = pd.read_csv(os.path.join(OUT_DIR, "ecg_tuning_best_per_k.csv"))
    metrics = ["silhouette", "ARI_5class", "purity_binary"]
    titles = ["Silhouette (no label)", "ARI vs N/S/V/F/Q", "Purity normal vs abnormal"]

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for i, m in enumerate(metrics):
        for j, scaler in enumerate(["standard", "minmax", "robust"]):
            sub = best[best["scaler"] == scaler]
            axes[i].plot(sub["k"], sub[m], "o-", color=COLORS[j], label=scaler)
        axes[i].set_title(titles[i])
        axes[i].set_xlabel("k")
        axes[i].set_xticks(sorted(best["k"].unique()))
        axes[i].legend()
    plt.suptitle("Tuning: effect of scaler and k (best setting of each)")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "9_tuning_scaler_k.png"), dpi=150)
    plt.close()


def plot_tuning_params():
    # ผลเฉลี่ยของ init และ n_init (standard scaler, k=5)
    t = pd.read_csv(os.path.join(OUT_DIR, "ecg_tuning_result.csv"))
    t = t[(t["scaler"] == "standard") & (t["k"] == 5)]
    params = ["init", "n_init"]

    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for i, p in enumerate(params):
        mean_score = t.groupby(p)[["inertia", "silhouette"]].mean()
        names = [str(v) for v in mean_score.index]

        axes[0, i].bar(names, mean_score["inertia"], color="tab:blue")
        axes[0, i].set_ylim(mean_score["inertia"].min() * 0.97, mean_score["inertia"].max() * 1.01)
        axes[0, i].set_title(p + " -> inertia (lower better)")

        axes[1, i].bar(names, mean_score["silhouette"], color="tab:red")
        axes[1, i].set_ylim(mean_score["silhouette"].min() * 0.97, mean_score["silhouette"].max() * 1.01)
        axes[1, i].set_title(p + " -> silhouette (higher better)")
    plt.suptitle("Tuning: average effect of each parameter (standard scaler, k=5)")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "10_tuning_params.png"), dpi=150)
    plt.close()


def plot_tuning_stability():
    # boxplot ของผลที่ได้จาก 10 seed: กล่องแคบ = ผลนิ่ง ไม่ขึ้นกับโชคของการสุ่ม
    st = pd.read_csv(os.path.join(OUT_DIR, "ecg_tuning_stability.csv"))
    groups = []
    names = []
    for init in ["k-means++", "random"]:
        for n_init in [1, 10, 20]:
            sub = st[(st["init"] == init) & (st["n_init"] == n_init)]
            groups.append(sub)
            names.append(init + "\nn_init=" + str(n_init))

    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    axes[0].boxplot([g["inertia"] for g in groups])
    axes[0].set_xticklabels(names)
    axes[0].set_title("Inertia over 10 random seeds (lower better)")
    axes[1].boxplot([g["ARI_5class"] for g in groups])
    axes[1].set_xticklabels(names)
    axes[1].set_title("ARI vs N/S/V/F/Q over 10 random seeds")
    plt.suptitle("Tuning: stability of init and n_init (standard scaler, k=5)")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "11_tuning_stability.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    os.makedirs(FIG_DIR, exist_ok=True)

    plot_example_beats()
    plot_feature_boxplot()
    plot_elbow()
    plot_cluster_pca()
    plot_crosstab("ecg_crosstab_k5.csv", "True label vs Cluster (k=5)", "6_crosstab_k5.png")
    plot_crosstab("ecg_crosstab_k2.csv", "Normal/abnormal vs Cluster (k=2)", "7_crosstab_k2.png")
    plot_evaluation()

    # กราฟจาก tune_mitbih.py (วาดเฉพาะเมื่อรัน tune แล้ว)
    if os.path.exists(os.path.join(OUT_DIR, "ecg_tuning_result.csv")):
        plot_tuning_scaler_k()
        plot_tuning_params()
        plot_tuning_stability()
        plot_crosstab("ecg_crosstab_tuned.csv", "True label vs Cluster (tuned k=5)", "12_crosstab_tuned.png")

    print("Saved all figures in folder:", FIG_DIR)