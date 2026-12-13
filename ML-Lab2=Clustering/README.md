# ML-02-Clustering (ECG)(Vibe Coding)

ECG Clustering เป็นโปรเจกต์ Python ที่ใช้ K-Means จัดกลุ่มการเต้นของหัวใจตามรูปร่างและจังหวะของคลื่น ครอบคลุมการโหลดข้อมูล การตัดศูนย์ที่เติมท้ายสัญญาณ การสกัด feature การจัดกลุ่ม การวัดผล และการปรับพารามิเตอร์ ผลลัพธ์ถูกบันทึกเป็นไฟล์ .csv และแสดงเป็นกราฟ

### ชุดข้อมูลและการตั้งค่าการทดลอง

| หัวข้อ | รายละเอียด |
| --- | --- |
| ชุดข้อมูล | [ECG Heartbeat Categorization Dataset (Kaggle)](https://www.kaggle.com/datasets/shayanfazeli/heartbeat) ใช้ไฟล์ `mitbih_train.csv` (ดัดแปลงจาก MIT-BIH Arrhythmia Database) |
| จำนวนตัวอย่าง | 87,554 การเต้นของหัวใจ (single-lead) 1 แถวต่อ 1 การเต้น |
| ความยาวสัญญาณ | 187 จุด sampling rate 125 Hz (ประมาณ 1.5 วินาที) เติมศูนย์ท้ายแถวให้ยาวเท่ากัน |
| คลาส | N (0) ปกติ 72,471 · S (1) supraventricular ectopic 2,223 · V (2) ventricular ectopic 5,788 · F (3) fusion 641 · Q (4) ไม่ทราบชนิด 6,431 |
| Preprocessing | ข้อมูลถูกตัดเป็นรายการเต้น, resample และ normalize ให้อยู่ในช่วง 0–1 มาแล้ว จึงไม่กรองสัญญาณเพิ่ม และตัดศูนย์ที่เติมท้ายแถวออกก่อนสกัด feature |
| Features | 9 feature: RR interval (คำนวณจากความยาวสัญญาณ), mean, std, skewness, kurtosis, line length, peak position, peak width (ความกว้าง QRS), late max (ช่วง T-wave) |
| Scaling | StandardScaler (mean 0, std 1) |
| Algorithm | K-Means, n_init=10, random_state=42 |
| Models | k = 5 (N, S, V, F, Q) และ k = 2 (ปกติ vs ผิดปกติ) |
| การเลือก k | Elbow method (inertia) + silhouette score, k = 2–10 (silhouette คำนวณจากการสุ่ม 5,000 การเต้น) |
| Visualization | PCA ลดเหลือ 2 มิติ (PC1 + PC2 อธิบาย variance ได้ 69.9%) |
| อ้างอิงเพิ่มเติม | Mohammad Kachuee, Shayan Fazeli, Majid Sarrafzadeh University of California, Los Angeles (UCLA) Los Angeles, USA https://arxiv.org/pdf/1805.00794 |

## โครงสร้างโปรเจกต์

```text
clustering/
├── run_mitbih.py             # รันทั้งโปรเจกต์
├── load_data_mitbih.py       # ขั้นที่ 1: csv -> results/ecg_raw.csv
├── preprocess_mitbih.py      # ขั้นที่ 2: ตัดศูนย์ท้ายแถว + สกัด feature -> results/ecg_features.csv
├── k_mean_mitbih.py          # ขั้นที่ 3: elbow + K-Means + PCA -> results/ecg_cluster_result.csv
├── evaluation_mitbih.py      # ขั้นที่ 4: วัดผล -> results/ecg_evaluation.csv
├── tune_mitbih.py            # ขั้นที่ 5: ปรับพารามิเตอร์ K-Means -> results/ecg_tuning_*.csv
├── plot_mitbih.py            # ขั้นที่ 6: อ่าน csv -> figures/*.png
├── requirements.txt          # Python packages
├── Dataset/                  # ข้อมูลดิบ: mitbih_train.csv
├── results/                  # ไฟล์ผลลัพธ์ .csv ทั้งหมด
└── figures/                  # ไฟล์กราฟ .png ทั้งหมด
```

### ประสิทธิภาพการจัดกลุ่ม

| โมเดล | เทียบกับ | Silhouette | Davies-Bouldin | ARI | NMI | Purity | Baseline purity |
|---|---|---:|---:|---:|---:|---:|---:|
| K-Means, k = 5 | N, S, V, F, Q | 0.265 | 1.176 | 0.034 | 0.045 | 0.828 | 0.828 |
| K-Means, k = 2 | ปกติ vs ผิดปกติ | **0.453** | **1.211** | **0.224** | **0.086** | 0.828 | 0.828 |

Baseline purity คือ purity ของโมเดลที่ทายว่าทุกการเต้นเป็น N (72,471 จาก 87,554 = 82.8%) ผลการจัดกลุ่มจะมีประโยชน์ก็ต่อเมื่อชนะค่านี้

**สรุป:** K-Means ที่ k = 2 แยกข้อมูลได้ดีกว่า k = 5 (silhouette และ ARI สูงกว่า) แต่ทั้งสองโมเดลไม่ชนะ baseline purity เมื่อใช้ feature ชุดนี้ K-Means ส่วนใหญ่แบ่งคลาส N ที่มีจำนวนมากออกเป็นหลายกลุ่ม แทนที่จะพบกลุ่มของ arrhythmia

<table>
  <tr>
    <td align="center" width="60%"><img src="figures/4_cluster_pca_k5.png" alt="PCA plot of true labels and K-Means clusters"></td>
  </tr>
  <tr>
    <td align="center"><b>PCA: label จริง vs K-Means (k = 5)</b><br/>คลาสต่างๆ ซ้อนทับกันมาก การเต้นที่ QRS กว้าง (V และ Q) รวมกลุ่มอยู่ทางซ้าย แต่คลาส N ที่มีจำนวนมากถูกตัดแบ่งออกเป็นหลายกลุ่ม</td>
  </tr>
</table>

---
### การปรับพารามิเตอร์ของ K-Means

| พารามิเตอร์ | ค่าที่ทดสอบ | ผลที่ได้ |
|---|---|---|
| `scaler` | standard, minmax, robust | robust ที่ k = 6 ตรงกับ label จริงมากที่สุด (ARI 0.462, purity 0.853) ส่วน standard และ minmax ใกล้เคียงการสุ่ม |
| `n_clusters` | 2, 3, 4, 5, 6 | silhouette สูงสุดที่ k = 2 ในทุก scaler |
| `n_init` | 1, 10, 20 | k-means++ ที่ n_init ≥ 10 นิ่งที่สุด (inertia std ≈ 2 จาก 10 seed เทียบกับ ≈ 3,900 เมื่อ n_init = 1) |
| `init` | k-means++, random | k-means++ ได้ inertia ต่ำกว่า (299,289 เทียบกับ 300,040 ที่ n_init = 10) |

`max_iter` และ `algorithm` ตรึงไว้ที่ 300 และ lloyd เพราะในการทดลองกับ EEG พบว่าไม่มีผลต่อผลลัพธ์

**สรุปการปรับพารามิเตอร์:** การเปลี่ยน standard scaler, k, `init` หรือ `n_init` ไม่ทำให้ผลตรงกับ label จริงดีขึ้น มีเพียง robust scaler ที่ k = 6 ที่ดีขึ้น ส่วน silhouette สูงของ robust ที่ k น้อย (0.88–0.93) ไม่ได้หมายถึงกลุ่มที่ดี เพราะที่ k = 2 มีกลุ่มเดียวที่ถือครอง 92% ของการเต้น (80,316 จาก 87,554) แต่ความตรงกับ label ต่ำ (ARI 0.162) การปรับปรุง feature น่าจะได้ผลมากกว่าการปรับ K-Means

<table>
  <tr>
    <td align="center" width="60%"><img src="figures/9_tuning_scaler_k.png" alt="Effect of scaler and k"></td>
  </tr>
  <tr>
    <td align="center"><b>Scaler และ k</b><br/>silhouette ที่สูง (robust) ไม่ได้แปลว่ากลุ่มที่ได้ตรงกับ label เสมอไป</td>
  </tr>
</table>

---

## Tech Stack

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-8CAAE6?style=for-the-badge&logo=scipy&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge&logo=python&logoColor=white)

## การติดตั้งบน Windows

รันคำสั่ง PowerShell ต่อไปนี้จากโฟลเดอร์ราก (root) ของโปรเจกต์ ใช้ **Python 3.10 แบบ 64-bit**

### 1. ตั้งค่า

```powershell
py -3.10 --version
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
```

### 2. ติดตั้ง package

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 3. ชุดข้อมูล

ดาวน์โหลดชุดข้อมูลจาก [Kaggle](https://www.kaggle.com/datasets/shayanfazeli/heartbeat) แล้ววางไฟล์นี้ไว้ที่ (อีกสามไฟล์ไม่ได้ใช้):

```text
Dataset/mitbih_train.csv
```

### 4. รัน

```powershell
.\.venv\Scripts\python.exe run_mitbih.py
```

การรันทั้งหมดใช้เวลาประมาณ 3–4 นาที

### Linux / macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python run_mitbih.py
```

## สรุป

K-Means ที่ใช้ feature 9 ตัวซึ่งออกแบบเองไม่สามารถแยก arrhythmia ทั้ง 5 คลาสได้ เมื่อใช้ k = 2 แยกกลุ่มปกติกับผิดปกติได้ดีกว่าการสุ่มเพียงเล็กน้อย (ARI 0.224) และ purity (82.8%) เท่ากับการทายว่าทุกการเต้นเป็นคลาสปกติ อย่างไรก็ตาม feature ที่ออกแบบมีข้อมูลที่ใช้ได้จริง เช่น ความกว้าง QRS ของการเต้นแบบ V (0.228 วินาที) กว้างกว่าการเต้นแบบ N (0.060 วินาที) เกือบ 4 เท่า แต่ label ของ dataset ขึ้นกับบริบท (เช่น การเต้นครั้งนั้นมาเร็วกว่าจังหวะปกติหรือไม่) ซึ่งหายไปเมื่อตัดการเต้นออกมาทีละครั้ง การใช้ feature ที่ดีขึ้น classifier แบบ supervised หรือใช้สัญญาณดิบจาก PhysioNet (เพื่อคำนวณ RR interval ก่อนและหลังการเต้นแต่ละครั้ง) อาจช่วยให้ผลดีขึ้น

## เอกสารอ้างอิง

[1] Fazeli, S. (2018). *ECG Heartbeat Categorization Dataset* [Data set]. Kaggle. https://www.kaggle.com/datasets/shayanfazeli/heartbeat

[2] Kachuee, M., Fazeli, S., & Sarrafzadeh, M. (2018). ECG heartbeat classification: A deep transferable representation. In *2018 IEEE International Conference on Healthcare Informatics (ICHI)*, pp. 443–444. arXiv:1805.00794.

[3] Moody, G. B., & Mark, R. G. (2001). The impact of the MIT-BIH Arrhythmia Database. *IEEE Engineering in Medicine and Biology Magazine, 20*(3), pp. 45–50.

[4] Goldberger, A. L., et al. (2000). PhysioBank, PhysioToolkit, and PhysioNet: Components of a new research resource for complex physiologic signals. *Circulation, 101*(23), pp. e215–e220.

---

⭐ Research • Teaching • Innovation
