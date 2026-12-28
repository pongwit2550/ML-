# ECG Heartbeat Classification using K-Nearest Neighbors (KNN)

โปรเจกต์การจำแนกประเภทความผิดปกติของคลื่นไฟฟ้าหัวใจ (ECG Heartbeat Classification) โดยใช้อัลกอริทึม **K-Nearest Neighbors (KNN)** ร่วมกับข้อมูลสัญญาณคลื่นหัวใจแบบแบ่งจังหวะ (Heartbeat Segmented Waveform)

## โครงสร้างโปรเจกต์

```text
├── results/
│   ├── ecg_raw.csv                   # ข้อมูลคลื่นหัวใจนำเข้า (Features x0..xn และ class_id)
│   ├── knn_predictions.csv           # ผลเปรียบเทียบค่าจริงกับค่าทำนายรายตัวอย่าง
│   ├── knn_classification_report.csv # ตารางสรุปค่า Precision, Recall และ F1-Score
├── results_plots/
│   └── knn_confusion_matrix.png      # กราฟ Confusion Matrix แสดงผลการจำแนกแต่ละคลาส
├── KNN.py                            # สคริปต์สำหรับเทรนโมเดลและบันทึกผลลัพธ์
└── loaddata.py                       # สคริปต์สำหรับเตรียมข้อมูล -> ecg_raw.csv
```

## รายละเอียดชุดข้อมูล (Dataset)

ชุดข้อมูลประกอบด้วยจุดสัญญาณคลื่นไฟฟ้าหัวใจที่ผ่านการตัดแบ่งเป็นรายจังหวะการเต้น (Heartbeat Segmentation) และปรับสเกลค่าให้อยู่ในช่วง `[0, 1]` แล้ว แบ่งออกเป็น 5 คลาส ดังนี้:

| Class ID | ความหมาย (MIT-BIH Standard) | จำนวนชุดทดสอบ (Test Set) |
| :---: | :--- | :---: |
| **0** | Normal beat (N) - คลื่นหัวใจปกติ | 14,494 |
| **1** | Supraventricular ectopic beat (S) | 445 |
| **2** | Ventricular ectopic beat (V) | 1,158 |
| **3** | Fusion beat (F) | 128 |
| **4** | Unknown / Paced beat (Q) | 1,286 |

| Confusion Matrix |
| :---: |
| ![Confusion Matrix](./results_plots/knn_confusion_matrix.png) |


## การตั้งค่าโมเดล (Model Configuration)
* **การแบ่งข้อมูล (Train/Test Split):** 80% Train / 20% Test (`random_state=42`, `stratify=y`)
* **Features (`X`):** คอลัมน์สัญญาณตั้งแต่ `x0` ถึงคอลัมน์สุดท้าย (แทนที่ค่าว่างด้วย `0`)
* **Target (`y`):** คอลัมน์ `class_id`
* **Algorithm:** `KNeighborsClassifier(n_neighbors=5)`

## ผลการทดลอง (Evaluation Results)

โมเดล KNN สามารถจำแนกประเภทคลื่นหัวใจได้ความแม่นยำโดยรวม (**Overall Accuracy**) สูงถึง **97.47%** (17,068 จาก 17,511 ตัวอย่างในชุดทดสอบ)

### สรุปผลการทำนายรายคลาสจาก Confusion Matrix
* **Class 0:** ทายถูก 14,404 / 14,494 (99.38%)
* **Class 1:** ทายถูก 293 / 445 (65.84%)
* **Class 2:** ทายถูก 1,048 / 1,158 (90.50%)
* **Class 3:** ทายถูก 83 / 128 (64.84%)
* **Class 4:** ทายถูก 1,240 / 1,286 (96.42%)

### ข้อสังเกตและแนวทางพัฒนาต่อ
* **Class Imbalance:** เนื่องจากข้อมูลใน Class 0 มีจำนวนมากกว่าคลาสอื่นอย่างมาก ส่งผลให้ตัวอย่างบางส่วนใน Class 1 และ Class 3 ถูกทำนายผิดพลาดไปเป็น Class 0
* **การปรับปรุงในอนาคต:** สามารถเพิ่มประสิทธิภาพการตรวจจับคลาสกลุ่มน้อยได้โดยการกำหนด `weights='distance'` ใน KNN หรือใช้เทคนิค Oversampling (เช่น SMOTE) เฉพาะในชุดข้อมูล Train



## Tech Stack

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-8CAAE6?style=for-the-badge&logo=scipy&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge&logo=python&logoColor=white)

## วิธีการติดตั้งและรันโปรเจกต์ (How to Run)

1. **ติดตั้งไลบรารีที่จำเป็น:**
   * **สำหรับ Arch Linux:**
     ```bash
     sudo pacman -S python-pandas python-scikit-learn python-matplotlib
     ```
   * **สำหรับ pip ทั่วไป:**
     ```bash
     pip install pandas scikit-learn matplotlib
     ```
2. **เตรียมชุดข้อมูล:**
   นำไฟล์ `mitbih_train.csv` และ `mitbih_test.csv` ไปวางไว้ในโฟลเดอร์ `Dataset/`

3. **รันโมเดลและบันทึกผลลัพธ์ `.csv`:**
   ```bash
   python KNN.py
   ```

## เอกสารอ้างอิง

[1] Fazeli, S. (2018). *ECG Heartbeat Categorization Dataset* [Data set]. Kaggle. https://www.kaggle.com/datasets/shayanfazeli/heartbeat

[2] Kachuee, M., Fazeli, S., & Sarrafzadeh, M. (2018). ECG heartbeat classification: A deep transferable representation. In *2018 IEEE International Conference on Healthcare Informatics (ICHI)*, pp. 443–444. arXiv:1805.00794.

[3] Moody, G. B., & Mark, R. G. (2001). The impact of the MIT-BIH Arrhythmia Database. *IEEE Engineering in Medicine and Biology Magazine, 20*(3), pp. 45–50.

[4] Goldberger, A. L., et al. (2000). PhysioBank, PhysioToolkit, and PhysioNet: Components of a new research resource for complex physiologic signals. *Circulation, 101*(23), pp. e215–e220.

---

⭐ Research • Teaching • Innovation
