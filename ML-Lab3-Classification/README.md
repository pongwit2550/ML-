# ML-Lab3-Classification

โปรเจกต์ **ECG Heartbeat Classification** สำหรับจำแนกประเภทสัญญาณคลื่นไฟฟ้าหัวใจ (ECG) จากชุดข้อมูล MIT-BIH Arrhythmia Dataset ออกเป็น 5 คลาส (`0` ถึง `4`) โดยใช้โมเดล **Decision Tree Classifier** ด้วยภาษา Python ครอบคลุมตั้งแต่การโหลดข้อมูล การฝึกสอนโมเดล การประเมินผล การบันทึกผลลัพธ์เป็นไฟล์ `.csv` ไปจนถึงการสร้างกราฟแสดงประสิทธิภาพของโมเดล

## ชุดข้อมูลและการตั้งค่าการทดลอง (Dataset and Experiment Setup)

| หัวข้อ | รายละเอียด |
| :--- | :--- |
| **ชุดข้อมูล (Dataset)** | MIT-BIH Arrhythmia Dataset (`mitbih_train.csv`, `mitbih_test.csv`) |
| **ฟีเจอร์ (Features)** | ค่าสัญญาณคลื่นไฟฟ้าหัวใจต่อเนื่อง 187 คอลัมน์ (คอลัมน์ที่ `0` ถึง `186`) |
| **คลาสเป้าหมาย (Class Label)** | คอลัมน์ที่ `187` แบ่งเป็น 5 คลาส (`0`, `1`, `2`, `3`, `4`) |
| **การแบ่งข้อมูล (Train / Test)** | ใช้ชุดข้อมูลที่แบ่งไว้ล่วงหน้า (`mitbih_train.csv` สำหรับฝึกสอน / `mitbih_test.csv` สำหรับทดสอบ 21,892 ตัวอย่าง) |
| **อัลกอริทึม (Algorithm)** | `DecisionTreeClassifier(criterion='gini', max_depth=10, random_state=42)` |
| **ตัวชี้วัดผล (Metrics)** | Accuracy, Precision, Recall, F1-score และ Confusion Matrix |

## โครงสร้างโปรเจกต์ (Project Structure)

```text
ML-Lab3-Classification/
├── dicitionTree.py       # ฝึกสอนโมเดล Decision Tree, ประเมินผล และบันทึกผลลัพธ์เป็นไฟล์ .csv
├── plot_result.py        # อ่านผลลัพธ์จากไฟล์ .csv และสร้างกราฟประเมินประสิทธิภาพ
├── Dataset/              # โฟลเดอร์เก็บไฟล์ข้อมูลดิบ (mitbih_train.csv, mitbih_test.csv)
├── result_csv/           # โฟลเดอร์เก็บไฟล์ผลลัพธ์ .csv (ค่าทำนาย, รายงานรายคลาส, ค่าความแม่นยำรวม)
└── result_plot/          # โฟลเดอร์เก็บไฟล์รูปภาพกราฟ .png (Confusion Matrix, กราฟแท่งเปรียบเทียบรายคลาส)
```

## ผลการทดสอบโมเดล (Classification Performance)

* **ความแม่นยำรวม (Test Accuracy):** `0.9558` (95.58%)
* **Macro Average (Precision / Recall / F1-Score):** `0.8675` / `0.7212` / `0.7794`
* **Weighted Average (Precision / Recall / F1-Score):** `0.9534` / `0.9558` / `0.9529`

| คลาส (Class) | Precision | Recall | F1-Score | Support |
| :---: | :---: | :---: | :---: | :---: |
| **0** | 0.9611 | 0.9913 | 0.9760 | 18,118 |
| **1** | 0.8384 | 0.5504 | 0.6645 | 556 |
| **2** | 0.9145 | 0.7907 | 0.8481 | 1,448 |
| **3** | 0.6522 | 0.3704 | 0.4724 | 162 |
| **4** | 0.9712 | 0.9030 | 0.9359 | 1,608 |

### สรุปผลการวิเคราะห์จากผลลัพธ์ (Key Findings)
* **คลาสที่โมเดลจำแนกได้ดีที่สุด (Class 0 และ Class 4):** ได้คะแนนสูงทุกตัวชี้วัด โดยมี F1-score อยู่ที่ `0.9760` และ `0.9359` ตามลำดับ โดยเฉพาะ Class `0` ที่มีจำนวนข้อมูลทดสอบมากที่สุด (18,118 ตัวอย่าง) และทำค่า Recall ได้สูงถึง `0.9913`
* **ความสัมพันธ์ระหว่าง Precision และ Recall (Class 1, 2 และ 3):** ค่า Precision สูงกว่าค่า Recall อย่างชัดเจน หมายความว่าเมื่อโมเดลทายว่าเป็นคลาสกลุ่มนี้มักจะมีความแม่นยำสูง แต่ยังตรวจจับข้อมูลจริงได้ไม่ครบทั้งหมดเนื่องจากลักษณะสัญญาณบางส่วนคล้ายคลึงกับคลาสอื่น
* **ผลกระทบจากข้อมูลไม่สมดุล (Class Imbalance):** คลาส `3` มีคะแนนต่ำที่สุด (Recall `0.3704`, F1-score `0.4724`) เนื่องจากมีจำนวนตัวอย่างข้อมูลน้อยที่สุด (เพียง 162 ตัวอย่างในชุดทดสอบ) ทำให้โมเดลเรียนรู้รูปแบบของคลาสนี้ได้จำกัด และส่งผลให้ค่าเฉลี่ยแบบ Macro (`0.7794`) ต่ำกว่าค่าเฉลี่ยแบบ Weighted (`0.9529`)

### กราฟแสดงผลลัพธ์ (Visualizations)

| Confusion Matrix | กราฟเปรียบเทียบตัวชี้วัดรายคลาส |
| :---: | :---: |
| ![Confusion Matrix](result_plot/dt_confusion_matrix.png) | ![Class Metrics](result_plot/dt_class_metrics.png) |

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
   python dicitionTree.py
   ```

   ## เอกสารอ้างอิง

[1] Fazeli, S. (2018). *ECG Heartbeat Categorization Dataset* [Data set]. Kaggle. https://www.kaggle.com/datasets/shayanfazeli/heartbeat

[2] Kachuee, M., Fazeli, S., & Sarrafzadeh, M. (2018). ECG heartbeat classification: A deep transferable representation. In *2018 IEEE International Conference on Healthcare Informatics (ICHI)*, pp. 443–444. arXiv:1805.00794.

[3] Moody, G. B., & Mark, R. G. (2001). The impact of the MIT-BIH Arrhythmia Database. *IEEE Engineering in Medicine and Biology Magazine, 20*(3), pp. 45–50.

[4] Goldberger, A. L., et al. (2000). PhysioBank, PhysioToolkit, and PhysioNet: Components of a new research resource for complex physiologic signals. *Circulation, 101*(23), pp. e215–e220.

---

⭐ Research • Teaching • Innovation

4. **สร้างกราฟแสดงประสิทธิภาพ:**
   ```bash
   python plot_result.py
   ```
