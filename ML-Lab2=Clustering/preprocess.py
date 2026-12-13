# preprocess_mitbih.py
# ขั้นที่ 2: เตรียมข้อมูลการเต้นของหัวใจก่อนนำไปทำ clustering
#
# ปัญหา: การเต้น 1 ครั้งมี 187 ตัวเลข ซึ่งเยอะเกินกว่าจะนำมาเทียบกันตรงๆ
#        และท้ายแถวยังมีศูนย์ที่เติมไว้ให้ยาวเท่ากัน (ไม่ใช่สัญญาณจริง)
# วิธีแก้: ตัดศูนย์ออก แล้วสรุปแต่ละการเต้นเหลือ 9 ตัวเลข (feature) ที่บอกลักษณะของมัน
#
#   2.1 หาความยาวจริงของการเต้นแต่ละครั้ง (ตัดศูนย์ที่เติมไว้ท้ายแถวออก)
#   2.2 สกัด feature จากส่วนที่เป็นสัญญาณจริง
#       - จังหวะ   : rr_sec        = ระยะเวลา 1 รอบการเต้น
#       - รูปร่าง  : mean, std, skewness, kurtosis, line_length
#       - ยอดคลื่น : peak_pos, peak_width, late_max
#         (feature กลุ่มยอดคลื่นใช้เฉพาะช่วง RR ของการเต้นตัวเอง เพราะสัญญาณถูกตัดมายาว
#          1.2 เท่าของ RR ท้ายแถวจึงมักมี R-peak ของการเต้นครั้งถัดไปติดมาด้วย)
#
# ไม่ใช้ low-pass filter: ข้อมูลถูก resample เป็น 125 Hz และ normalize ให้อยู่ในช่วง 0..1 แล้ว
# และแต่ละการเต้นถูกตัดสั้นแล้วเติมศูนย์ต่อท้าย ถ้ากรองสัญญาณที่เติมศูนย์จะเกิด ringing
# ตรงจุดที่สัญญาณกระโดดลงเป็นศูนย์ (ผู้สร้าง dataset เองก็ไม่ได้กรอง จึงใช้สัญญาณตามที่เผยแพร่มา)
#
# Input : results/ecg_raw.csv
# Output: results/ecg_features.csv

import os
import numpy as np
import pandas as pd
from scipy.stats import skew, kurtosis

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "results")
FS = 125  # sampling rate (Hz) = วัดสัญญาณ 125 ครั้งต่อวินาที
# แต่ละการเต้นถูกตัดมายาว 1.2 เท่าของค่ามัธยฐาน RR interval ในช่วง 10 วินาที
# อ้างอิง: Kachuee et al., 2018 (arXiv:1805.00794) หัวข้อ III-A ขั้นที่ 5-6
WINDOW_RATIO = 1.2
'''
window ratio 
อ้างอิงจาก https://arxiv.org/pdf/1805.00794 
ECG Heartbeat Classification: A Deep Transferable Representation
'''
MIN_LENGTH = 10     # การเต้นที่สั้นกว่านี้ข้อมูลน้อยเกินกว่าจะสกัด feature ได้


def beat_length(signal):
    # วิธีหาความยาวจริง: ดูว่าค่าที่ "ไม่ใช่ศูนย์" ตัวสุดท้ายอยู่ที่ index ไหน
    # ตัวอย่าง [0.9, 0.4, 0.1, 0, 0, 0] -> ตัวสุดท้ายที่ไม่ใช่ศูนย์อยู่ index 2 -> ยาว 3 จุด
    nonzero = np.nonzero(signal)[0]
    if len(nonzero) == 0:
        return 0
    return nonzero[-1] + 1


def peak_width(beat, half=0.5):
    # วัดความกว้างของยอดคลื่นหลักที่ "ครึ่งความสูง" (หน่วยเป็นวินาที)
    # (เหมือนวัดความกว้างของภูเขาที่ระดับกลางเขา)
    # วิธีทำ: เริ่มจากจุดสูงสุด แล้วเดินไปทางซ้ายและขวาทีละจุด
    #         จนกว่าสัญญาณจะต่ำกว่าครึ่งหนึ่งของยอด ระยะที่เดินได้คือความกว้าง
    # ใน ECG ค่านี้ใกล้เคียงกับความกว้างของ QRS: การเต้นปกติแคบ ส่วน V beat กว้าง
    peak = np.argmax(beat)
    level = beat[peak] * half
    left = peak
    while left > 0 and beat[left - 1] >= level:
        left -= 1
    right = peak
    while right < len(beat) - 1 and beat[right + 1] >= level:
        right += 1
    return (right - left + 1) / FS


def extract_features(beat):
    # รับสัญญาณของการเต้น 1 ครั้ง (ตัดศูนย์แล้ว) คืนค่า feature เป็น dict
    n = len(beat)
    f = {}

    # --- จังหวะ ---
    # ความยาวสัญญาณ = 1.2 x RR  ->  RR = ความยาว / 1.2
    # n / FS แปลงจำนวนจุดเป็นวินาที แล้วหารด้วย 1.2 ได้ RR interval
    # (เก็บเป็น RR หน่วยวินาที ไม่ใช้อัตราการเต้น เพราะ 60 / RR จะพุ่งสูงผิดปกติเมื่อการเต้นสั้นมาก)
    rr_sec = n / FS / WINDOW_RATIO
    f["rr_sec"] = rr_sec

    # --- รูปร่างของการเต้นทั้งครั้ง ---
    # ไม่ใช้ min / max / range เพราะข้อมูล normalize แล้ว ได้ 0 / 1 / 1 ทุกแถว (ไม่มีข้อมูล)
    f["mean"] = np.mean(beat)             # ความสูงเฉลี่ย: ต่ำ = ส่วนใหญ่ราบ มียอดแหลมเดียว
    f["std"] = np.std(beat)               # ความแกว่งรอบค่าเฉลี่ย
    f["skewness"] = skew(beat)            # ความเบ้: บวกมาก = ส่วนใหญ่ต่ำ แต่มียอดสูงโผล่
    f["kurtosis"] = kurtosis(beat)        # ความแหลมของยอด: สูง = แหลมและแคบ
    # line length = ผลรวมของ |ต่างกันระหว่างจุดติดกัน| คือความยาวเส้นกราฟถ้าลากเชือกทาบ
    # หารด้วยความยาว ไม่อย่างนั้นการเต้นที่ช้าจะได้ค่าสูงกว่าเพียงเพราะสัญญาณยาวกว่า
    f["line_length"] = np.sum(np.abs(np.diff(beat))) / n

    # --- ยอดคลื่นหลัก (R peak) ---
    # การเต้นตัวเอง = ช่วง RR แรกเท่านั้น หยุดก่อนถึง R-peak ของการเต้นครั้งถัดไปเล็กน้อย
    # (0.9 คือระยะเผื่อ) ถ้าไม่ตัดออก argmax อาจไปเจอ R ของการเต้นครั้งถัดไปแทน
    own = beat[:max(3, int(n / WINDOW_RATIO * 0.9))]
    f["peak_pos"] = np.argmax(own) / len(own)           # ยอดอยู่ตำแหน่งไหน (0 = ต้น, 1 = ท้าย)
    f["peak_width"] = peak_width(own)                   # ความกว้างของยอด (วินาที)
    f["late_max"] = np.max(own[len(own) // 2:])         # ความสูงสุดของครึ่งหลัง (ช่วง T-wave)
    return f


if __name__ == "__main__":
    raw = pd.read_csv(os.path.join(OUT_DIR, "ecg_raw.csv"))
    # คอลัมน์สัญญาณคือคอลัมน์ที่ชื่อขึ้นต้นด้วย x (x0..x186)
    signal_cols = [c for c in raw.columns if c.startswith("x")]
    signals = raw[signal_cols].to_numpy(dtype=float)
    print("Raw data:", raw.shape)

    feature_rows = []
    skipped = 0
    for i in range(len(raw)):
        # 1) หาความยาวจริง  2) ตัดศูนย์ท้ายแถวออก  3) สกัด feature
        n = beat_length(signals[i])
        if n < MIN_LENGTH:
            skipped += 1
            continue
        feats = extract_features(signals[i, :n])
        # เก็บ file / class_id / label ติดไปด้วย เพื่อใช้เทียบเฉลยในขั้น evaluation
        feats["file"] = raw.loc[i, "file"]
        feats["class_id"] = raw.loc[i, "class_id"]
        feats["label"] = raw.loc[i, "label"]
        feature_rows.append(feats)

        if (i + 1) % 20000 == 0:
            print("  processed", i + 1, "/", len(raw))

    features = pd.DataFrame(feature_rows)

    # ย้ายคอลัมน์ข้อมูลระบุตัวตน (file, class_id, label) ไปไว้ด้านหน้า
    id_cols = ["file", "class_id", "label"]
    features = features[id_cols + [c for c in features.columns if c not in id_cols]]

    print("Skipped (too short):", skipped)
    print("Feature table:", features.shape)
    # ค่าเฉลี่ยของแต่ละ feature แยกตามคลาส: ดูว่า feature ไหนแยกคลาสได้
    # เช่น peak_width ของ V ควรสูงกว่า N มาก
    print("\nAverage of each feature by class:")
    print(features.drop(columns=["file", "class_id"]).groupby("label").mean().round(3).to_string())

    out_path = os.path.join(OUT_DIR, "ecg_features.csv")
    features.to_csv(out_path, index=False)
    print("\nSaved ->", out_path)