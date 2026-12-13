# preprocess_mitbih.py
# ขั้นที่ 2: เตรียมข้อมูลการเต้นของหัวใจก่อนนำไปทำ clustering
#   2.1 หาความยาวจริงของการเต้นแต่ละครั้ง (ตัดศูนย์ที่เติมไว้ท้ายแถวออก)
#   2.2 สกัด feature จากส่วนที่เป็นสัญญาณจริง
#       - จังหวะ   : RR interval ที่คำนวณจากความยาวของการเต้น
#       - รูปร่าง  : mean, std, skewness, kurtosis, line length
#       - ยอดคลื่น : ตำแหน่งและความกว้างของยอดคลื่นหลัก, ความสูงช่วง T-wave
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
FS = 125 # sampling frequency (Hz)
WINDOW_RATIO = 1.2 
'''window ratio 
อ้างอิงจาก https://arxiv.org/pdf/1805.00794 
ECG Heartbeat Classification: A Deep Transferable Representation'''
# แต่ละการเต้นถูกตัดมายาว 1.2 เท่าของค่ามัธยฐาน RR interval ในช่วง 10 วินาที
# อ้างอิง: Kachuee et al., 2018 (arXiv:1805.00794) หัวข้อ III-A ขั้นที่ 5-6
MIN_LENGTH = 10     # การเต้นที่สั้นกว่านี้ข้อมูลน้อยเกินกว่าจะสกัด feature ได้


def beat_length(signal):
    # ตำแหน่งของค่าที่ไม่ใช่ศูนย์ตัวสุดท้าย + 1 = ความยาวจริงของการเต้น
    nonzero = np.nonzero(signal)[0]
    if len(nonzero) == 0:
        return 0
    return nonzero[-1] + 1


def peak_width(beat, half=0.5):
    # ความกว้างของยอดคลื่นหลักที่ครึ่งความสูง (หน่วยเป็นวินาที)
    # เริ่มจากจุดที่สูงที่สุด แล้วเดินไปทางซ้ายและขวาจนสัญญาณต่ำกว่าครึ่งหนึ่งของยอด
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
    n = len(beat)
    f = {}

    # จังหวะ: ความยาวสัญญาณ = 1.2 x RR  ->  RR = ความยาว / 1.2
    # (เก็บเป็น RR หน่วยวินาที ไม่ใช้อัตราการเต้น เพราะ 60 / RR จะพุ่งสูงผิดปกติเมื่อการเต้นสั้นมาก)
    rr_sec = n / FS / WINDOW_RATIO
    f["rr_sec"] = rr_sec

    # รูปร่างของการเต้นทั้งครั้ง (ไม่ใช้ min / max / range เพราะได้ 0 / 1 / 1 เสมอ)
    f["mean"] = np.mean(beat)
    f["std"] = np.std(beat)
    f["skewness"] = skew(beat)
    f["kurtosis"] = kurtosis(beat)
    # หารด้วยความยาว ไม่อย่างนั้นการเต้นที่ช้าจะได้ค่าสูงกว่าเพียงเพราะสัญญาณยาวกว่า
    f["line_length"] = np.sum(np.abs(np.diff(beat))) / n

    # การเต้นตัวเอง = ช่วง RR แรกเท่านั้น หยุดก่อนถึง R-peak ของการเต้นครั้งถัดไปเล็กน้อย
    own = beat[:max(3, int(n / WINDOW_RATIO * 0.9))]
    f["peak_pos"] = np.argmax(own) / len(own)
    f["peak_width"] = peak_width(own)
    f["late_max"] = np.max(own[len(own) // 2:])
    return f


if __name__ == "__main__":
    raw = pd.read_csv(os.path.join(OUT_DIR, "ecg_raw.csv"))
    signal_cols = [c for c in raw.columns if c.startswith("x")]
    signals = raw[signal_cols].to_numpy(dtype=float)
    print("Raw data:", raw.shape)

    feature_rows = []
    skipped = 0
    for i in range(len(raw)):
        n = beat_length(signals[i])
        if n < MIN_LENGTH:
            skipped += 1
            continue
        feats = extract_features(signals[i, :n])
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
    print("\nAverage of each feature by class:")
    print(features.drop(columns=["file", "class_id"]).groupby("label").mean().round(3).to_string())

    out_path = os.path.join(OUT_DIR, "ecg_features.csv")
    features.to_csv(out_path, index=False)
    print("\nSaved ->", out_path)