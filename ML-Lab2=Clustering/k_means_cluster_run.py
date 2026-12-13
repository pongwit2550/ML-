# run_mitbih.py
# รันทั้งโปรเจกต์ ECG ตามลำดับ:
# load_data -> preprocess -> k_mean -> evaluation -> tune -> plot
#
# แต่ละขั้นอ่านไฟล์ที่ขั้นก่อนหน้าบันทึกไว้ใน results/ จึงต้องรันตามลำดับนี้เสมอ

import os
import subprocess
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
steps = ["load_dataset.py", "preprocess.py", "k_means.py",
         "evaluation.py", "tune.py", "plot.py"]

for step in steps:
    print("\n==========", step, "==========")
    # check=True: ถ้าขั้นไหน error จะหยุดทันที ไม่ปล่อยให้ข้อมูลเสียไหลไปขั้นถัดไป
    # cwd=BASE_DIR: ให้ทุกขั้นรันในโฟลเดอร์ของโปรเจกต์ (import evaluation_mitbih ใน tune ต้องการ)
    subprocess.run([sys.executable, os.path.join(BASE_DIR, step)], check=True, cwd=BASE_DIR)

print("\nDone! See results/ (csv) and figures/ (png)")