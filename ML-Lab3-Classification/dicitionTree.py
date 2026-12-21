import os
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report
from sklearn.tree import DecisionTreeClassifier

# สร้างโฟลเดอร์ result_csv หากยังไม่มี
os.makedirs('result_csv', exist_ok=True)

# 1. โหลดข้อมูล
train_df = pd.read_csv('Dataset/mitbih_train.csv', header=None)
test_df = pd.read_csv('Dataset/mitbih_test.csv', header=None)


X_train = train_df.iloc[:, :-1]
y_train = train_df.iloc[:, -1]

X_test = test_df.iloc[:, :-1]
y_test = test_df.iloc[:, -1]

# 2. สร้างและฝึกสอนโมเดล
model = DecisionTreeClassifier(criterion='gini', max_depth=10, random_state=42)
model.fit(X_train, y_train)

# 3. ทำนายผล
y_pred = model.predict(X_test)

# 4. บันทึกผลการทำนายรายแถว (ค่าจริง vs ค่าทำนาย) เป็น .csv
predictions_df = pd.DataFrame(
    {'Actual_Class': y_test.astype(int), 'Predicted_Class': y_pred.astype(int)}
)
predictions_df.to_csv('result_csv/dt_predictions.csv', index=False)

# 5. บันทึกตารางสรุปผลประเมิน (Classification Report) เป็น .csv
report_dict = classification_report(y_test, y_pred, output_dict=True)
report_df = pd.DataFrame(report_dict).transpose()
report_df.to_csv('result_csv/dt_class_report.csv', index=True)

# 6. บันทึกค่า Accuracy รวมเป็น .csv
metrics_df = pd.DataFrame(
    {'Model': ['DecisionTree'], 'Accuracy': [accuracy_score(y_test, y_pred)]}
)
metrics_df.to_csv('result_csv/dt_test_metrics.csv', index=False)
