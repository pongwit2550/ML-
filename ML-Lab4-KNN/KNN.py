import pandas as pd
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(BASE_DIR, "results", "ecg_raw.csv")
OUT_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(OUT_DIR, exist_ok=True)

# 1. โหลดและเตรียมข้อมูล
df = pd.read_csv(DATA_FILE).fillna(0)
X = df.loc[:, 'x0':].values
y = df['class_id'].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)


knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)
y_pred = knn.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy:.4f}")
print(classification_report(y_test, y_pred))

# 3 บันทึกไฟล์ CSV

pred_df = pd.DataFrame({
    'actual_class': y_test,
    'predicted_class': y_pred,
    'is_correct': y_test == y_pred
})
pred_df.to_csv(os.path.join(OUT_DIR, "knn_predictions.csv"), index=False)


report_dict = classification_report(y_test, y_pred, output_dict=True)
pd.DataFrame(report_dict).transpose().to_csv(
    os.path.join(OUT_DIR, "knn_classification_report.csv")
)

# 4 สร้างรูปกราฟ Confusion Matrix
plt.figure(figsize=(8, 6))
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title(f'KNN Confusion Matrix (Accuracy: {accuracy:.4f})')
plt.xlabel('Predicted Class')
plt.ylabel('Actual Class')
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "knn_confusion_matrix.png"), dpi=300)
plt.close()
