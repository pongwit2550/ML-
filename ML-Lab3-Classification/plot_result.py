import os
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix

os.makedirs('result_plot', exist_ok=True)

# 1. โหลดผลลัพธ์จากไฟล์ CSV
pred_df = pd.read_csv('result_csv/dt_predictions.csv')
report_df = pd.read_csv('result_csv/dt_class_report.csv', index_col=0)

# 2. กราฟ Confusion Matrix
cm = confusion_matrix(pred_df['Actual_Class'], pred_df['Predicted_Class'])
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title('Confusion Matrix - Decision Tree')
plt.xlabel('Predicted Class')
plt.ylabel('Actual Class')
plt.tight_layout()
plt.savefig('result_plot/dt_confusion_matrix.png', dpi=300)
plt.close()

# 3. กราฟแท่งเปรียบเทียบ Precision, Recall, F1-Score รายคลาส
class_metrics = report_df.iloc[:-3, :3]  # ตัดแถว accuracy, macro avg, weighted avg ออก
class_metrics.plot(kind='bar', figsize=(10, 6))
plt.title('Classification Metrics by Class')
plt.xlabel('Class')
plt.ylabel('Score')
plt.ylim(0, 1.05)
plt.xticks(rotation=0)
plt.legend(loc='lower right')
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.savefig('result_plot/dt_class_metrics.png', dpi=300)
plt.close()
