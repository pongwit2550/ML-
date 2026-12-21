# ML-03-Classification: Heartbeat (ECG) Classification

A Python project that uses a **Decision Tree** to classify one ECG heartbeat into 5 types (N, S, V, F, Q). It includes data loading, visualization, preprocessing, model training, parameter tuning and testing. Results are saved as .csv files and graphs.

## Dataset and Experiment Setup
| Setting | Value |
|---|---|
| Dataset | MIT-BIH Arrhythmia heartbeat dataset (Kaggle: "ECG Heartbeat Categorization Dataset") |
| Train file | `mitbih_train.csv` 87,554 beats; Test file `mitbih_test.csv` 21,892 beats (given split, not re-split) |
| Features | 187 values per row = the amplitude of one heartbeat, sampled every 8 ms (125 Hz), already scaled 0-1 |
| Missing values | 0 (checked), duplicates: 0 |
| Preprocessing | check missing values only. No scaling needed (a Decision Tree only compares "value < threshold") |
| Class label (last column) | 0 = N Normal, 1 = S Supraventricular, 2 = V Ventricular, 3 = F Fusion, 4 = Q Unknown |
| Class balance (train) | N 82.8% · Q 7.3% · V 6.6% · S 2.5% · F 0.7% (very unbalanced) |
| Algorithm | DecisionTreeClassifier, random_state=42 |
| Models | Baseline (default parameters) and Tuned (GridSearchCV) |
| Tuning | GridSearchCV, 3-fold stratified CV, 12 parameter sets, scoring = **macro F1** |
| Metrics | Accuracy, Precision, Recall, F1 (macro), confusion matrix |

Why macro F1 for tuning? If a model said "Normal" for every beat it would already get 83% accuracy. Macro F1 gives every class the same weight, so rare classes (S, F) count as much as N.

## Project Structure
```
ML-03-Classification/
├── run_proj.py          # Runs the whole project
├── common.py            # Paths + small helpers shared by all steps
├── load_data.py         # Step 1: csv -> result_csv/01_data_summary.csv
├── plot_data.py         # Step 2: EDA graphs -> result_plot/02_*.png
├── preprocess.py        # Step 3: check + clean -> data_/clean_data.npz, result_csv/03_*.csv
├── decision_tree.py     # Step 4: baseline tree -> result_csv/04_*.csv, model/dt_base.pkl
├── fine_tune.py         # Step 5: GridSearchCV -> result_csv/05_*.csv, result_plot/05_*.png, model/dt_best.pkl
├── dt_test.py           # Step 6: test + compare -> result_csv/06_*.csv, result_plot/06_*.png
├── requirements.txt
├── data_/               # Raw data: mitbih_train.csv, mitbih_test.csv
├── result_csv/  result_plot/  model/
```
Each file can run alone. If a file needs output from an earlier step, it runs that step first.

## Classification Performance (test set)
| Model | Accuracy | Precision | Recall | F1 (macro) | Depth | Leaves |
|---|---|---|---|---|---|---|
| Decision Tree, baseline | 0.953 | 0.792 | 0.796 | 0.794 | 61 | 2,279 |
| Decision Tree, tuned | 0.961 | 0.856 | 0.781 | 0.815 | 20 | 1,214 |

| Class (tuned) | Precision | Recall | F1 |
|---|---|---|---|
| N | 0.972 | 0.987 | 0.979 |
| S | 0.783 | 0.603 | 0.681 |
| V | 0.899 | 0.852 | 0.874 |
| F | 0.674 | 0.537 | 0.598 |
| Q | 0.954 | 0.928 | 0.941 |

**Summary:** the tuned tree reaches 96.1% accuracy and macro F1 0.815 (baseline 0.794), with a tree about half the size. The baseline overfits (train accuracy 1.000, test 0.953). The hardest classes are the rare ones: S (F1 0.68) and F (F1 0.60). About a third of S and F beats are predicted as Normal.

Graphs: `06_confusion_matrix_tuned.png`, `05_best_feature_importance.png`, `05_depth_curve.png`, `06_compare_models.png`.

## Fine-Tuning Decision Tree Parameters
| Parameter | Values tested | Effect (CV macro F1) |
|---|---|---|
| max_depth | 5, 10, 15, 20 | Biggest effect: depth 5 = 0.61, 10 = 0.75, 15 = 0.80, 20 = 0.81 |
| min_samples_leaf | 1, 5, 20 | Small effect: 20 is worse (0.79 vs 0.81 at depth 20) |

Best parameters: `max_depth=20, min_samples_leaf=1` (CV macro F1 = 0.810).

Note: the best depth is the largest value in the grid, so a deeper tree might score slightly higher. Depth 20 was the limit because every fit takes a long time on 87k rows with 187 features. The gap between train F1 (0.95) and CV F1 (0.81) also shows the tree still overfits.

## Installation
```
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```
Put the two csv files in `data_/` (they are not in this repository because of their size), then:
```
.\.venv\Scripts\python.exe run_proj.py
```
Tuning (step 5) is the slow part (about 4 minutes on one CPU core).

## Summary
A Decision Tree classifies ECG heartbeats with 96.1% accuracy after tuning, but accuracy is misleading because 83% of beats are Normal. Macro F1 (0.815) shows the real picture: Normal, Ventricular and Unknown beats are found well, while the rare Supraventricular and Fusion beats are often missed. Ideas to improve: `class_weight="balanced"`, a larger depth grid, or ensemble models such as Random Forest.
