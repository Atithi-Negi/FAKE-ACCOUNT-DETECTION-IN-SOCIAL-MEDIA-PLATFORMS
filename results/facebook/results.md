# Facebook Results

Dataset: 120 accounts (60 real, 60 fake), split 80:20 into 96 for training and 24 for testing.
All figures below are for the 24 test accounts.

## Evaluation metrics

| Model | Accuracy | Precision | Recall |
|---|---|---|---|
| **SVM + RNN** | 0.9583 | 0.9231 | 1.0000 |
| RF + RNN | 0.8750 | 1.0000 | 0.7500 |
| RF + NB | 0.9167 | 0.9167 | 0.9167 |

## Confusion matrices

### SVM + RNN

| | Predicted Real | Predicted Fake |
|---|---|---|
| **Actual Real** | 11 (TN) | 1 (FP) |
| **Actual Fake** | 0 (FN) | 12 (TP) |

![SVM + RNN confusion matrix on Facebook](SVM-RNN/confusion_matrix.png)

### RF + RNN

| | Predicted Real | Predicted Fake |
|---|---|---|
| **Actual Real** | 12 (TN) | 0 (FP) |
| **Actual Fake** | 3 (FN) | 9 (TP) |

![RF + RNN confusion matrix on Facebook](RF-RNN/confusion_matrix.png)

### RF + NB

| | Predicted Real | Predicted Fake |
|---|---|---|
| **Actual Real** | 11 (TN) | 1 (FP) |
| **Actual Fake** | 1 (FN) | 11 (TP) |

![RF + NB confusion matrix on Facebook](RF-NB/confusion_matrix.png)

---
Source: *Fake Account Detection in Social Media Platforms*, final project report (April 2026), Tables 6, 9, 12 and 15.
