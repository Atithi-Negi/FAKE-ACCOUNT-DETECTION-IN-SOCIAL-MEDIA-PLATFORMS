# Instagram Results

Dataset: 150 accounts (75 real, 75 fake), split 80:20 into 120 for training and 30 for testing.
All figures below are for the 30 test accounts.

## Evaluation metrics

| Model | Accuracy | Precision | Recall |
|---|---|---|---|
| **SVM + RNN** | 0.9667 | 0.9375 | 1.0000 |
| RF + RNN | 0.9000 | 0.8750 | 0.9333 |
| RF + NB | 0.9333 | 1.0000 | 0.8667 |

## Confusion matrices

### SVM + RNN

| | Predicted Real | Predicted Fake |
|---|---|---|
| **Actual Real** | 14 (TN) | 1 (FP) |
| **Actual Fake** | 0 (FN) | 15 (TP) |

![SVM + RNN confusion matrix on Instagram](SVM-RNN/confusion_matrix.png)

### RF + RNN

| | Predicted Real | Predicted Fake |
|---|---|---|
| **Actual Real** | 13 (TN) | 2 (FP) |
| **Actual Fake** | 1 (FN) | 14 (TP) |

![RF + RNN confusion matrix on Instagram](RF-RNN/confusion_matrix.png)

### RF + NB

| | Predicted Real | Predicted Fake |
|---|---|---|
| **Actual Real** | 15 (TN) | 0 (FP) |
| **Actual Fake** | 2 (FN) | 13 (TP) |

![RF + NB confusion matrix on Instagram](RF-NB/confusion_matrix.png)

---
Source: *Fake Account Detection in Social Media Platforms*, final project report (April 2026), Tables 7, 10, 13 and 15.
