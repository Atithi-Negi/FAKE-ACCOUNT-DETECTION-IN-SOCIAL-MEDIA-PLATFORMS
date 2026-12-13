# Final Results

Three hybrid models were trained and tested separately on each platform. **SVM + RNN** had the highest accuracy on both.

## Facebook

| Model | Accuracy | Precision | Recall |
|---|---|---|---|
| **SVM + RNN** | 0.9583 | 0.9231 | 1.0000 |
| RF + RNN | 0.8750 | 1.0000 | 0.7500 |
| RF + NB | 0.9167 | 0.9167 | 0.9167 |

Confusion matrices: [facebook/results.md](facebook/results.md)

## Instagram

| Model | Accuracy | Precision | Recall |
|---|---|---|---|
| **SVM + RNN** | 0.9667 | 0.9375 | 1.0000 |
| RF + RNN | 0.9000 | 0.8750 | 0.9333 |
| RF + NB | 0.9333 | 1.0000 | 0.8667 |

Confusion matrices: [instagram/results.md](instagram/results.md)

"Fake" is the positive class: precision is the share of accounts flagged as fake that were fake, and recall is the share of fake accounts that were caught.

Source: *Fake Account Detection in Social Media Platforms*, final project report (April 2026), Table 15.
