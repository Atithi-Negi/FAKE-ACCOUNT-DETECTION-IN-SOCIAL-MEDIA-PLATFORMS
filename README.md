# Fake Account Detection in Social Media Platforms

This project detects fake Instagram and Facebook accounts using hybrid machine learning models. Each model looks at two things: an account's **profile statistics** (followers, posts, bio length and so on) and its **text** (name, bio, captions, comments).

Three hybrid models were trained and compared on each platform. The best one, **SVM + RNN**, reached **95.83%** accuracy on Facebook and **96.67%** on Instagram, and powers the desktop app included here.

## Contents

- [Results](#results)
- [How it works](#how-it-works)
- [The models and why they were chosen](#the-models-and-why-they-were-chosen)
- [Dataset](#dataset)
- [Project structure](#project-structure)
- [Getting started](#getting-started)
- [Limitations](#limitations)
- [Report and publications](#report-and-publications)
- [Authors](#authors)

## Results

Measured on the 20% of accounts held out for testing (24 on Facebook, 30 on Instagram).

| Model | Platform | Accuracy | Precision | Recall |
|---|---|---|---|---|
| **SVM + RNN** | Facebook | **0.9583** | 0.9231 | 1.0000 |
| | Instagram | **0.9667** | 0.9375 | 1.0000 |
| RF + RNN | Facebook | 0.8750 | 1.0000 | 0.7500 |
| | Instagram | 0.9000 | 0.8750 | 0.9333 |
| RF + NB | Facebook | 0.9167 | 0.9167 | 0.9167 |
| | Instagram | 0.9333 | 1.0000 | 0.8667 |

SVM + RNN had the highest accuracy on both platforms. It also caught every fake account in both test sets, wrongly flagging one real account on each.

| Facebook | Instagram |
|---|---|
| ![SVM + RNN confusion matrix on Facebook](results/facebook/SVM-RNN/confusion_matrix.png) | ![SVM + RNN confusion matrix on Instagram](results/instagram/SVM-RNN/confusion_matrix.png) |

Confusion matrices for all models: [Facebook](results/facebook/results.md) · [Instagram](results/instagram/results.md)

## How it works

A fake account can have believable numbers but suspicious text, or the other way round. Each hybrid model therefore uses one classifier for the numbers and another for the text, then combines their scores.

```mermaid
flowchart TD
    A[Account data] --> B[Profile statistics]
    A --> C[Text]
    B --> D[Standard scaling]
    C --> E[Tokenising and padding, or TF-IDF]
    D --> F[SVM or Random Forest]
    E --> G[Bi-LSTM RNN or Naive Bayes]
    F -- 40% --> H[Weighted score]
    G -- 60% --> H
    H --> I{Score at least 0.5?}
    I -- Yes --> J[Fake]
    I -- No --> K[Real]
```

```
final score = 0.4 × P(fake | statistics) + 0.6 × P(fake | text)
```

- **Verdict:** a score of 0.5 or higher means fake.
- **Confidence:** `score × 100` for a fake verdict, `(1 − score) × 100` for a real one.
- **Why 60% for text:** fake accounts often give themselves away through repetitive, promotional or unnatural writing, so the text was given more influence.

## The models and why they were chosen

Each hybrid pairs one **statistics model** (SVM or Balanced Random Forest) with one **text model** (RNN or Naive Bayes). The two are trained separately on the same accounts, and each outputs a probability that the account is fake.

| Hybrid | Statistics model (40%) | Text model (60%) |
|---|---|---|
| **SVM + RNN** | Support Vector Machine | Bidirectional LSTM |
| **RF + RNN** | Balanced Random Forest | Bidirectional LSTM |
| **RF + NB** | Balanced Random Forest | Multinomial Naive Bayes |

### Statistics models

Features such as follower count and digit ratio have very different ranges, so they are all standardised (mean 0, standard deviation 1) first. This matters most for the SVM, where large numbers would otherwise dominate.

#### Support Vector Machine (SVM)

**How it works.** An SVM treats each account as a point in space, with one dimension per feature. It looks for the boundary that separates real from fake accounts with the widest possible margin. The accounts closest to that boundary, called support vectors, decide where it goes. The RBF kernel compares accounts by how similar they are, which lets the boundary curve instead of being a straight line.

**Why it was chosen.** Single numbers rarely prove that an account is fake; combinations do. Following 2,000 people is normal for a popular account, but suspicious for one with 10 followers and no posts. An RBF SVM can learn such non-linear patterns and suits small datasets like this one.

| Setting | Value | Meaning |
|---|---|---|
| `kernel` | `rbf` | Allows curved boundaries |
| `C` | `1.0` | Balances a wide margin against training mistakes |
| `gamma` | `scale` | Sets how far each account's influence reaches, based on the data |
| `probability` | `True` | Outputs a probability, which the weighted score needs |

#### Balanced Random Forest (RF)

**How it works.** A random forest trains many decision trees, each on a random sample of accounts and considering random subsets of features. Each tree asks a series of questions, such as "are there fewer than 50 followers?", and the forest averages their answers. The *balanced* version draws equal numbers of real and fake accounts for every tree.

**Why it was chosen.** Averaging many different trees is more stable than relying on one, and trees handle mixed yes/no and numeric features well. Balanced sampling stops the model from favouring the larger class. The full dataset here is already balanced, so this is mainly a safeguard.

| Setting | Value | Meaning |
|---|---|---|
| `n_estimators` | `100` | Number of trees |
| `max_depth` | `20` | Longest chain of questions in a tree |
| `min_samples_split` | `5` | Samples needed to split a group further |
| `min_samples_leaf` | `2` | Fewest samples allowed in a final group |
| `sampling_strategy`, `replacement` | `auto`, `True` | Balanced sampling, with repeats allowed |

### Text models

An account's text fields are joined into one piece of text before being passed to the text model.

#### Recurrent Neural Network (bidirectional LSTM)

**How it works.** An RNN reads text one word at a time and remembers what came before. This project uses LSTM (Long Short-Term Memory) layers, which learn what to keep and what to forget, so earlier words are not lost as easily. *Bidirectional* means the text is read both forwards and backwards, giving each word context from both sides.

Text is turned into numbers using a vocabulary of up to 5,000 words, with a special token for unknown words. Each account's text is then padded or cut to 100 tokens and passed through these layers:

| Layer | Purpose |
|---|---|
| Embedding (128) | Turns each word into a vector of 128 learned values |
| Bi-LSTM (64 units per direction) | Reads the text and outputs context for every word |
| Dropout (0.3) | Randomly switches off values during training to reduce overfitting |
| Bi-LSTM (32 units per direction) | Condenses the sequence into one summary |
| Dropout (0.3) | Reduces overfitting |
| Dense (32, ReLU) | Combines the learned patterns |
| Dropout (0.2) | Reduces overfitting |
| Dense (1, sigmoid) | Outputs the probability that the account is fake |

**Training.** Adam optimiser, binary cross-entropy loss, batch size 32 and up to 20 epochs. Training stops early if validation loss does not improve for 5 epochs, and the best weights are kept.

**Why it was chosen.** Word order and context carry meaning: "follow me" and "follow for free followers" share a word but suggest different intentions. An LSTM can learn from the way something is written, not only from which words appear.

#### Multinomial Naive Bayes (NB)

**How it works.** Naive Bayes learns how strongly each word is linked to real and fake accounts, then combines that evidence for a new account. It is "naive" because it treats words as independent of each other.

Text is first converted to TF-IDF scores, which give more weight to words that are frequent in one account but uncommon across the others.

| Setting | Value | Meaning |
|---|---|---|
| `ngram_range` | `(1, 2)` | Uses single words and word pairs |
| `max_features` | `5000` | Keeps at most 5,000 terms |
| `min_df`, `max_df` | `2`, `0.95` | Ignores terms found in only one account or in over 95% of them |
| `sublinear_tf` | `True` | Reduces the effect of a word repeated many times |
| `alpha` | `1.0` | Smoothing, so an unseen word does not force a probability to zero |

**Why it was chosen.** It is fast, needs little data and works well on repetitive, spam-like language. It also shows whether a simple text model can compete with a neural network. Its main weakness is that it sees little word order beyond word pairs.

### The three hybrids compared

#### 1. SVM + RNN (best model)

Combines the SVM's flexible boundary on the numbers with the RNN's use of context in the text. It had the highest accuracy on both platforms (95.83% on Facebook, 96.67% on Instagram) and missed no fake accounts in either test set. This is why it was chosen for the app.

#### 2. RF + RNN

Keeps the same RNN design but replaces the SVM with a Balanced Random Forest, to compare the two ways of reading the statistics. It had the lowest accuracy on both platforms (87.50% and 90.00%). On Facebook it never flagged a real account, but missed 3 of the 12 fake ones.

#### 3. RF + NB

Replaces the RNN with Naive Bayes, making it the lightest of the three. It came second on both platforms (91.67% and 93.33%). On Instagram it never flagged a real account, but missed 2 of the 15 fake ones.

| Hybrid | Strength | Trade-off |
|---|---|---|
| **SVM + RNN** | Best accuracy, and caught every fake account | Slower to train and load; wrongly flagged one real account per platform |
| **RF + RNN** | No false alarms on Facebook | Missed the most fake accounts on Facebook |
| **RF + NB** | Simple and fast, with no neural network | Makes little use of word order; missed some fake accounts on both platforms |

### Differences between platforms

The model designs are the same on both platforms, but each platform has its own trained models because the available features differ. Facebook also has two account types: personal accounts have friends and privacy settings, while pages have followers and a category. RF + NB handles this with a separate forest for each type and one shared Naive Bayes model. The other two hybrids use a single statistics model for both.

## Dataset

The data was collected and labelled by hand, with equal numbers of real and fake accounts.

> **The dataset is not included in this repository** because it contains sensitive information about real accounts. To request access, please contact the owner, [Atithi Negi](https://github.com/Atithi-Negi).

| Platform | Real | Fake | Total | Train / test |
|---|---|---|---|---|
| Facebook | 60 | 60 | 120 | 96 / 24 |
| Instagram | 75 | 75 | 150 | 120 / 30 |

For the RNN-based models, 10% of the training portion is set aside for validation.

| | Facebook | Instagram |
|---|---|---|
| **Statistics** (`.csv`) | Profile and cover picture, name length, digit ratio in name, bio length, external URL, privacy, account type, friends, followers, following, friend list visibility, category, workplace, education | Profile picture, digit ratio in username and full name, full name length, name equals username, bio length, external URL, privacy, posts, followers, following |
| **Text** (`.json`) | Full name, bio, work, education, categories, captions, comments | Username, full name, bio, captions, comments |

Labels: `0` = real, `1` = fake. `data/facebook/CSV.csv` also contains 30 rows without labels, which are not used for training or testing.

## Project structure

```
├── app/
│   ├── fake-account-detector.py    Desktop app
│   └── models/                     Trained SVM + RNN models used by the app
├── data/                           Not included, contact the owner
│   ├── facebook/                   CSV.csv, NLP.json
│   └── instagram/                  train_csv.csv, train_nlp.json
├── training/
│   ├── facebook/                   SVM-RNN, RF-RNN, RF-NB
│   └── instagram/                  SVM-RNN, RF-RNN, RF-NB
│       └── <model>/                Training script and saved_models/
├── results/                        Metrics and confusion matrices
└── FAKE ACCOUNT DETECTION IN SOCIAL MEDIA PLATFORMS.pdf    Project report
```

## Getting started

You need Python 3 (tested with 3.12). The app is designed for Windows.

**1. Install the dependencies**

```bash
pip install numpy pandas scikit-learn imbalanced-learn tensorflow matplotlib
```

The saved models were created with scikit-learn 1.7.0. Newer versions may show a version warning when loading them.

**2. Run the app**

```bash
python app/fake-account-detector.py
```

Choose a platform, enter the account's details and select **Analyse Account** to get a verdict with a confidence score. The first analysis takes longer while the models load.

**3. Retrain a model (optional)**

This needs the dataset, which is [available from the owner](#dataset). Place the files in `data/` as shown in the project structure, then run a training script:

```bash
python training/instagram/SVM-RNN/INSTA_SVM-RNN.py
```

> **Warning:** training overwrites the files in that model's `saved_models/` folder. RNN results can also vary slightly between runs, so retrained models may not match the results above exactly.

## Limitations

- **Small test sets.** With 24 and 30 test accounts, a single prediction changes accuracy by about 3 to 4 percentage points. The results are promising, but need confirming on more data.
- **Manual entry.** The app does not fetch profiles; all details are typed in.
- **Facebook form.** The app's Facebook form does not ask for every statistic the model was trained on (such as profile picture, name length and bio length). Missing values are treated as 0, so app predictions for Facebook may be less reliable than the results above.
- **Instagram name feature.** In the current `train_csv.csv`, the digit ratio for the full name has the same values as the one for the username, so it adds no extra information.

A verdict is an estimate, not proof that an account is fake.

**Future work:** larger and more varied datasets, more platforms, real-time detection, and image analysis to spot AI-generated or deepfake media.

## Report and publications

**Project report:** [Fake Account Detection in Social Media Platforms (PDF)](FAKE%20ACCOUNT%20DETECTION%20IN%20SOCIAL%20MEDIA%20PLATFORMS.pdf)

**Papers:**

1. A. Negi, B. Sharma and S. Kumar, "Evaluating Machine Learning Strategies For The Detection Of Fake Profiles: A Survey," EmergIN 2025, IEEE. [IEEE Xplore](https://ieeexplore.ieee.org/document/11450680)
2. A. Negi, B. Sharma and S. Kumar, "A Hybrid SVM-BiLSTM Approach for Detecting Fake Profiles on Instagram and Facebook," ICRAME 2026. Accepted and presented. https://www.routledge.com/Recent-Advances-in-Multidisciplinary-Engineering/Yadav-Shivam-Bhasker/p/book/9781041462071

## Authors

- **Atithi Negi**
- **Bhoomi Sharma**

Supervised by **Dr. Shubham Kumar**, Associate Professor.

B.Tech final year project, Department of Computer Science & Engineering, Sharda University, Greater Noida (2026).
