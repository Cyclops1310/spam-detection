# 📧 Spam Detection (Linear vs Logistic Regression)

This project implements a simple **spam classification** model using two different machine learning algorithms — **Linear Regression** and **Logistic Regression** — to compare their performance in binary classification.

The dataset (`spam_data.csv`) contains features such as email length, number of exclamation marks, etc., with a target label `is_spam` (1 for spam, 0 for not spam).

---

## 🚀 Features
- Data loading and preprocessing using **Pandas**
- Train-test split using **Scikit-learn**
- Model training using:
  - **Linear Regression** (converted to binary output via thresholding)
  - **Logistic Regression** (classification-optimized)
- Accuracy comparison between the two models

---

## 🛠️ Tech Stack
- **Python 3.x**
- **Pandas** – Data handling
- **Scikit-learn** – Model training & evaluation

---

## 📂 Dataset
The dataset `spam_data.csv` should contain:
- Input features (e.g., `email_length`, `num_exclamation`, etc.)
- Target column: `is_spam` (0 = Not Spam, 1 = Spam)

Example:
| email_length | num_exclamation | is_spam |
|--------------|----------------|---------|
| 123          | 3              | 1       |
| 56           | 0              | 0       |

---

## 📜 How to Run
1. Clone the repository:
   ```bash
   git clone https://github.com/Cyclops1310/spam-detection.git
   cd spam-detection
2. Install dependencies:
   ```bash
   pip install pandas scikit-learn
3. Place your dataset (spam_data.csv) in the project folder.
4. Run the script:
python spam_not-spam.py
