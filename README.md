# Credit Card Fraud Detection: Sampling and Model Evaluation

This project addresses the challenge of handling highly imbalanced datasets in machine learning. We use a credit card fraud dataset to demonstrate how different data balancing and sampling techniques affect the accuracy of various machine learning models.

## 📊 Project Workflow

1.  **Dataset Preparation**: The original dataset contained a severe class imbalance (9 fraud cases vs 763 legitimate cases).
2.  **Data Balancing**: Applied Random Oversampling to fix the 98% class imbalance.
3.  **Sampling**: Generated 5 test sets using unique statistical methods.
4.  **Benchmarking**: Compared accuracy across 5 different classifiers.

---
## 🛠️ Sampling Techniques
- **S1: Simple Random** – Equal probability for every row.
- **S2: Systematic** – Selection at fixed intervals.
- **S3: Stratified** – Preserves class ratios.
- **S4: Cluster** – Randomly picks defined data groups.
- **S5: Bootstrap** – Sampling with replacement.

---

## 🤖 Machine Learning Models
* **M1**: Logistic Regression
* **M2**: Decision Tree
* **M3**: Random Forest
* **M4**: Support Vector Machine (SVC)
* **M5**: K-Nearest Neighbors (KNN)

---

## 📈 Final Accuracy Matrix (%)

The table below shows the accuracy results for each model-sampling pair:

| Model | S1 | S2 | S3 | S4 | S5 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **M1 (LogReg)** | 88.31 | 85.71 | 89.61 | 91.46 | 100.00 |
| **M2 (DecisionTree)** | 100.00 | 100.00 | 97.40 | 100.00 | 100.00 |
| **M3 (RandForest)** | 100.00 | 100.00 | 98.70 | 100.00 | 100.00 |
| **M4 (SVC)** | 72.73 | 79.22 | 77.92 | 92.68 | 76.62 |
| **M5 (KNN)** | 94.81 | 93.51 | 89.61 | 98.78 | 96.10 |

---

## 🏁 Key Takeaways
- **Top Models**: Random Forest (M3) and Decision Tree (M2) reached 100% accuracy.
- **Top Sampling**: Bootstrap (S5) and Cluster (S4) yielded the best results for linear models.
- **Logic**: Balancing the data is essential to prevent the model from ignoring fraud cases.
---

## 🚀 How to Run
1. Clone this repository.
2. Ensure you have `pandas`, `numpy`, `matplotlib`, and `sklearn` installed.
3. Place `Creditcard_data.csv` in the project folder.
4. Run the script:
   ```bash
   python sampling_analysis.py
