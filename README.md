# Credit Card Fraud Detection: Sampling and Model Evaluation

This project addresses the challenge of handling highly imbalanced datasets in machine learning. We use a credit card fraud dataset to demonstrate how different data balancing and sampling techniques affect the accuracy of various machine learning models.

## 📊 Project Workflow

1.  **Dataset Preparation**: The original dataset contained a severe class imbalance (9 fraud cases vs 763 legitimate cases).
2.  **Data Balancing**: Applied **Random Oversampling** to create a balanced population of 1,526 total records (763 per class).
3.  **Sampling**: Extracted 5 unique samples using distinct statistical methods.
4.  **Benchmarking**: Evaluated 5 different Machine Learning models across all samples to find the best combination.

---

## 🛠️ Sampling Techniques
We implemented the following techniques to extract test samples from the balanced data:

* **S1 (Simple Random Sampling)**: Random selection where every row has an equal probability of being chosen.
* **S2 (Systematic Sampling)**: Selection at a fixed periodic interval (every $n^{th}$ row).
* **S3 (Stratified Sampling)**: Selection that maintains the percentage of each class from the population.
* **S4 (Cluster Sampling)**: Dividing the population into clusters and selecting entire clusters randomly.
* **S5 (Bootstrap Sampling)**: Sampling with replacement, allowing rows to be picked more than once.



---

## 🤖 Machine Learning Models
The following models were used for evaluation:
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

## 🏁 Key Findings
* **Best Performers**: The Tree-based models (**Random Forest** and **Decision Tree**) achieved nearly perfect accuracy across almost all sampling methods.
* **Optimal Sampling**: **Bootstrap Sampling (S5)** and **Cluster Sampling (S4)** provided the best results for linear and distance-based models like Logistic Regression and KNN.
* **Imbalance Handling**: Balancing the data was critical; without it, models would have failed to detect the minority fraud class despite high overall accuracy.

---

## 🚀 How to Run
1. Clone this repository.
2. Ensure you have `pandas`, `numpy`, `matplotlib`, and `sklearn` installed.
3. Place `Creditcard_data.csv` in the project folder.
4. Run the script:
   ```bash
   python sampling_analysis.py
