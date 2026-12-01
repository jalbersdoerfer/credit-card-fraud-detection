# Credit Card Fraud Detection

## Project Overview

This project focuses on detecting fraudulent credit card transactions using machine learning. The goal is to build a classification model that can distinguish between legitimate and fraudulent transactions.

The project follows a step-by-step data science workflow, including exploratory data analysis (EDA), data preprocessing, model development, and evaluation.

The initial goal is to establish a reliable baseline model. Further improvements and feature engineering will be explored in subsequent iterations.

For now the complete workflow can be found in the notebook `credit_card_fraud_detection.ipynb` while the `EXPERIMENTS.md` contains the different assumptions, model decisions and results.

## Dataset Overview
The dataset used for this project is a free dataset for educational purposes from the data science community platform Kaggle and is available under this link:\
https://www.kaggle.com/datasets/neharoychoudhury/credit-card-fraud-data 

The dataset contains **14,444 transactions** and 15 columns.

The target variable is `is_fraud`:
- `0` – Legitimate transaction
- `1` – Fraudulent transaction

### Class Distribution

| Transaction Class | Number of Transactions | Percentage |
|---|---:|---:|
| Legitimate | 12,600 | 87.23% |
| Fraudulent | 1,844 | 12.77% |
| **Total** | **14,444** | **100%** |

The dataset is imbalanced, with legitimate transactions accounting for approximately 87% of all observations.

## Exploratory Data Analysis (EDA)

The exploratory data analysis focused on understanding the dataset, identifying potential data quality issues, and investigating relationships between individual features and fraudulent transactions.

### Data Quality

- No missing values were found.
- 63 duplicate rows were identified.
- The dataset contains 14,444 observations and 15 columns.

### Transaction Amount (`amt`)

The transaction amount distribution is strongly right-skewed.

Key statistics:
- Mean: 124.45
- Median: 51.54
- Minimum: 1.00
- Maximum: 3,261.47

The difference between the mean and median indicates the presence of relatively few transactions with very high amounts.

The analysis also showed that fraudulent transactions tend to involve higher amounts than legitimate transactions, suggesting that transaction amount may be a useful predictive feature.

### Geographic Features (`city`, `state`, `lat`, `long`)

The dataset contains 176 unique cities and 13 different states.

The analysis revealed differences in fraud rates between states. Some states showed higher fraud rates than others.

At city level, several cities showed a fraud rate of 100%. However, these observations were based on relatively small numbers of transactions, making the rates less reliable.

The geographical coordinates of purchase locations were also visualized. Most transactions were concentrated in a specific geographical region, with a few outliers.

### Purchase-to-Merchant Distance

The geographical distance between the purchase location and the merchant location was calculated using the Haversine formula.

The resulting distances ranged from approximately 0 to 140 km.

The distributions for fraudulent and legitimate transactions appeared very similar, with no clear visual separation between the two classes.

### City Population (`city_pop`)

The city population feature showed a strongly right-skewed distribution.

Key statistics:
- Mean: 106,551
- Median: 1,645
- Minimum: 46
- Maximum: 2,383,912

The large difference between the mean and median is caused by a small number of cities with very large populations.

The distributions of city population for fraudulent and legitimate transactions appeared very similar, including when visualized using a logarithmic scale.

## Baseline Model

After completing the initial EDA, a first baseline classification model was developed.

To keep the initial model simple and interpretable, only three features were selected:

- `amt`
- `city_pop`
- `state`

The city feature was excluded because of its high cardinality. Other available features, such as merchant, category, job, transaction date, and date of birth, were not included in this initial model.

### Data Preprocessing

The following preprocessing steps were applied:

- Categorical feature (`state`): One-Hot Encoding
- Numerical features (`amt`, `city_pop`): Passed through without scaling
- Unknown categories: Handled using `handle_unknown="ignore"`

A scikit-learn `Pipeline` and `ColumnTransformer` were used to combine preprocessing and model training.

### Train-Test Split

The dataset was split into:

- 80% training data
- 20% test data

The split used `stratify=y` to preserve the original class distribution in both datasets.

A fixed `random_state=42` was used to ensure reproducibility.

### Random Forest Classifier

The first model was a `RandomForestClassifier` with the following configuration:

| Parameter | Value |
|---|---|
| `n_estimators` | 100 |
| `random_state` | 42 |
| `class_weight` | balanced |
| `n_jobs` | -1 |

The `class_weight="balanced"` parameter was used to account for the imbalanced target distribution by assigning greater weight to the minority class.

## Model Evaluation

The model was evaluated on the held-out test dataset containing 2,889 transactions.

### Classification Report

| Metric | Non-Fraud (0) | Fraud (1) |
|---|---:|---:|
| Precision | 0.97 | 0.69 |
| Recall | 0.95 | 0.80 |
| F1-Score | 0.96 | 0.74 |
| Support | 2,520 | 369 |

Additional evaluation metrics:

| Metric | Result |
|---|---:|
| Accuracy | 0.93 |
| Macro F1-Score | 0.85 |
| Weighted F1-Score | 0.93 |
| ROC-AUC | 0.9487 |

### Confusion Matrix

| Actual / Predicted | Non-Fraud | Fraud |
|---|---:|---:|
| Non-Fraud | 2,388 | 132 |
| Fraud | 72 | 297 |

### Evaluation Results

The baseline Random Forest achieved an accuracy of approximately 93% and a ROC-AUC score of 0.9487.

For the fraud class, the model achieved:
- **Precision:** 0.69
- **Recall:** 0.80
- **F1-Score:** 0.74

The model correctly identified 297 out of 369 fraudulent transactions, while missing 72 fraudulent transactions.

Additionally, 132 legitimate transactions were incorrectly classified as fraudulent.

The ROC-AUC score indicates that the model has a strong ability to distinguish between fraudulent and legitimate transactions across different classification thresholds.

Overall, the baseline model provides a promising starting point. However, there is still room for improvement, particularly in balancing fraud detection recall and precision.

## Technologies Used

- Python
- Jupyter Notebook
- pandas
- NumPy
- Matplotlib
- Seaborn
- scikit-learn
- XGBoost (planned for further model development)

## Future Improvements

Potential next steps include:

- Further exploratory data analysis of the remaining features.
- Feature engineering, including transaction time and customer age.
- Experimenting with additional classification algorithms, such as XGBoost.
- Hyperparameter tuning.
- Adjusting the classification threshold to improve fraud detection recall.
- Comparing models using Precision, Recall, F1-Score, ROC-AUC, and the confusion matrix.
- Investigating additional strategies for handling class imbalance.

## Conclusion

The initial exploratory analysis and baseline model demonstrate that transaction amount, city population, and state contain useful information for distinguishing fraudulent from legitimate transactions.

The Random Forest baseline achieved a ROC-AUC score of 0.9487 and detected approximately 80% of fraudulent transactions in the test set.

This provides a solid foundation for further experimentation and model improvement.