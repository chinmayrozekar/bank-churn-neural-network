# Bank Churn Prediction — Neural Network Classifier

Neural network models (Keras/TensorFlow) to predict whether a bank customer will churn within 6 months. Trained on 10,000 customer records with a 20.4% churn rate; addresses class imbalance with SMOTE and benchmarks six architecture/optimiser configurations.

## Business Problem
Customer churn reduces recurring revenue and raises acquisition costs. Banks need an early-warning system to identify at-risk customers before they leave, enabling proactive retention campaigns.

## Dataset
- `bank-1.csv` — 10,000 rows × 14 columns
- Target: `Exited` (binary, 20.4% positive — imbalanced)
- Key columns: `CreditScore`, `Geography`, `Gender`, `Age`, `Tenure`, `Balance`, `NumOfProducts`, `HasCrCard`, `IsActiveMember`, `EstimatedSalary`

## Approach
1. EDA — right-skewed age distribution; bimodal balance (36% zero-balance customers); near-uniform tenure; France 50%, Germany 25%, Spain 25%
2. Preprocessing — one-hot encoding for Geography/Gender; StandardScaler; SMOTE to address 80/20 class imbalance
3. Modeling — 6 neural network configurations: SGD vs Adam optimiser × no-SMOTE / SMOTE / SMOTE+Dropout
4. Evaluation — recall prioritised (cost of missing a churner > cost of false positive in a retention campaign)

## Results

| Model | Val Recall | Val Accuracy |
|-------|------------|--------------|
| NN — SGD (no SMOTE) | ~0.5% | 80% |
| NN — Adam (no SMOTE) | 38% | 87% |
| NN — Adam + Dropout (no SMOTE) | 47% | 86% |
| NN — SGD + SMOTE | 73% | 72% |
| **NN — Adam + SMOTE (selected)** | **90%** | **85%** |
| NN — Adam + Dropout + SMOTE | 85% | 83% |

**Selected model:** Adam + SMOTE — best recall (90%) at 85% accuracy and ~85% F1 on the validation set.

## Key Findings
- **SMOTE was critical** — without oversampling, all models predicted class 0 almost exclusively (recall <1% on churners)
- **Adam vs SGD** — Adam converges far faster and more stably; SGD with SMOTE still reaches 73% recall but is slower
- **Churn signals:** older customers, Germany-based accounts, single-product holders, and inactive members show higher churn propensity
- Balance distribution: zero-balance customers (36%) behave differently from non-zero — the bimodal distribution is a meaningful signal

## Recommendations
- Deploy model to flag the top 20% highest-risk customers monthly; route to retention team with personalised incentives
- Use SHAP values to tailor offers (e.g., product cross-sell for single-product churners vs fee waivers for inactive members)
- Monitor prediction drift monthly; retrain when underlying churn rate shifts

## Technologies
Python · Pandas · NumPy · TensorFlow/Keras · Scikit-learn · imbalanced-learn (SMOTE) · Matplotlib · Seaborn

## Code
Notebook: [`Project4_BankChurnPrediction_IntroductionToNeuralNetworks_ChinmayRozekar.ipynb`](Project4_BankChurnPrediction_IntroductionToNeuralNetworks_ChinmayRozekar.ipynb)

---
*Author: Chinmay Rozekar*
