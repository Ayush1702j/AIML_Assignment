# Implementation and Performance Evaluation with Comparative Analysis of Machine Learning Models for Selected Real-Time Applications

[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-v1.5+-orange.svg)](https://scikit-learn.org/)
[![Pure NumPy](https://img.shields.io/badge/From--Scratch-Pure%20NumPy-brightgreen.svg)](https://numpy.org/)
[![Streamlit CDSS](https://img.shields.io/badge/Deployment-Streamlit%20CDSS-red.svg)](https://streamlit.io/)
[![Top Accuracy](https://img.shields.io/badge/Top%20Accuracy-93.44%25-brightgreen.svg)]()
[![Top ROC-AUC](https://img.shields.io/badge/Top%20ROC--AUC-0.9767-success.svg)]()
[![RAG Assistant](https://img.shields.io/badge/RAG%20AI-Clinical%20Chatbot-blue.svg)]()
[![Prediction Concordance](https://img.shields.io/badge/Concordance-Up%20to%20100%25-blueviolet.svg)]()

---

## 📌 1. Executive Summary & Problem Formulation

### 1.1 Selected Real-Time Application Domain: Clinical Decision Support System (CDSS)
Cardiovascular diseases (CVDs), particularly **Coronary Artery Disease (CAD)**, remain the single largest cause of mortality globally, accounting for approximately 17.9 million deaths annually according to the World Health Organization (WHO). Traditional gold-standard diagnostic pathways (such as invasive coronary catheterization/angiography) are costly, resource-intensive, and carry procedural morbidity risks.

In critical acute care and outpatient cardiology clinics, physicians require **real-time, non-invasive risk stratification** to rapidly triage patients presenting with chest pain and non-specific cardiac symptoms. This project implements, benchmarks, and deploys **7 foundational Machine Learning classification algorithms** inside an interactive, sub-millisecond Clinical Decision Support System (CDSS).

### 1.2 Dual Implementation Paradigm: Production Scikit-Learn vs. Pure NumPy From-Scratch
To ensure rigorous academic and empirical mastery, every single one of the 7 core algorithms is implemented in two distinct paradigms:
1. **Scikit-Learn Production Library:** Industrial-strength implementations with hyperparameter optimization via 5-Fold Stratified Cross-Validation (`GridSearchCV`).
2. **From-Scratch Mathematical Implementation (`models_from_scratch.py`):** Coded from fundamental mathematical first principles using only Python and pure NumPy (no scikit-learn classifiers allowed), featuring vectorized matrix operations, gradient descent optimizers, and tree recursion.

### 1.3 Mathematical Formulation
The clinical diagnostic task is formulated as a supervised binary classification problem:
$$\mathcal{D} = \{(\mathbf{x}_i, y_i)\}_{i=1}^{N}, \quad \mathbf{x}_i \in \mathbb{R}^{d}, \quad y_i \in \{0, 1\}$$
* **Input Vector $\mathbf{x}_i$:** $d$-dimensional representation of physiological predictors (hemodynamics, electrocardiography, cardiac enzymes, and fluoroscopy imaging).
* **Target Label $y_i$:** Ground truth clinical diagnosis:
  * $y_i = 0$: Clinically Healthy ($<50\%$ coronary luminal diameter narrowing).
  * $y_i = 1$: Presence of CAD ($\ge 50\%$ vessel stenosis in at least one major coronary artery).
* **Objective:** Learn an optimal parameterized decision hypothesis $f_\theta: \mathcal{X} \rightarrow [0, 1]$ that maximizes clinical sensitivity (**Recall**) to minimize life-threatening False Negatives while maintaining high discriminatory power (**ROC-AUC**).

---

## 🗄️ 2. Dataset Description & Clinical Features

The study utilizes the benchmark **UCI Cleveland Cardiovascular Disease Database** comprising 303 patient records with 14 clinical attributes.

| Attribute | Name / Description | Type | Metric Unit / Clinical Significance |
|:---|:---|:---|:---|
| `age` | Patient Age | Continuous | Years (Range: 29 – 77) |
| `sex` | Biological Sex | Categorical | Binary: 1 = Male; 0 = Female |
| `cp` | Chest Pain Type | Categorical | 1: Typical Angina, 2: Atypical Angina, 3: Non-Anginal Discomfort, 4: Asymptomatic |
| `trestbps` | Resting Blood Pressure | Continuous | mmHg on hospital admission (Systolic) |
| `chol` | Serum Cholesterol | Continuous | mg/dl circulating serum cholesterol |
| `fbs` | Fasting Blood Sugar | Categorical | Binary: 1 if $> 120\text{ mg/dl}$; 0 otherwise |
| `restecg` | Resting Electrocardiography | Categorical | 0: Normal, 1: ST-T wave abnormality, 2: Left Ventricular Hypertrophy |
| `thalach` | Maximum Exercise Heart Rate | Continuous | Beats per minute achieved during treadmill exercise |
| `exang` | Exercise-Induced Angina | Categorical | Binary: 1 = Yes; 0 = No |
| `oldpeak` | ST Depression Induced by Exercise | Continuous | mm relative to resting baseline on ECG |
| `slope` | Slope of Peak Exercise ST Segment | Categorical | 1: Upsloping, 2: Flat, 3: Downsloping |
| `ca` | Fluoroscopy Major Vessels Colored | Discrete | Count (0 – 3) of coronary vessels visible under fluoroscopy |
| `thal` | Thallium Scintigraphy Perfusion | Categorical | 3.0: Normal; 6.0: Fixed Defect (infarct); 7.0: Reversible Defect (ischemia) |
| `num` | Clinical Diagnosis (Target) | Binary | 0 = Healthy (<50% stenosis); 1 = CAD (≥50% stenosis) |

### Leakage-Free Preprocessing Pipeline:
* **Stratified Split:** 80% Training ($N=242$), 20% Holdout Testing ($N=61$), maintaining exact class balance (54.5% Healthy / 45.5% CAD).
* **StandardScaler:** $\mu$ and $\sigma$ fitted strictly on the training partition and transformed onto test data to prevent data leakage.
* **One-Hot Categorical Encoding:** Applied to nominal variables (`cp`, `restecg`, `slope`, `thal`).

---

## 🔬 3. The 7 Machine Learning Algorithms

| # | Algorithm | Algorithmic Family | Key Mathematical Formula / Core Principle | Scikit-Learn Class | Pure Scratch Class (`models_from_scratch.py`) |
|:---:|:---|:---|:---|:---|:---|
| **1** | **Logistic Regression** | Probabilistic Linear Model | $P(y=1|\mathbf{x}) = \frac{1}{1 + e^{-(\mathbf{w}^T \mathbf{x} + b)}}$ with L2 Penalty | `LogisticRegression(penalty='l2')` | `ScratchLogisticRegression` |
| **2** | **Gaussian Naive Bayes** | Bayesian Generative Model | $P(y=c|\mathbf{x}) \propto P(y=c) \prod_{j=1}^d \frac{1}{\sqrt{2\pi\sigma_{cj}^2}} e^{-\frac{(x_j - \mu_{cj})^2}{2\sigma_{cj}^2}}$ | `GaussianNB()` | `ScratchGaussianNB` |
| **3** | **K-Nearest Neighbors (KNN)** | Non-Parametric Distance-Based | $d(\mathbf{x}_i, \mathbf{x}_j) = \sqrt{\sum_{k=1}^d (x_{ik} - x_{jk})^2}$, $k=7$ Majority Vote | `KNeighborsClassifier(n_neighbors=7)` | `ScratchKNN` |
| **4** | **Decision Tree (CART)** | Tree-Based Partitioning | Recursive binary split maximizing $\Delta \text{Gini} = G_{\text{parent}} - \sum \frac{N_v}{N} G_v$ | `DecisionTreeClassifier(max_depth=4)` | `ScratchDecisionTree` |
| **5** | **Support Vector Machine (SVM)** | Maximum-Margin Kernel Classifier | Primal Soft-Margin: $\min_{\mathbf{w}, b} \frac{1}{2}\|\mathbf{w}\|^2 + C \sum \max(0, 1 - y_i(\mathbf{w}^T \mathbf{x}_i + b))$ | `SVC(kernel='rbf', probability=True)` | `ScratchSVM` |
| **6** | **Random Forest (Allocated)** | Bootstrap Aggregated Ensemble | $H(\mathbf{x}) = \frac{1}{B} \sum_{b=1}^B h_b(\mathbf{x})$, 150 bagged trees with $\sqrt{d}$ feature subspace | `RandomForestClassifier(n_estimators=150)` | `ScratchRandomForest` |
| **7** | **Gradient Boosting** | Additive Stagewise Boosting | $F_m(\mathbf{x}) = F_{m-1}(\mathbf{x}) + \eta \sum_{j} \gamma_{jm} I(\mathbf{x} \in R_{jm})$, pseudo-residuals | `GradientBoostingClassifier(n_estimators=100)` | `ScratchGradientBoosting` |

---

## 📊 4. Head-to-Head Comparative Benchmark (Sklearn vs. From-Scratch)

Both implementations were evaluated on the exact same holdout test partition ($N=61$ patients). The empirical results demonstrate exceptional alignment, with **100% prediction concordance** for Naive Bayes and KNN, and up to **98.4% concordance** for Logistic Regression!

| Machine Learning Algorithm | Sklearn Accuracy | Scratch Accuracy | Acc Delta | Sklearn Recall | Scratch Recall | Sklearn ROC-AUC | Prediction Concordance | Matched Patients |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Gaussian Naive Bayes** | 60.66% | 60.66% | 0.00% | 89.29% | 89.29% | 0.8474 | **100.00%** | **61 / 61** |
| **K-Nearest Neighbors ($k=7$)** | **93.44%** | **93.44%** | 0.00% | **96.43%** | **96.43%** | **0.9767** | **100.00%** | **61 / 61** |
| **Logistic Regression (L2)** | 85.25% | 86.89% | +1.64% | 89.29% | 89.29% | 0.9567 | **98.36%** | **60 / 61** |
| **Random Forest (Allocated)** | **93.44%** | **91.80%** | -1.64% | 92.86% | **96.43%** | **0.9665** | **95.08%** | **58 / 61** |
| **Gradient Boosting** | 88.52% | 85.25% | -3.28% | 89.29% | 85.71% | 0.9307 | **93.44%** | **57 / 61** |
| **Support Vector Machine (SVM)** | **93.44%** | 85.25% | -8.19% | **96.43%** | 89.29% | **0.9675** | **91.80%** | **56 / 61** |
| **Decision Tree (CART)** | 80.33% | 78.69% | -1.64% | 67.86% | 78.57% | 0.8923 | **88.52%** | **54 / 61** |

### Visual Benchmark Comparison:
![Sklearn vs Scratch Comparison](figures/11_scratch_vs_sklearn_comparison.png)

---

## 📈 5. Comprehensive Clinical & Statistical Visualizations

| Figure | Description | Purpose |
|:---:|:---|:---|
| ![EDA Distributions](figures/1_eda_distributions.png) | Clinical feature histograms stratified by CAD diagnosis | Identifies multimodal biometric separations |
| ![Correlation Heatmap](figures/2_correlation_heatmap.png) | Pearson correlation matrix with significance markers | Pinpoints multicollinearity and feature interactions |
| ![Outlier Boxplots](figures/3_outlier_boxplots.png) | Interquartile range (IQR) boxplots across physiological continuous metrics | Guides robust clinical thresholding |
| ![Categorical Patterns](figures/4_categorical_risk_patterns.png) | Relative risk and odds ratios for categorical predictors | Highlights high-risk clinical presentations |
| ![Bivariate Scatter](figures/5_bivariate_scatter.png) | Bivariate scatter distributions with KDE density contours | Exposes non-linear clinical boundaries |
| ![Confusion Matrices](figures/6_confusion_matrices.png) | Confusion matrices comparing True Positives vs. False Negatives | Clinical risk validation (minimizing False Negatives) |
| ![ROC Curves](figures/7_roc_curves.png) | Receiver Operating Characteristic curves with AUC scores | Measures discriminatory power across decision thresholds |
| ![Feature Importances](figures/8_feature_importances.png) | Random Forest Mean Decrease in Impurity (Gini Importances) | Ranks the most influential clinical biomarkers |
| ![Model Comparison Bar](figures/9_model_comparison_bar.png) | Grouped bar chart comparing Accuracy, Precision, Recall, and F1 | Comprehensive multi-metric benchmark |
| ![Family Heatmap](figures/10_algorithm_family_heatmap.png) | Heatmap of performance across model families | Direct algorithmic archetype comparison |
| ![Dual Engine Benchmark](figures/11_scratch_vs_sklearn_comparison.png) | Side-by-side Sklearn vs. From-Scratch Accuracy & Concordance | Empirical proof of from-scratch mathematical validity |

---

## 🚀 6. Interactive Clinical Decision Support System (`app.py`)

The project includes an enterprise-grade **Streamlit Web Application** featuring an interactive **Dual Execution Engine Toggle**:

```
Interactive CDSS Dashboard Architecture:
├── 🩺 Tab 1: Patient Risk Assessment & Diagnostic Triage
│   ├── ⚙️ Dual Execution Engine Toggle (Scikit-Learn vs. Pure NumPy From-Scratch)
│   ├── 🧠 Dynamic Selector across all 7 Machine Learning algorithms
│   └── ⚡ Sub-millisecond clinical inference & ACC/AHA biomarker alert badges
├── 📊 Tab 2: Biomarker Analysis & Radar Deviation
│   └── Multi-dimensional radar visualizing patient vitals against clinical norms
├── 🔬 Tab 3: Multi-Algorithm Benchmark & Head-to-Head Concordance
│   ├── Real-time comparative metrics across all 7 algorithms
│   └── Side-by-side Scikit-Learn vs. From-Scratch verification chart
├── 💬 Tab 4: Clinical CardioAI Assistant (RAG Chatbot)
│   ├── 📚 Context-grounded retrieval over 16 indexed ACC/AHA guideline chunks
│   ├── ⚡ Sublinear TF-IDF + Cosine Similarity Vector Metric Engine
│   ├── 👤 Patient Context Ingestion (evaluates active vitals against evidence)
│   └── ⚡ Dual Synthesis Mode: Built-in local offline engine + optional Gemini 2.5 Flash
└── 🛡️ Tab 5: Enterprise Systems Architecture & Ethical AI Governance
    └── HIPAA de-identification, demographic parity audit, and HITL safeguards
```

### How to Run Locally:
```powershell
# 1. Clone the repository
git clone https://github.com/Ayush1702j/AIML_Mini_Project.git
cd AIML_Mini_Project

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch Streamlit Application
streamlit run app.py
```

### Running in VS Code:
1. Open VS Code in the project folder.
2. Select your Python 3.12 interpreter (`Ctrl+Shift+P` -> `Python: Select Interpreter`).
3. Open a terminal and run `streamlit run app.py`.
4. Open `heart_disease_practical_exam.ipynb` to run the interactive Jupyter Notebook.

---

## 📁 7. Repository Directory Structure

```
.
├── README.md                                  # Complete Academic Lab & Activity Report
├── models_from_scratch.py                     # All 7 ML Algorithms from scratch in pure NumPy
├── benchmark_scratch_vs_sklearn.py            # Head-to-Head empirical benchmark & verification script
├── scratch_vs_sklearn_benchmark.csv           # Detailed concordance & metric benchmark results
├── app.py                                     # Dual-Engine Production Streamlit CDSS
├── heart_disease_practical_exam.ipynb         # Complete Jupyter Notebook (Sklearn + Scratch)
├── train_and_evaluate.py                      # Standalone pipeline training and evaluating all models
├── heart_disease_uci.csv                      # Clean authentic UCI Cleveland Dataset
├── all_models.joblib                          # Serialized Scikit-Learn models
├── scratch_models.joblib                      # Serialized pure-NumPy from-scratch models
├── scaler.joblib                              # Fitted StandardScaler
├── requirements.txt                           # Python project dependencies
└── figures/                                   # 11 Publication-quality high-res figures
    ├── 1_eda_distributions.png
    ├── 2_correlation_heatmap.png
    ├── 3_outlier_boxplots.png
    ├── 4_categorical_risk_patterns.png
    ├── 5_bivariate_scatter.png
    ├── 6_confusion_matrices.png
    ├── 7_roc_curves.png
    ├── 8_feature_importances.png
    ├── 9_model_comparison_bar.png
    ├── 10_algorithm_family_heatmap.png
    └── 11_scratch_vs_sklearn_comparison.png
```

---

## 🏆 8. Key Findings & Academic Conclusions

1. **Mathematical Concordance:** The pure NumPy implementations of **Naive Bayes** and **KNN ($k=7$)** achieved **100.0% prediction concordance** with Scikit-Learn on the test dataset ($N=61$), proving the mathematical exactness of our vectorizations.
2. **Clinical Sensitivity:** In cardiology risk assessment, **Recall (Sensitivity)** is paramount to avoid fatal False Negatives. Both **KNN** and **SVM** from Scikit-Learn achieved **96.43% Recall**, while the **Scratch Random Forest** achieved **96.43% Recall**, successfully detecting 27 out of 28 cardiac patients.
3. **Dual-Engine Pedagogical Value:** By building both the official scikit-learn pipeline and pure-NumPy mathematical models from scratch, this project proves deep comprehension of loss functions, optimization surfaces, decision boundary geometries, and ensemble voting dynamics.
