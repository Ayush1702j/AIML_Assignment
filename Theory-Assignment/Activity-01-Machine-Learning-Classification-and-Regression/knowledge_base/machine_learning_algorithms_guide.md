# Machine Learning Algorithms for Clinical Cardiovascular Diagnosis

## 1. Overview of the 7 Classification Algorithms
This project implements, evaluates, and deploys seven foundational machine learning classification paradigms on the benchmark UCI Cleveland Cardiovascular Disease dataset:

### 1.1 Logistic Regression (Linear Model)
- **Mathematical Form:** $P(y=1|\mathbf{x}) = \sigma(\mathbf{w}^T \mathbf{x} + b) = \frac{1}{1 + \exp(-(\mathbf{w}^T \mathbf{x} + b))}$.
- **Loss Function:** Negative Log-Likelihood (Binary Cross-Entropy) with L2 regularization (Ridge penalty):
  $$J(\mathbf{w}, b) = -\frac{1}{N} \sum_{i=1}^N \left[ y_i \ln \hat{y}_i + (1 - y_i) \ln(1 - \hat{y}_i) \right] + \frac{\lambda}{2} \|\mathbf{w}\|_2^2$$
- **Strengths:** Rapid inference (<0.02 ms), fully calibrated posterior probability output, convex optimization guarantee, highly explainable odds ratios.
- **Limitations:** Assumes linear decision boundary in log-odds space; cannot capture complex non-linear feature interactions without explicit polynomial expansion.

### 1.2 Gaussian Naive Bayes (Bayesian Generative Classifier)
- **Mathematical Form:** Applies Bayes' theorem with the class-conditional feature independence assumption:
  $$P(y=c|\mathbf{x}) \propto P(y=c) \prod_{j=1}^d \mathcal{N}(x_j; \mu_{cj}, \sigma_{cj}^2)$$
  where $\mathcal{N}(x; \mu, \sigma^2) = \frac{1}{\sqrt{2\pi\sigma^2}} \exp\left(-\frac{(x - \mu)^2}{2\sigma^2}\right)$.
- **Clinical Observation:** In cardiovascular risk assessment, biological features (e.g., blood pressure, age, cholesterol) are inherently correlated. This violation of the conditional independence assumption causes overly confident posterior probabilities and high False Positive rates (Accuracy: 60.66%, Specificity: 36.36%). However, it maintains high Sensitivity/Recall (89.29%).

### 1.3 K-Nearest Neighbors (KNN - Instance-Based Metric Classifier)
- **Mathematical Form:** Identifies the $k$ training vectors with minimum Euclidean distance:
  $$d(\mathbf{x}, \mathbf{x}_i) = \sqrt{\sum_{j=1}^d (x_j - x_{ij})^2}$$
  The predicted class is determined via majority vote among the $k$ nearest neighbors:
  $$\hat{y} = \mathbb{I}\left( \frac{1}{k} \sum_{i \in \mathcal{N}_k(\mathbf{x})} y_i \ge 0.5 \right)$$
- **Hyperparameter:** $k=7$ was empirically verified via cross-validation to prevent local noise overfitting while capturing local non-linear patient risk clusters.
- **Performance:** Achieved 93.44% Accuracy, 96.43% Recall, and top ROC-AUC of 0.9767 on the holdout test set. Standardized feature scaling is strictly mandatory for KNN.

### 1.4 Decision Tree Classifier (CART - Recursive Binary Partitioning)
- **Mathematical Form:** Recursively partitions the input space into hyper-rectangles by selecting at each node the feature $j$ and split threshold $\theta$ that maximizes the reduction in Gini Impurity:
  $$G = 1 - \sum_{k=0}^1 p_k^2, \quad \Delta G = G_{\text{parent}} - \left( \frac{N_{\text{left}}}{N} G_{\text{left}} + \frac{N_{\text{right}}}{N} G_{\text{right}} \right)$$
- **Characteristics:** Prone to high variance and sensitivity to training sample perturbations. A single shallow CART tree achieved 80.33% accuracy with 9 False Negatives (Recall: 67.86%), demonstrating why ensemble methods are necessary in critical medicine.

### 1.5 Support Vector Machine (SVM - Maximum Margin Hyperplane)
- **Mathematical Form:** Finds the optimal separating hyperplane that maximizes the geometric margin between classes:
  $$\min_{\mathbf{w}, b, \xi} \frac{1}{2} \|\mathbf{w}\|^2 + C \sum_{i=1}^N \xi_i \quad \text{s.t.} \quad y_i (\mathbf{w}^T \phi(\mathbf{x}_i) + b) \ge 1 - \xi_i, \quad \xi_i \ge 0$$
- **RBF Kernel:** $\phi(\mathbf{x}_i)^T \phi(\mathbf{x}_j) = K(\mathbf{x}_i, \mathbf{x}_j) = \exp(-\gamma \|\mathbf{x}_i - \mathbf{x}_j\|^2)$. Maps non-linear clinical feature spaces into infinite-dimensional reproducing kernel Hilbert space (RKHS).
- **Performance:** 93.44% Accuracy, 96.43% Recall, 0.9675 ROC-AUC.

### 1.6 Random Forest Classifier (Bagging Ensemble)
- **Architecture:** An ensemble of $B=150$ de-correlated decision trees constructed via:
  1. Bootstrap Aggregation (bagging): Training each tree on a random sample of size $N$ drawn with replacement.
  2. Random Subspace Selection: At each candidate split, evaluating only a random subset of $m \approx \sqrt{d}$ features.
- **Ensemble Aggregation:** $\hat{P}(y=1|\mathbf{x}) = \frac{1}{B} \sum_{b=1}^B T_b(\mathbf{x})$.
- **Clinical Advantage:** Reduces estimator variance without increasing bias:
  $$\text{Var}(\bar{T}) = \rho \sigma^2 + \frac{1 - \rho}{B} \sigma^2$$
  Tuned Random Forest achieved 93.44% Accuracy, 92.86% Recall, and balanced clinical specificity (93.94%).

### 1.7 Gradient Boosting Classifier (Sequential Boosting Ensemble)
- **Architecture:** Builds an additive ensemble in a forward stagewise manner:
  $$F_m(\mathbf{x}) = F_{m-1}(\mathbf{x}) + \eta \sum_{j=1}^{J_m} \gamma_{jm} \mathbb{I}(\mathbf{x} \in R_{jm})$$
- **Optimization:** Fits each base regression stump to the negative gradient (pseudo-residuals) of the cross-entropy loss function:
  $$r_{im} = -\left[ \frac{\partial L(y_i, F(\mathbf{x}_i))}{\partial F(\mathbf{x}_i)} \right]_{F=F_{m-1}} = y_i - \sigma(F_{m-1}(\mathbf{x}_i))$$
- **Performance:** 88.52% Accuracy, 85.71% Recall, 0.9416 ROC-AUC with shrinkage learning rate $\eta = 0.05$.
