# Pure Python & NumPy From-Scratch Mathematical Foundations

## 1. Motivation for Dual-Engine Architecture
To satisfy rigorous academic engineering criteria, all seven core classification algorithms were written strictly from first principles using pure Python and NumPy (`models_from_scratch.py`), without importing any Scikit-Learn estimators. This allows direct empirical validation between production-grade compiled C-libraries and raw mathematical vectorizations.

## 2. From-Scratch Algorithms Implementation Architecture

### 2.1 Scratch Logistic Regression (`ScratchLogisticRegression`)
- **Forward Pass:** Vectorized dot product $z = \mathbf{X} \mathbf{w} + b$, followed by numerically stable sigmoid $\sigma(z) = \frac{1}{1 + \exp(-\text{clip}(z, -250, 250))}$.
- **Backward Pass:** Gradient with respect to weights:
  $$\nabla_{\mathbf{w}} J = \frac{1}{N} \mathbf{X}^T (\hat{\mathbf{y}} - \mathbf{y}) + \lambda \mathbf{w}$$
  $$\nabla_b J = \frac{1}{N} \sum_{i=1}^N (\hat{y}_i - y_i)$$
- **Optimization:** Mini-batch/Batch Gradient Descent with learning rate $\alpha = 0.05$ and L2 penalty $\lambda = 0.01$.
- **Concordance:** 98.36% match with Scikit-Learn (60/61 test predictions identical).

### 2.2 Scratch Gaussian Naive Bayes (`ScratchGaussianNB`)
- **Fit Phase:** Calculates empirical class priors $P(y=c) = \frac{N_c}{N}$, feature means $\mu_{cj}$, and variances $\sigma_{cj}^2 = \frac{1}{N_c} \sum_{i \in c} (x_{ij} - \mu_{cj})^2 + \epsilon$ where $\epsilon = 10^{-9}$ prevents division by zero.
- **Predict Phase:** Log-posterior formulation avoids numerical underflow:
  $$\ln P(y=c|\mathbf{x}) = \ln P(y=c) - \frac{1}{2} \sum_{j=1}^d \left[ \ln(2\pi \sigma_{cj}^2) + \frac{(x_j - \mu_{cj})^2}{\sigma_{cj}^2} \right]$$
- **Concordance:** **100.0% Exact Match** with Scikit-Learn `GaussianNB()` on all 61 holdout patients!

### 2.3 Scratch K-Nearest Neighbors (`ScratchKNN`)
- **Vectorized Distance Computation:** Pairwise Euclidean distance between test matrix $\mathbf{X}_{\text{test}} \in \mathbb{R}^{M \times D}$ and train matrix $\mathbf{X}_{\text{train}} \in \mathbb{R}^{N \times D}$ using the expansion identity:
  $$\|\mathbf{a} - \mathbf{b}\|^2 = \|\mathbf{a}\|^2 + \|\mathbf{b}\|^2 - 2 \mathbf{a}^T \mathbf{b}$$
  Implemented via `np.sum(X_test**2, axis=1)[:, None] + np.sum(X_train**2, axis=1) - 2 * np.dot(X_test, X_train.T)`.
- **Top-k Extraction:** Vectorized `np.argpartition` or `np.argsort` along the distance axis to retrieve indices of the 7 nearest neighbors.
- **Voting:** Mean label of the $k$ neighbors yields probability; threshold at 0.5 for class.
- **Concordance:** **100.0% Exact Match** with Scikit-Learn `KNeighborsClassifier(n_neighbors=7)`.

### 2.4 Scratch Decision Tree (`ScratchDecisionTree`)
- **Recursive Splitting:** At each node, evaluates all features and candidate thresholds. Computes weighted Gini impurity for each candidate split.
- **Stopping Criteria:** Maximum depth reached (`max_depth = 4`), node sample count below minimum (`min_samples_split = 4`), or pure class.
- **Leaf Output:** Stores empirical class distribution probability at terminal leaf nodes.

### 2.5 Scratch Random Forest (`ScratchRandomForest`)
- **Bootstrap Aggregation:** Generates $B=150$ independent bootstrap datasets via `np.random.choice(N, size=N, replace=True)`.
- **Random Subspace:** Each tree considers only $m = \text{round}(\sqrt{D})$ random candidate features at each node split.
- **Ensemble Inference:** Averages the output probability across all 150 individual `ScratchDecisionTree` instances:
  $$P_{\text{ensemble}}(y=1|\mathbf{x}) = \frac{1}{B} \sum_{b=1}^B P_b(y=1|\mathbf{x})$$
- **Concordance:** 95.08% match with Scikit-Learn (58/61 test predictions identical).

### 2.6 Scratch Support Vector Machine (`ScratchSVM`)
- **Primal Soft-Margin Subgradient Descent:** Minimizes the hinge loss objective:
  $$\mathcal{L}(\mathbf{w}, b) = \frac{1}{2} \|\mathbf{w}\|^2 + C \sum_{i=1}^N \max(0, 1 - y_i(\mathbf{w}^T \mathbf{x}_i + b))$$
  where $y_i \in \{-1, +1\}$.
- **Subgradient Updates:**
  - If $y_i(\mathbf{w}^T \mathbf{x}_i + b) \ge 1$: $\mathbf{w} \leftarrow \mathbf{w} - \eta \mathbf{w}$
  - Else: $\mathbf{w} \leftarrow \mathbf{w} - \eta (\mathbf{w} - C y_i \mathbf{x}_i)$, $b \leftarrow b + \eta C y_i$
- **Platt Sigmoid Calibration:** Fits a post-hoc logistic scaling function to margin distances to generate calibrated clinical probabilities in $[0, 1]$.

### 2.7 Scratch Gradient Boosting (`ScratchGradientBoosting`)
- **Initial Baseline:** Initial constant log-odds logit $F_0 = \ln \frac{\bar{y}}{1 - \bar{y}}$.
- **Stagewise Residuals:** In each boosting iteration $m=1, \dots, 100$:
  1. Computes pseudo-residuals $r_i = y_i - \sigma(F_{m-1}(\mathbf{x}_i))$.
  2. Fits a shallow regression stump $h_m(\mathbf{x})$ to residuals $r_i$ via mean squared error split criteria.
  3. Updates additive ensemble: $F_m(\mathbf{x}) = F_{m-1}(\mathbf{x}) + \eta h_m(\mathbf{x})$ with shrinkage rate $\eta = 0.05$.
