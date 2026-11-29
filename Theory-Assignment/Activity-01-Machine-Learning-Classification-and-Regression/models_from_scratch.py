"""
CardioGuard AI - Pure From-Scratch Machine Learning Algorithms
Implemented in Pure Python + NumPy (Without Scikit-Learn Classifiers)
Author: Ayush | Course: Artificial Intelligence & Machine Learning

Algorithms Implemented from Mathematical First Principles:
1. ScratchLogisticRegression (Sigmoid, Log-Loss, Vectorized Gradient Descent)
2. ScratchKNN (Vectorized Pairwise Euclidean Distance, Majority Voting)
3. ScratchGaussianNB (Bayes' Theorem, Gaussian Likelihood Density, Prior Probabilities)
4. ScratchDecisionTree (Recursive Partitioning, Gini Impurity Gain, CART)
5. ScratchRandomForest (Bootstrap Resampling, Feature Subspace Subsampling, Ensemble Bagging)
6. ScratchSVM (Soft-Margin Hinge Loss, Subgradient Descent, Platt Sigmoid Calibration)
7. ScratchGradientBoosting (Sequential Boosting, Binomial Log-Loss Pseudo-Residuals)
"""

import numpy as np


# ==============================================================================
# 1. LOGISTIC REGRESSION (FROM SCRATCH)
# ==============================================================================
class ScratchLogisticRegression:
    """
    Logistic Regression Classifier from Scratch
    Mathematical formulation:
      P(y=1|X) = sigmoid(X @ w + b) = 1 / (1 + exp(-(X @ w + b)))
      Loss: Binary Cross-Entropy with L2 Tikhonov Regularization
      Gradient: dL/dw = (1/N) * X.T @ (p - y) + (lambda / N) * w
    """
    def __init__(self, learning_rate=0.05, n_iters=1000, l2_reg=0.01, random_state=42):
        self.lr = learning_rate
        self.n_iters = n_iters
        self.l2_reg = l2_reg
        self.random_state = random_state
        self.weights = None
        self.bias = None
        self.loss_history = []

    def _sigmoid(self, z):
        # Clip to prevent overflow in exp
        z = np.clip(z, -30, 30)
        return 1.0 / (1.0 + np.exp(-z))

    def fit(self, X, y):
        np.random.seed(self.random_state)
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        n_samples, n_features = X.shape

        # Xavier / He weight initialization
        self.weights = np.random.randn(n_features) * np.sqrt(2.0 / n_features)
        self.bias = 0.0
        self.loss_history = []

        for _ in range(self.n_iters):
            linear_model = np.dot(X, self.weights) + self.bias
            y_pred = self._sigmoid(linear_model)

            # Compute gradients
            dw = (1.0 / n_samples) * np.dot(X.T, (y_pred - y)) + (self.l2_reg / n_samples) * self.weights
            db = (1.0 / n_samples) * np.sum(y_pred - y)

            # Parameter updates
            self.weights -= self.lr * dw
            self.bias -= self.lr * db

            # Log loss for tracking
            eps = 1e-15
            y_pred_clipped = np.clip(y_pred, eps, 1 - eps)
            loss = -np.mean(y * np.log(y_pred_clipped) + (1 - y) * np.log(1 - y_pred_clipped))
            self.loss_history.append(loss)

        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=np.float64)
        linear_model = np.dot(X, self.weights) + self.bias
        p1 = self._sigmoid(linear_model)
        p0 = 1.0 - p1
        return np.column_stack([p0, p1])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


# ==============================================================================
# 2. K-NEAREST NEIGHBORS (FROM SCRATCH)
# ==============================================================================
class ScratchKNN:
    """
    K-Nearest Neighbors Classifier from Scratch
    Mathematical formulation:
      d(x, z) = sqrt(sum((x - z)^2))  (Euclidean Distance)
      P(y=1|x) = (1/k) * sum(I(y_i == 1)) for i in k-NN(x)
    """
    def __init__(self, k=7):
        self.k = k
        self.X_train = None
        self.y_train = None

    def fit(self, X, y):
        self.X_train = np.asarray(X, dtype=np.float64)
        self.y_train = np.asarray(y, dtype=int)
        return self

    def _compute_distances(self, X):
        # Vectorized pairwise Euclidean distance: ||A - B||^2 = ||A||^2 + ||B||^2 - 2 * A @ B.T
        X = np.asarray(X, dtype=np.float64)
        dot_product = np.dot(X, self.X_train.T)
        x_norm = np.sum(X**2, axis=1, keepdims=True)
        train_norm = np.sum(self.X_train**2, axis=1, keepdims=True).T
        dist_sq = x_norm + train_norm - 2 * dot_product
        return np.sqrt(np.maximum(dist_sq, 0.0))

    def predict_proba(self, X):
        distances = self._compute_distances(X)
        n_queries = X.shape[0]
        probs = np.zeros((n_queries, 2))

        for i in range(n_queries):
            # Find indices of k nearest neighbors
            knn_indices = np.argpartition(distances[i], self.k)[:self.k]
            knn_labels = self.y_train[knn_indices]
            p1 = np.mean(knn_labels == 1)
            probs[i] = [1.0 - p1, p1]

        return probs

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


# ==============================================================================
# 3. GAUSSIAN NAIVE BAYES (FROM SCRATCH)
# ==============================================================================
class ScratchGaussianNB:
    """
    Gaussian Naive Bayes Classifier from Scratch
    Mathematical formulation:
      P(x_j | y=c) = (1 / sqrt(2*pi*sigma^2)) * exp(-(x_j - mu)^2 / (2*sigma^2))
      P(y=c | X) ~ P(y=c) * prod(P(x_j | y=c))
      Log-Posterior: ln P(y=c) + sum_j [ -0.5*ln(2*pi*sigma^2) - (x_j - mu)^2 / (2*sigma^2) ]
    """
    def __init__(self, epsilon=1e-9):
        self.epsilon = epsilon
        self.classes = None
        self.priors = None
        self.means = None
        self.variances = None

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=int)
        self.classes = np.unique(y)
        n_classes = len(self.classes)
        n_features = X.shape[1]

        self.priors = np.zeros(n_classes)
        self.means = np.zeros((n_classes, n_features))
        self.variances = np.zeros((n_classes, n_features))

        for idx, c in enumerate(self.classes):
            X_c = X[y == c]
            self.priors[idx] = X_c.shape[0] / float(X.shape[0])
            self.means[idx, :] = np.mean(X_c, axis=0)
            self.variances[idx, :] = np.var(X_c, axis=0) + self.epsilon

        return self

    def _calculate_log_posterior(self, X):
        X = np.asarray(X, dtype=np.float64)
        n_samples = X.shape[0]
        n_classes = len(self.classes)
        log_posteriors = np.zeros((n_samples, n_classes))

        for idx, c in enumerate(self.classes):
            prior = np.log(self.priors[idx])
            mean = self.means[idx]
            var = self.variances[idx]

            # Vectorized Gaussian log-likelihood
            log_likelihood = -0.5 * np.sum(np.log(2.0 * np.pi * var)) - 0.5 * np.sum(((X - mean) ** 2) / var, axis=1)
            log_posteriors[:, idx] = prior + log_likelihood

        return log_posteriors

    def predict_proba(self, X):
        log_posteriors = self._calculate_log_posterior(X)
        # Softmax for stable probability conversion
        max_logs = np.max(log_posteriors, axis=1, keepdims=True)
        exp_post = np.exp(log_posteriors - max_logs)
        probs = exp_post / np.sum(exp_post, axis=1, keepdims=True)
        return probs

    def predict(self, X):
        return self.classes[np.argmax(self._calculate_log_posterior(X), axis=1)]


# ==============================================================================
# 4. DECISION TREE CLASSIFIER (CART FROM SCRATCH)
# ==============================================================================
class TreeNode:
    def __init__(self, feature=None, threshold=None, left=None, right=None, value=None, proba=None):
        self.feature = feature          # Index of feature to split on
        self.threshold = threshold      # Threshold value for split
        self.left = left                # Left child subtree (X <= threshold)
        self.right = right              # Right child subtree (X > threshold)
        self.value = value              # Predicted class (if leaf node)
        self.proba = proba              # Class probability array [P0, P1]

    def is_leaf(self):
        return self.value is not None


class ScratchDecisionTree:
    """
    Classification and Regression Tree (CART) from Scratch
    Mathematical formulation:
      Gini Impurity: I_G(p) = 1 - sum(p_k^2)
      Best Split: argmax Delta I_G = I_G(parent) - (N_L/N)*I_G(left) - (N_R/N)*I_G(right)
    """
    def __init__(self, max_depth=4, min_samples_split=2, max_features=None, random_state=42):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.random_state = random_state
        self.root = None

    def _gini(self, y):
        if len(y) == 0:
            return 0.0
        p1 = np.mean(y == 1)
        p0 = 1.0 - p1
        return 1.0 - (p0**2 + p1**2)

    def _best_split(self, X, y):
        n_samples, n_features = X.shape
        if n_samples < self.min_samples_split:
            return None, None

        parent_gini = self._gini(y)
        best_gain = -1.0
        best_feat = None
        best_thresh = None

        # Feature subsampling (used by Random Forest)
        feature_indices = np.arange(n_features)
        if self.max_features is not None:
            if self.max_features == 'sqrt':
                n_sub = max(1, int(np.sqrt(n_features)))
            elif isinstance(self.max_features, int):
                n_sub = min(n_features, self.max_features)
            else:
                n_sub = n_features
            feature_indices = np.random.choice(n_features, size=n_sub, replace=False)

        for feat in feature_indices:
            x_col = X[:, feat]
            thresholds = np.unique(x_col)
            # Evaluate midpoint thresholds for speed
            if len(thresholds) > 15:
                thresholds = np.percentile(x_col, np.linspace(5, 95, 12))

            for thresh in thresholds:
                left_mask = x_col <= thresh
                right_mask = ~left_mask

                if np.sum(left_mask) == 0 or np.sum(right_mask) == 0:
                    continue

                n_l, n_r = np.sum(left_mask), np.sum(right_mask)
                gini_l = self._gini(y[left_mask])
                gini_r = self._gini(y[right_mask])
                gain = parent_gini - ((n_l / n_samples) * gini_l + (n_r / n_samples) * gini_r)

                if gain > best_gain:
                    best_gain = gain
                    best_feat = feat
                    best_thresh = thresh

        return best_feat, best_thresh

    def _build_tree(self, X, y, depth=0):
        n_samples = len(y)
        n_labels = len(np.unique(y))
        p1 = np.mean(y == 1) if n_samples > 0 else 0.0
        proba = np.array([1.0 - p1, p1])
        leaf_val = int(p1 >= 0.5)

        # Base termination criteria
        if depth >= self.max_depth or n_labels <= 1 or n_samples < self.min_samples_split:
            return TreeNode(value=leaf_val, proba=proba)

        feat, thresh = self._best_split(X, y)
        if feat is None:
            return TreeNode(value=leaf_val, proba=proba)

        left_mask = X[:, feat] <= thresh
        right_mask = ~left_mask

        left_child = self._build_tree(X[left_mask], y[left_mask], depth + 1)
        right_child = self._build_tree(X[right_mask], y[right_mask], depth + 1)

        return TreeNode(feature=feat, threshold=thresh, left=left_child, right=right_child, proba=proba)

    def fit(self, X, y):
        np.random.seed(self.random_state)
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=int)
        self.root = self._build_tree(X, y, depth=0)
        return self

    def _predict_sample(self, node, x):
        if node.is_leaf():
            return node.proba
        if x[node.feature] <= node.threshold:
            return self._predict_sample(node.left, x)
        return self._predict_sample(node.right, x)

    def predict_proba(self, X):
        X = np.asarray(X, dtype=np.float64)
        return np.array([self._predict_sample(self.root, x) for x in X])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


# ==============================================================================
# 5. RANDOM FOREST CLASSIFIER (BAGGING ENSEMBLE FROM SCRATCH)
# ==============================================================================
class ScratchRandomForest:
    """
    Random Forest Classifier from Scratch
    Mathematical formulation:
      Ensemble Bagging: F(x) = (1/B) * sum_{b=1}^B T_b(x)
      Bootstrap Aggregation: Each tree fitted on N samples drawn with replacement
      Random Subspace: Best split chosen among m = sqrt(d) random features
    """
    def __init__(self, n_estimators=100, max_depth=4, min_samples_split=2, max_features='sqrt', random_state=42):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.random_state = random_state
        self.trees = []
        self.feature_importances_ = None

    def fit(self, X, y):
        np.random.seed(self.random_state)
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=int)
        n_samples, n_features = X.shape

        self.trees = []
        feat_counts = np.zeros(n_features)

        for i in range(self.n_estimators):
            # Bootstrap sampling with replacement
            boot_idx = np.random.choice(n_samples, size=n_samples, replace=True)
            X_boot = X[boot_idx]
            y_boot = y[boot_idx]

            tree = ScratchDecisionTree(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                max_features=self.max_features,
                random_state=self.random_state + i
            )
            tree.fit(X_boot, y_boot)
            self.trees.append(tree)

        # Feature importances based on root and internal split frequencies
        for tree in self.trees:
            def _traverse(node):
                if node is not None and not node.is_leaf():
                    feat_counts[node.feature] += 1
                    _traverse(node.left)
                    _traverse(node.right)
            _traverse(tree.root)

        total_splits = np.sum(feat_counts)
        self.feature_importances_ = feat_counts / (total_splits if total_splits > 0 else 1.0)
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=np.float64)
        # Average posterior probabilities across all bootstrap trees
        all_probs = np.array([tree.predict_proba(X) for tree in self.trees])
        return np.mean(all_probs, axis=0)

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


# ==============================================================================
# 6. SUPPORT VECTOR MACHINE (SOFT-MARGIN SUBGRADIENT FROM SCRATCH)
# ==============================================================================
class ScratchSVM:
    """
    Support Vector Machine Classifier from Scratch (Linear Soft-Margin with Platt Calibration)
    Mathematical formulation:
      Primal Objective: min_w (lambda/2)*||w||^2 + (1/N) * sum max(0, 1 - y_i * (w.T @ x_i + b))
      Subgradient:
        If 1 - y_i*(w.T @ x_i + b) > 0: dw = lambda*w - y_i*x_i,  db = -y_i
        Else:                           dw = lambda*w,            db = 0
    """
    def __init__(self, learning_rate=0.01, lambda_param=0.01, n_iters=1000, random_state=42):
        self.lr = learning_rate
        self.lambda_param = lambda_param
        self.n_iters = n_iters
        self.random_state = random_state
        self.weights = None
        self.bias = None

    def fit(self, X, y):
        np.random.seed(self.random_state)
        X = np.asarray(X, dtype=np.float64)
        # Convert {0, 1} targets to {-1, +1}
        y_signed = np.where(np.asarray(y) <= 0, -1.0, 1.0)
        n_samples, n_features = X.shape

        self.weights = np.zeros(n_features)
        self.bias = 0.0

        for epoch in range(1, self.n_iters + 1):
            lr_t = self.lr / np.sqrt(epoch) # Annealed step size
            for idx, x_i in enumerate(X):
                condition = y_signed[idx] * (np.dot(x_i, self.weights) + self.bias) >= 1.0
                if condition:
                    self.weights -= lr_t * (self.lambda_param * self.weights)
                else:
                    self.weights -= lr_t * (self.lambda_param * self.weights - y_signed[idx] * x_i)
                    self.bias += lr_t * y_signed[idx]

        return self

    def decision_function(self, X):
        X = np.asarray(X, dtype=np.float64)
        return np.dot(X, self.weights) + self.bias

    def predict_proba(self, X):
        # Platt calibration via logistic scaling of margin distance
        scores = self.decision_function(X)
        p1 = 1.0 / (1.0 + np.exp(-np.clip(scores * 2.0, -30, 30)))
        p0 = 1.0 - p1
        return np.column_stack([p0, p1])

    def predict(self, X):
        return (self.decision_function(X) >= 0.0).astype(int)


# ==============================================================================
# 7. GRADIENT BOOSTING CLASSIFIER (FROM SCRATCH)
# ==============================================================================
class ScratchRegressionStump:
    """Shallow Regression Tree fitting pseudo-residuals for Gradient Boosting"""
    def __init__(self, max_depth=3):
        self.max_depth = max_depth
        self.tree = None

    def fit(self, X, residuals, probabilities):
        # Build shallow regression tree minimizing squared error on pseudo-residuals
        self.tree = self._build(X, residuals, probabilities, depth=0)
        return self

    def _build(self, X, r, p, depth):
        n_samples = len(r)
        # Optimal terminal leaf value: sum(residuals) / sum(p * (1 - p))
        denom = np.sum(p * (1.0 - p)) + 1e-10
        gamma = np.sum(r) / denom

        if depth >= self.max_depth or n_samples < 4:
            return TreeNode(value=gamma)

        best_gain = -1.0
        best_feat = None
        best_thresh = None

        parent_var = np.var(r) * n_samples
        n_features = X.shape[1]

        for feat in range(n_features):
            x_col = X[:, feat]
            thresholds = np.percentile(x_col, [20, 40, 60, 80])
            for thresh in thresholds:
                left_mask = x_col <= thresh
                right_mask = ~left_mask

                if np.sum(left_mask) == 0 or np.sum(right_mask) == 0:
                    continue

                var_l = np.var(r[left_mask]) * np.sum(left_mask)
                var_r = np.var(r[right_mask]) * np.sum(right_mask)
                gain = parent_var - (var_l + var_r)

                if gain > best_gain:
                    best_gain = gain
                    best_feat = feat
                    best_thresh = thresh

        if best_feat is None:
            return TreeNode(value=gamma)

        left_mask = X[:, best_feat] <= best_thresh
        right_mask = ~left_mask

        left_node = self._build(X[left_mask], r[left_mask], p[left_mask], depth + 1)
        right_node = self._build(X[right_mask], r[right_mask], p[right_mask], depth + 1)

        return TreeNode(feature=best_feat, threshold=best_thresh, left=left_node, right=right_node)

    def predict(self, X):
        def _predict_sample(node, x):
            if node.is_leaf():
                return node.value
            if x[node.feature] <= node.threshold:
                return _predict_sample(node.left, x)
            return _predict_sample(node.right, x)

        return np.array([_predict_sample(self.tree, x) for x in X])


class ScratchGradientBoosting:
    """
    Gradient Boosting Classifier from Scratch
    Mathematical formulation:
      F_0(x) = ln(p_mean / (1 - p_mean))
      Residuals: r_im = y_i - sigmoid(F_{m-1}(x_i))
      Update: F_m(x) = F_{m-1}(x) + learning_rate * h_m(x)
    """
    def __init__(self, n_estimators=60, learning_rate=0.08, max_depth=3, random_state=42):
        self.n_estimators = n_estimators
        self.lr = learning_rate
        self.max_depth = max_depth
        self.random_state = random_state
        self.base_pred = None
        self.trees = []

    def _sigmoid(self, z):
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))

    def fit(self, X, y):
        np.random.seed(self.random_state)
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        n_samples = len(y)

        # Initialize with prior log-odds
        p_mean = np.clip(np.mean(y), 1e-4, 1 - 1e-4)
        self.base_pred = np.log(p_mean / (1.0 - p_mean))

        F = np.full(n_samples, self.base_pred)
        self.trees = []

        for _ in range(self.n_estimators):
            p = self._sigmoid(F)
            pseudo_residuals = y - p

            stump = ScratchRegressionStump(max_depth=self.max_depth)
            stump.fit(X, pseudo_residuals, p)
            update = stump.predict(X)

            F += self.lr * update
            self.trees.append(stump)

        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=np.float64)
        F = np.full(X.shape[0], self.base_pred)
        for stump in self.trees:
            F += self.lr * stump.predict(X)

        p1 = self._sigmoid(F)
        p0 = 1.0 - p1
        return np.column_stack([p0, p1])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
