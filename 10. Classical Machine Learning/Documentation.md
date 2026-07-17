# 10. Classical Machine Learning

Classical Machine Learning refers to the fundamental algorithms that defined the field before the widespread adoption of Deep Learning. These algorithms are exceptionally efficient, highly interpretable, and remain the industry standard for **structured, tabular data**.

This module covers the three main branches of Classical ML: Supervised Learning (Regression & Classification), Ensembles (Tree-based models), and Unsupervised Learning (Clustering), followed by Model Evaluation and Pipelines.

---

## 10.1 Supervised Learning: Regression

Regression models predict a continuous numerical value based on input features.

### Linear Regression

Linear Regression finds the "line of best fit" by minimizing the Mean Squared Error (MSE). Implements Batch Gradient Descent to solve for weights $w$.

```cpp
public void linear_regression_fit(Matrix X, Vector y, Vector w, float lr, int iterations) {
    int m = X.rows;
    float m_float = cast<float>(m);

    for (int iter = 0; iter < iterations; iter = iter + 1) {
        // predictions = X * w
        Vector preds = X.multiply_vector(w);

        // errors = predictions - y
        Vector errors = new Vector(m);
        for (int i = 0; i < m; i = i + 1) {
            errors.data[i] = preds.data[i] - y.data[i];
        }

        // gradients = X^T * errors
        Matrix X_T = X.transpose();
        Vector gradients = X_T.multiply_vector(errors);

        // w = w - lr * (gradients / m)
        for (int j = 0; j < w.size; j = j + 1) {
            float grad_avg = gradients.data[j] / m_float;
            w.data[j] = w.data[j] - (lr * grad_avg);
        }
    }
}
```

### Polynomial Regression

Extends linear models to fit non-linear curves by creating polynomial features ($x, x^2, x^3$). Maps a 1D feature into a multi-degree polynomial matrix.

```cpp
public Matrix expand_polynomial_features(Matrix X, int degree) {
    int m = X.rows;
    Matrix X_poly = new Matrix(m, degree + 1);

    for (int i = 0; i < m; i = i + 1) {
        float x_val = X.get(i, 0);
        float current_pow = 1.0;
        for (int d = 0; d <= degree; d = d + 1) {
            X_poly.set(i, d, current_pow);
            current_pow = current_pow * x_val;
        }
    }
    return X_poly;
}
```

---

## 10.2 Supervised Learning: Classification

### Logistic Regression

Logistic Regression uses the **Sigmoid function** to map linear outputs to a probability between 0 and 1.

```cpp
public float logistic_sigmoid(float z) {
    return 1.0 / (1.0 + exp(-z));
}

public void logistic_regression_fit(Matrix X, Vector y, Vector w, float lr, int iterations) {
    int m = X.rows;
    float m_float = cast<float>(m);

    for (int iter = 0; iter < iterations; iter = iter + 1) {
        Vector z = X.multiply_vector(w);
        Vector errors = new Vector(m);

        for (int i = 0; i < m; i = i + 1) {
            float pred = logistic_sigmoid(z.data[i]);
            errors.data[i] = pred - y.data[i];
        }

        Matrix X_T = X.transpose();
        Vector gradients = X_T.multiply_vector(errors);

        for (int j = 0; j < w.size; j = j + 1) {
            w.data[j] = w.data[j] - (lr * (gradients.data[j] / m_float));
        }
    }
}
```

### k-Nearest Neighbors (KNN)

KNN classifies data points based on the majority class of their $k$ nearest neighbors in the feature space.

```cpp
public float euclidean_dist(Matrix X, int row_idx, Vector point) {
    float dist_sq = 0.0;
    for (int i = 0; i < point.size; i = i + 1) {
        float diff = X.get(row_idx, i) - point.data[i];
        dist_sq = dist_sq + (diff * diff);
    }
    return sqrt(dist_sq);
}

// Predicts the class for a single point using K-Nearest Neighbors
public float knn_predict(Matrix X_train, Vector y_train, Vector query_point, int k) {
    int m = X_train.rows;
    Vector distances = new Vector(m);
    Vector labels = new Vector(m);

    for (int i = 0; i < m; i = i + 1) {
        distances.data[i] = euclidean_dist(X_train, i, query_point);
        labels.data[i] = y_train.data[i];
    }

    // Selection Sort based on distances
    for (int i = 0; i < m - 1; i = i + 1) {
        for (int j = i + 1; j < m; j = j + 1) {
            if (distances.data[j] < distances.data[i]) {
                // Swap distances
                float temp_d = distances.data[i];
                distances.data[i] = distances.data[j];
                distances.data[j] = temp_d;
                // Swap labels
                float temp_l = labels.data[i];
                labels.data[i] = labels.data[j];
                labels.data[j] = temp_l;
            }
        }
    }

    // Majority Vote for top K
    float sum_votes = 0.0;
    for (int i = 0; i < k; i = i + 1) {
        sum_votes = sum_votes + labels.data[i];
    }
    float avg = sum_votes / cast<float>(k);
    if (avg >= 0.5) return 1.0;
    return 0.0;
}
```

### Naive Bayes

Calculates the posterior probability of a class based on prior probabilities and likelihoods, assuming feature independence.

```cpp
public float calculate_gaussian_prob(float x, float mean, float variance) {
    float eps = 1e-6;
    if (variance < eps) variance = eps;
    float exponent = exp(-((x - mean) * (x - mean)) / (2.0 * variance));
    return (1.0 / sqrt(2.0 * PI * variance)) * exponent;
}
```

---

## 10.3 Tree-Based Models & Ensembles

### Decision Trees

Trees split data based on feature thresholds to maximize information gain.

```cpp
public void find_best_split(Matrix X, Vector y, Vector result_params) {
    float best_gini = 999.0;
    float best_feature = -1.0;
    float best_threshold = -1.0;
    int m = X.rows;
    int n = X.cols;

    for (int j = 0; j < n; j = j + 1) {
        for (int i = 0; i < m; i = i + 1) {
            float threshold = X.get(i, j);

            // Calculate Gini for this split
            float left_c0 = 0.0; float left_c1 = 0.0;
            float right_c0 = 0.0; float right_c1 = 0.0;

            for (int k = 0; k < m; k = k + 1) {
                if (X.get(k, j) <= threshold) {
                    if (y.data[k] == 0.0) left_c0 = left_c0 + 1.0; else left_c1 = left_c1 + 1.0;
                } else {
                    if (y.data[k] == 0.0) right_c0 = right_c0 + 1.0; else right_c1 = right_c1 + 1.0;
                }
            }

            float left_total = left_c0 + left_c1;
            float right_total = right_c0 + right_c1;

            float gini_left = 0.0;
            if (left_total > 0.0) {
                float p0 = left_c0 / left_total; float p1 = left_c1 / left_total;
                gini_left = 1.0 - (p0 * p0) - (p1 * p1);
            }

            float gini_right = 0.0;
            if (right_total > 0.0) {
                float p0 = right_c0 / right_total; float p1 = right_c1 / right_total;
                gini_right = 1.0 - (p0 * p0) - (p1 * p1);
            }

            float weight_left = left_total / cast<float>(m);
            float weight_right = right_total / cast<float>(m);
            float current_gini = (weight_left * gini_left) + (weight_right * gini_right);

            if (current_gini < best_gini) {
                best_gini = current_gini;
                best_feature = cast<float>(j);
                best_threshold = threshold;
            }
        }
    }
    result_params.data[0] = best_feature;
    result_params.data[1] = best_threshold;
    result_params.data[2] = best_gini;
}
```

### Random Forests (Bagging)

Random Forests reduce variance by averaging the predictions of hundreds of trees trained on bootstrapped data.

```cpp
public float random_forest_predict(Vector tree_preds) {
    float votes_for_1 = 0.0;
    for (int i = 0; i < tree_preds.size; i = i + 1) {
        votes_for_1 = votes_for_1 + tree_preds.data[i];
    }

    float avg = votes_for_1 / cast<float>(tree_preds.size);
    if (avg >= 0.5) return 1.0;
    return 0.0;
}
```

### Boosting (AdaBoost & Gradient Boosting)

Boosting algorithms train models sequentially, where each new model corrects the errors of the previous ones.

```cpp
public float adaboost_update(Vector y_true, Vector y_pred, Vector sample_weights) {
    float error = 0.0;
    int m = y_true.size;

    // 1. Calculate Weighted Error
    for (int i = 0; i < m; i = i + 1) {
        if (y_true.data[i] != y_pred.data[i]) {
            error = error + sample_weights.data[i];
        }
    }

    float eps = 1e-10;
    if (error < eps) error = eps;
    if (error > 1.0 - eps) error = 1.0 - eps;

    // 2. Calculate Alpha (Amount of Say)
    float alpha = 0.5 * log((1.0 - error) / error);

    // 3. Update Weights
    float weight_sum = 0.0;
    for (int i = 0; i < m; i = i + 1) {
        float multiplier = (y_true.data[i] == y_pred.data[i]) ? exp(-alpha) : exp(alpha);
        sample_weights.data[i] = sample_weights.data[i] * multiplier;
        weight_sum = weight_sum + sample_weights.data[i];
    }

    // 4. Normalize Weights
    for (int i = 0; i < m; i = i + 1) {
        sample_weights.data[i] = sample_weights.data[i] / weight_sum;
    }

    return alpha;
}
```

```cpp
// Computes pseudo-residuals for MSE loss (which is just the difference)
public void compute_pseudo_residuals(Vector y_true, Vector current_preds, Vector residuals) {
    for (int i = 0; i < y_true.size; i = i + 1) {
        // Derivative of 0.5 * (y - pred)^2 is (y - pred)
        residuals.data[i] = y_true.data[i] - current_preds.data[i];
    }
}

// Applies learning rate shrinkage to the new tree's predictions
public void apply_shrinkage(Vector current_preds, Vector new_tree_preds, float learning_rate) {
    for (int i = 0; i < current_preds.size; i = i + 1) {
        current_preds.data[i] = current_preds.data[i] + (learning_rate * new_tree_preds.data[i]);
    }
}
```

```cpp
// XGBoost calculates Similarity Scores based on First (G) and Second (H) order gradients
public float calculate_xgboost_split_gain(float G_left, float H_left,
                                          float G_right, float H_right,
                                          float lambda, float gamma) {
    float G_total = G_left + G_right;
    float H_total = H_left + H_right;

    float score_left = (G_left * G_left) / (H_left + lambda);
    float score_right = (G_right * G_right) / (H_right + lambda);
    float score_root = (G_total * G_total) / (H_total + lambda);

    float gain = 0.5 * (score_left + score_right - score_root) - gamma;
    return gain;
}
```

---

## 10.4 Unsupervised Learning: Clustering

### k-Means Clustering

Partitions data into $k$ clusters by iteratively assigning points to the nearest centroid.

```cpp
float dist_sq(Matrix X, int row, Matrix C, int c_row) {
    float sum = 0.0;
    for (int i = 0; i < X.cols; i = i + 1) {
        float diff = X.get(row, i) - C.get(c_row, i);
        sum = sum + (diff * diff);
    }
    return sum;
}

// Single Lloyd's Algorithm Iteration
public void kmeans_step(Matrix X, Matrix Centroids, Vector assignments) {
    int m = X.rows;
    int k = Centroids.rows;
    int dims = X.cols;

    // 1. Assign to nearest centroid
    for (int i = 0; i < m; i = i + 1) {
        float min_dist = 999999.0;
        int best_k = 0;
        for (int c = 0; c < k; c = c + 1) {
            float d = dist_sq(X, i, Centroids, c);
            if (d < min_dist) { min_dist = d; best_k = c; }
        }
        assignments.data[i] = cast<float>(best_k);
    }

    // 2. Update centroids
    Vector counts = new Vector(k);
    for(int i=0; i<k; i=i+1) { counts.data[i] = 0.0; }
    for(int r=0; r<k; r=r+1) { for(int c=0; c<dims; c=c+1) Centroids.set(r, c, 0.0); }

    for (int i = 0; i < m; i = i + 1) {
        int c_idx = cast<int>(assignments.data[i]);
        counts.data[c_idx] = counts.data[c_idx] + 1.0;
        for (int d = 0; d < dims; d = d + 1) {
            Centroids.set(c_idx, d, Centroids.get(c_idx, d) + X.get(i, d));
        }
    }

    for (int c = 0; c < k; c = c + 1) {
        if (counts.data[c] > 0.0) {
            for (int d = 0; d < dims; d = d + 1) {
                Centroids.set(c, d, Centroids.get(c, d) / counts.data[c]);
            }
        }
    }
}
```

```cpp
int my_seed = 123;
float r_unif() { my_seed = ((1103515245 * my_seed) + 12345) & 2147483647; return cast<float>(my_seed) / 2147483647.0; }

// Calculates probability distribution proportional to D(x)^2
public int select_next_centroid(Matrix X, Vector min_dist_sq) {
    float total_dist = 0.0;
    for (int i = 0; i < min_dist_sq.size; i = i + 1) {
        total_dist = total_dist + min_dist_sq.data[i];
    }

    float r = r_unif() * total_dist;
    float cumulative = 0.0;
    for (int i = 0; i < min_dist_sq.size; i = i + 1) {
        cumulative = cumulative + min_dist_sq.data[i];
        if (cumulative >= r) return i;
    }
    return min_dist_sq.size - 1;
}

```

### Hierarchical Clustering

Constructs a tree (dendrogram) of clusters. Calculates distance matrices to merge the closest clusters.

```cpp
// Finds the two closest clusters to merge (Single Linkage representation)
public void find_closest_clusters(Matrix distances, Vector result) {
    float min_dist = 999999.0;
    int best_i = -1;
    int best_j = -1;

    int n = distances.rows;
    for (int i = 0; i < n; i = i + 1) {
        for (int j = i + 1; j < n; j = j + 1) {
            float d = distances.get(i, j);
            if (d < min_dist) {
                min_dist = d;
                best_i = i;
                best_j = j;
            }
        }
    }

    result.data[0] = cast<float>(best_i);
    result.data[1] = cast<float>(best_j);
    result.data[2] = min_dist;
}
```

### DBSCAN

Density-based clustering that separates high-density clusters from noise. Uses an epsilon-neighborhood `region_query` to cluster points based on local density.

```cpp
float dist_euclidean(Matrix X, int a, int b) {
    float sum = 0.0;
    for (int i = 0; i < X.cols; i = i + 1) {
        float diff = X.get(a, i) - X.get(b, i);
        sum = sum + (diff * diff);
    }
    return sqrt(sum);
}

// Queries neighbors within epsilon distance
public int region_query(Matrix X, int point_idx, float eps, Vector neighbors) {
    int count = 0;
    for (int i = 0; i < X.rows; i = i + 1) {
        if (dist_euclidean(X, point_idx, i) <= eps) {
            neighbors.data[count] = cast<float>(i);
            count = count + 1;
        }
    }
    return count;
}
```

---

## 10.5 Recommendation Systems

### Collaborative Filtering

1. **Cosine Similarity** The primary metric to find similarity between users or items.

```cpp
public float cosine_similarity(Vector a, Vector b) {
    float dot_prod = a.dot(b);
    float mag_a = a.magnitude();
    float mag_b = b.magnitude();
    if (mag_a == 0.0 || mag_b == 0.0) return 0.0;
    return dot_prod / (mag_a * mag_b);
}
```

2. **User-Based Filtering** Predicts ratings based on the weighted average of similar users.

```cpp
public float predict_rating(Vector other_user_ratings, Vector user_similarities) {
    float weighted_sum = 0.0;
    float sum_sim = 0.0;

    for (int i = 0; i < other_user_ratings.size; i = i + 1) {
        float r = other_user_ratings.data[i];
        if (r > 0.0) { // Assuming 0.0 means unrated
            float sim = user_similarities.data[i];
            weighted_sum = weighted_sum + (r * sim);
            sum_sim = sum_sim + sim;
        }
    }

    if (sum_sim == 0.0) return 0.0;
    return weighted_sum / sum_sim;
}
```

3. **Matrix Factorization** Decomposes a ratings matrix into latent user and item factors using SGD.

```cpp
// SGD for Collaborative Filtering: R ≈ P * Q^T
public void matrix_factorization_step(Matrix R, Matrix P, Matrix Q, float lr) {
    for (int i = 0; i < R.rows; i = i + 1) {
        for (int j = 0; j < R.cols; j = j + 1) {
            float r_ij = R.get(i, j);
            if (r_ij > 0.0) { // Only train on known ratings
                // Dot product of P[i] and Q[j]
                float p_dot_q = 0.0;
                for (int k = 0; k < P.cols; k = k + 1) {
                    p_dot_q = p_dot_q + (P.get(i, k) * Q.get(j, k));
                }

                float err = r_ij - p_dot_q;

                // Update Latent Features
                for (int k = 0; k < P.cols; k = k + 1) {
                    float p_ik = P.get(i, k);
                    float q_jk = Q.get(j, k);
                    P.set(i, k, p_ik + (lr * err * q_jk));
                    Q.set(j, k, q_jk + (lr * err * p_ik));
                }
            }
        }
    }
}

// Helper to calculate the predicted rating for a specific user and item
public float predict_rating(Matrix P, Matrix Q, int user_idx, int item_idx) {
    float prediction = 0.0;
    for (int k = 0; k < P.cols; k = k + 1) {
        prediction = prediction + (P.get(user_idx, k) * Q.get(item_idx, k));
    }
    return prediction;
}
```

---

## 10.6 Model Evaluation & Pipelines

### Metrics

**Confusion Matrix:** Calculates TP, FP, FN, TN.

```cpp
public void compute_confusion_matrix(Vector y_true, Vector y_pred, Vector counts) {
    float tp = 0.0; float fp = 0.0; float fn = 0.0; float tn = 0.0;

    for (int i = 0; i < y_true.size; i = i + 1) {
        float t = y_true.data[i];
        float p = y_pred.data[i];

        if (t == 1.0 && p == 1.0) tp = tp + 1.0;
        if (t == 0.0 && p == 1.0) fp = fp + 1.0;
        if (t == 1.0 && p == 0.0) fn = fn + 1.0;
        if (t == 0.0 && p == 0.0) tn = tn + 1.0;
    }

    counts.data[0] = tp; counts.data[1] = fp;
    counts.data[2] = fn; counts.data[3] = tn;
}
```

**Precision/Recall/F1:** Aggregates confusion matrix metrics into performance scores.

```cpp
public float compute_precision(Vector conf_matrix) {
    float tp = conf_matrix.data[0];
    float fp = conf_matrix.data[1];
    if (tp + fp == 0.0) return 0.0;
    return tp / (tp + fp);
}

public float compute_recall(Vector conf_matrix) {
    float tp = conf_matrix.data[0];
    float fn = conf_matrix.data[2];
    if (tp + fn == 0.0) return 0.0;
    return tp / (tp + fn);
}

public float compute_f1(float precision, float recall) {
    if (precision + recall == 0.0) return 0.0;
    return 2.0 * ((precision * recall) / (precision + recall));
}
```

**ROC/AUC:** Measures classification threshold performance.

```cpp
public float compute_auc(Vector y_true_sorted) {
    float auc = 0.0;
    float sum_pos = 0.0;
    float sum_neg = 0.0;

    for (int i = 0; i < y_true_sorted.size; i = i + 1) {
        if (y_true_sorted.data[i] == 1.0) {
            sum_pos = sum_pos + 1.0;
        } else {
            sum_neg = sum_neg + 1.0;
            auc = auc + sum_pos; // Every negative point accumulates the number of positives ranked higher than it
        }
    }

    if (sum_pos == 0.0 || sum_neg == 0.0) return 0.0;
    return auc / (sum_pos * sum_neg);
}
```

### Pipelines

**Train/Test Split:** Prevents data leakage by separating unseen data.

```cpp
public void train_test_split(Matrix X, Matrix X_train, Matrix X_test, float train_ratio) {
    int total_rows = X.rows;
    int train_rows = cast<int>(cast<float>(total_rows) * train_ratio);

    for (int i = 0; i < train_rows; i = i + 1) {
        for (int j = 0; j < X.cols; j = j + 1) {
            X_train.set(i, j, X.get(i, j));
        }
    }

    for (int i = train_rows; i < total_rows; i = i + 1) {
        for (int j = 0; j < X.cols; j = j + 1) {
            X_test.set(i - train_rows, j, X.get(i, j));
        }
    }
}
```

**K-Fold Cross Validation:** Robust model validation across different subsets.

```cpp
public void get_fold_indices(int total_samples, int k, int current_fold, Vector bounds) {
    int fold_size = total_samples / k;
    int start_idx = current_fold * fold_size;
    int end_idx = start_idx + fold_size;

    // Handle remainder for the last fold
    if (current_fold == k - 1) end_idx = total_samples;

    bounds.data[0] = cast<float>(start_idx);
    bounds.data[1] = cast<float>(end_idx);
}
```

**Grid Search:** Exhaustive search for optimal hyperparameters.

```cpp
// Mock training evaluation function
float mock_evaluate_model(float learning_rate, float regularization) {
    // True optimal is lr=0.1, reg=0.01 in this mock surface
    float diff_lr = learning_rate - 0.1;
    float diff_reg = regularization - 0.01;
    float error = (diff_lr * diff_lr) + (diff_reg * diff_reg);
    return 1.0 - error; // Return an accuracy-like metric
}

// Searches a grid of parameters for the highest accuracy
public void grid_search(Vector lrs, Vector regs, Vector best_params) {
    float best_score = -999.0;

    for (int i = 0; i < lrs.size; i = i + 1) {
        for (int j = 0; j < regs.size; j = j + 1) {
            float score = mock_evaluate_model(lrs.data[i], regs.data[j]);
            if (score > best_score) {
                best_score = score;
                best_params.data[0] = lrs.data[i];
                best_params.data[1] = regs.data[j];
            }
        }
    }
}
```
