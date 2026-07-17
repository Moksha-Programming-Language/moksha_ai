# 9. Data Preprocessing & Feature Engineering

Machine learning models learn only from the data they receive. Regardless of how sophisticated an algorithm may be, poor-quality input data inevitably leads to poor-quality predictions—a principle commonly summarized as **"Garbage In, Garbage Out (GIGO)."**

**Data Preprocessing** transforms raw, noisy, incomplete, and inconsistent datasets into clean numerical representations suitable for machine learning algorithms.

**Feature Engineering** further improves model performance by creating, selecting, and transforming informative variables while removing redundant or noisy information.

Nearly every AI pipeline—whether for computer vision, natural language processing, recommender systems, or scientific computing—begins with preprocessing before any model training occurs.

---

# 9.1 Data Cleaning

Real-world datasets are rarely perfect.

Common data quality problems include:

* Missing values
* Duplicate records
* Invalid values
* Inconsistent formats
* Noisy observations

Data cleaning identifies and corrects these issues before model training.

Typical cleaning operations include:

* Removing duplicates
* Correcting invalid entries
* Standardizing formats
* Eliminating impossible values

---

# 9.2 Missing Value Imputation

Many datasets contain incomplete observations.

Rather than discarding valuable samples, missing values are often estimated using statistical techniques.

Common imputation methods include:

* Mean imputation
* Median imputation
* Mode imputation
* Constant value replacement
* Forward filling
* Backward filling
* Model-based prediction

Mean imputation replaces missing values with the average of available observations.

```cpp
import { Vector } from "../../02. Vectors/code_examples/Vector"

// Replaces NaN values with the mean of non-missing entries.
public void mean_imputation(Vector data) {
    float sum = 0.0;
    int count = 0;

    for (int i = 0; i < data.size; i = i + 1) {
        if (!isnan(data.data[i])) {
            sum = sum + data.data[i];
            count = count + 1;
        }
    }

    float mean = sum / cast<float>(count);

    for (int i = 0; i < data.size; i = i + 1) {
        if (isnan(data.data[i])) {
            data.data[i] = mean;
        }
    }
}
```

---

# 9.3 Outlier Detection

Outliers are observations that deviate significantly from the majority of data.

They may arise from:

* Measurement errors
* Sensor failures
* Data corruption
* Genuine rare events

Common detection methods include:

* Z-score
* IQR (Interquartile Range)
* Isolation Forest
* DBSCAN
* Local Outlier Factor

---

## Z-Score Detection

The Z-score measures how many standard deviations a sample lies from the mean.

Values with

[
|z| > 3
]

are often considered outliers.

```cpp
public void flag_zscore_outliers(Vector arr, Vector flags, float threshold) {
    float sum = 0.0;
    for (int i = 0; i < arr.size; i = i + 1) sum = sum + arr.data[i];
    float mean = sum / cast<float>(arr.size);

    float var_sum = 0.0;
    for (int i = 0; i < arr.size; i = i + 1) {
        float diff = arr.data[i] - mean;
        var_sum = var_sum + (diff * diff);
    }
    float std_dev = sqrt(var_sum / cast<float>(arr.size));

    for (int i = 0; i < arr.size; i = i + 1) {
        float z = (arr.data[i] - mean) / std_dev;
        if (z < 0.0) z = -z;
        flags.data[i] = (z > threshold) ? 1.0 : 0.0;
    }
}
```

---

# 9.4 Outlier Handling

After detecting outliers, several strategies may be applied.

* Remove observations
* Clip values
* Winsorization
* Replace using median
* Transform using logarithms
* Robust scaling

The appropriate strategy depends on whether the outlier represents noise or meaningful rare behavior.

---

# 9.5 Feature Scaling

Many machine learning algorithms assume features have similar numerical ranges.

Without scaling, variables with larger magnitudes dominate optimization.

Common scaling methods include:

* Min-Max Normalization
* Standardization
* Robust Scaling
* Max-Absolute Scaling

---

## Min-Max Normalization

Maps values into a fixed interval, usually

[
[0,1]
]

using

[
x'=\frac{x-x_{min}}{x_{max}-x_{min}}
]

```cpp
public void minmax_scale(Vector arr) {
    float min_v = arr.data[0];
    float max_v = arr.data[0];
    for (int i = 1; i < arr.size; i = i + 1) {
        if (arr.data[i] < min_v) min_v = arr.data[i];
        if (arr.data[i] > max_v) max_v = arr.data[i];
    }

    float range = max_v - min_v;
    if (range == 0.0) return;

    for (int i = 0; i < arr.size; i = i + 1) {
        arr.data[i] = (arr.data[i] - min_v) / range; // Maps to [0, 1]
    }
}
```

---

## Standardization

Standardization transforms data to zero mean and unit variance.

[
z=\frac{x-\mu}{\sigma}
]

This preprocessing is widely used for:

* Logistic Regression
* SVMs
* PCA
* Neural Networks

```cpp
public void standardize(Vector arr) {
    float sum = 0.0;
    for (int i = 0; i < arr.size; i = i + 1) sum = sum + arr.data[i];
    float mean = sum / cast<float>(arr.size);

    float var_sum = 0.0;
    for (int i = 0; i < arr.size; i = i + 1) {
        float diff = arr.data[i] - mean;
        var_sum = var_sum + (diff * diff);
    }
    float std_dev = sqrt(var_sum / cast<float>(arr.size));

    if (std_dev == 0.0) return;

    for (int i = 0; i < arr.size; i = i + 1) {
        arr.data[i] = (arr.data[i] - mean) / std_dev; // Maps to N(0, 1)
    }
}
```

---

# 9.6 Categorical Encoding

Machine learning models require numerical inputs.

Categorical variables must therefore be converted into numerical representations.

Common approaches include:

* Label Encoding
* One-Hot Encoding
* Target Encoding
* Binary Encoding
* Frequency Encoding

---

## Label Encoding

Each category receives a unique integer.

```cpp
public void label_encode(Vector categories, Vector encoded) {
    Vector unique = new Vector(categories.size);
    int unique_count = 0;

    for (int i = 0; i < categories.size; i = i + 1) {
        int assigned_label = -1;
        for (int j = 0; j < unique_count; j = j + 1) {
            if (categories.data[i] == unique.data[j]) {
                assigned_label = j;
                break;
            }
        }
        if (assigned_label == -1) {
            unique.data[unique_count] = categories.data[i];
            assigned_label = unique_count;
            unique_count = unique_count + 1;
        }
        encoded.data[i] = cast<float>(assigned_label);
    }
}
```

Label encoding is appropriate for ordinal categories.

---

## One-Hot Encoding

Creates one binary feature for each category.

```cpp
public void one_hot_encode(float label, Vector one_hot, int num_classes) {
    int idx = cast<int>(label);
    for (int i = 0; i < num_classes; i = i + 1) {
        if (i == idx) one_hot.data[i] = 1.0;
        else one_hot.data[i] = 0.0;
    }
}
```

This avoids introducing artificial ordering.

---

## Target Encoding

Each category is replaced by the average target value.

Example:

```cpp
public float target_encode_value(Vector cats, Vector targets, float target_category) {
    float sum = 0.0;
    int count = 0;
    for (int i = 0; i < cats.size; i = i + 1) {
        if (cats.data[i] == target_category) {
            sum = sum + targets.data[i];
            count = count + 1;
        }
    }
    if (count == 0) return 0.0;
    return sum / cast<float>(count);
}
```

Target encoding is powerful but must be applied carefully to avoid data leakage.

---

# 9.7 Feature Selection

Not every feature improves model performance.

Feature selection removes irrelevant, redundant, or noisy variables.

Benefits include:

* Faster training
* Reduced overfitting
* Better interpretability
* Lower memory usage

Selection methods include:

* Variance Threshold
* Correlation Filtering
* Mutual Information
* Chi-Square Test
* Recursive Feature Elimination
* LASSO

---

# 9.8 Feature Extraction

Feature extraction transforms existing variables into new informative representations.

Examples include:

* PCA
* Fourier Transform
* Wavelets
* Word Embeddings
* CNN Feature Maps

Unlike feature selection, extraction creates entirely new features.

---

# 9.9 Dimensionality Reduction

High-dimensional datasets suffer from:

* Increased computation
* Overfitting
* Sparse data
* Curse of Dimensionality

Dimensionality reduction projects data into lower-dimensional spaces while preserving useful information.

Popular techniques include:

* PCA
* t-SNE
* UMAP
* Autoencoders

---

## Principal Component Analysis (PCA)

PCA finds orthogonal directions that maximize variance.

It projects the data onto the principal components while minimizing reconstruction error.

Applications include:

* Noise reduction
* Visualization
* Compression
* Feature decorrelation

```cpp
public float project_1d_pca(Vector data_point, Vector principal_component) {
    // Conceptually: result = data_point DOT eigenvector
    float projection = 0.0;
    for (int i = 0; i < data_point.size; i = i + 1) {
        projection = projection + (data_point.data[i] * principal_component.data[i]);
    }
    return projection;
}
```

---

## t-SNE

t-Distributed Stochastic Neighbor Embedding preserves local neighborhood structure.

It is primarily used for:

* Data visualization
* Cluster inspection
* Embedding visualization

t-SNE is computationally expensive and unsuitable for production inference.

```cpp
// Calculates High-Dimensional Affinities (P-Matrix) using Gaussian Kernel
public void compute_tsne_p_matrix(Vector X, Vector P, int N, int dims, float variance) {
    float sum_P = 0.0;

    for (int i = 0; i < N; i = i + 1) {
        for (int j = 0; j < N; j = j + 1) {
            if (i == j) {
                P.data[(i * N) + j] = 0.0;
                continue;
            }

            float dist_sq = 0.0;
            for (int d = 0; d < dims; d = d + 1) {
                float diff = X.data[(i * dims) + d] - X.data[(j * dims) + d];
                dist_sq = dist_sq + (diff * diff);
            }

            float p_ij = exp(-dist_sq / (2.0 * variance));
            P.data[(i * N) + j] = p_ij;
            sum_P = sum_P + p_ij;
        }
    }

    // Normalize P-matrix
    for (int i = 0; i < N * N; i = i + 1) {
        P.data[i] = P.data[i] / sum_P;
    }
}

// Computes the Q-Matrix (Student-t) and applies Gradient Descent to update Y
public void tsne_gradient_step(Vector P, Vector Y, int N, float learning_rate) {
    Vector Q = new Vector(N * N);
    float sum_Q = 0.0;

    // 1. Calculate Q-Matrix (Low-Dim Affinities)
    for (int i = 0; i < N; i = i + 1) {
        for (int j = 0; j < N; j = j + 1) {
            if (i == j) { Q.data[(i * N) + j] = 0.0; continue; }

            float dist_sq = 0.0;
            for (int d = 0; d < 2; d = d + 1) { // Y is always 2D
                float diff = Y.data[(i * 2) + d] - Y.data[(j * 2) + d];
                dist_sq = dist_sq + (diff * diff);
            }

            // Student t-distribution: 1 / (1 + ||yi - yj||^2)
            float q_ij = 1.0 / (1.0 + dist_sq);
            Q.data[(i * N) + j] = q_ij;
            sum_Q = sum_Q + q_ij;
        }
    }

    // Normalize Q-matrix
    for (int i = 0; i < N * N; i = i + 1) { Q.data[i] = Q.data[i] / sum_Q; }

    // 2. Compute Gradients and Update Y
    for (int i = 0; i < N; i = i + 1) {
        float grad_y0 = 0.0;
        float grad_y1 = 0.0;

        for (int j = 0; j < N; j = j + 1) {
            if (i == j) continue;

            int idx = (i * N) + j;
            float p_ij = P.data[idx];
            float q_ij = Q.data[idx];

            // The t-SNE derivative formula: 4 * (p_ij - q_ij) * (yi - yj) * (1 + ||yi - yj||^2)^-1
            float mult = 4.0 * (p_ij - q_ij) * (1.0 / (1.0 + q_ij)); // Simplified multiplier

            grad_y0 = grad_y0 + (mult * (Y.data[(i * 2) + 0] - Y.data[(j * 2) + 0]));
            grad_y1 = grad_y1 + (mult * (Y.data[(i * 2) + 1] - Y.data[(j * 2) + 1]));
        }

        // Update Embedding
        Y.data[(i * 2) + 0] = Y.data[(i * 2) + 0] - (learning_rate * grad_y0);
        Y.data[(i * 2) + 1] = Y.data[(i * 2) + 1] - (learning_rate * grad_y1);
    }
}
```

---

## UMAP

Uniform Manifold Approximation and Projection preserves both local and global structure.

Compared with t-SNE, UMAP is:

* Faster
* More scalable
* Better at preserving global geometry
* Suitable for very large datasets

It has become a popular visualization method for deep learning embeddings.

```cpp
// 1. Calculate fuzzy topological connectivity (P-matrix equivalent in UMAP)
public void compute_umap_fuzzy_graph(Vector X, Vector P, Vector rho, int N, int dims, float spread_sigma) {
    // Phase 1: Local connectivities
    for (int i = 0; i < N; i = i + 1) {
        for (int j = 0; j < N; j = j + 1) {
            if (i == j) { P.data[(i * N) + j] = 0.0; continue; }

            float dist = 0.0;
            for (int d = 0; d < dims; d = d + 1) {
                float diff = X.data[(i * dims) + d] - X.data[(j * dims) + d];
                dist = dist + (diff * diff);
            }
            dist = sqrt(dist);

            // Distance minus nearest neighbor distance (rho)
            float local_dist = dist - rho.data[i];
            if (local_dist < 0.0) local_dist = 0.0; // Enforce local connectivity

            P.data[(i * N) + j] = exp(-local_dist / spread_sigma);
        }
    }

    // Phase 2: Symmetrization (Fuzzy Set Union: A + B - AB)
    for (int i = 0; i < N; i = i + 1) {
        for (int j = i + 1; j < N; j = j + 1) { // Only iterate upper triangle
            float p_ij = P.data[(i * N) + j];
            float p_ji = P.data[(j * N) + i];

            float union_val = p_ij + p_ji - (p_ij * p_ji);

            P.data[(i * N) + j] = union_val;
            P.data[(j * N) + i] = union_val; // Make symmetric
        }
    }
}

// 2. UMAP Cross-Entropy Optimization Step
public void umap_gradient_step(Vector P, Vector Y, int N, float learning_rate, float a, float b) {
    for (int i = 0; i < N; i = i + 1) {
        float grad_y0 = 0.0;
        float grad_y1 = 0.0;

        for (int j = 0; j < N; j = j + 1) {
            if (i == j) continue;

            int idx = (i * N) + j;
            float p_ij = P.data[idx];

            float dist_sq = 0.0;
            for (int d = 0; d < 2; d = d + 1) {
                float diff = Y.data[(i * 2) + d] - Y.data[(j * 2) + d];
                dist_sq = dist_sq + (diff * diff);
            }

            // Approximation of Low-Dim affinity Q (1 / (1 + a * dist^(2b)))
            // Assuming b ~= 1 for simplicity in derivation here
            float dist_term = 1.0 + (a * dist_sq);
            float q_ij = 1.0 / dist_term;

            // UMAP Cross-Entropy derivative: Attractive and Repulsive forces
            float attractive = -2.0 * a * b * p_ij / dist_term;
            float repulsive = 2.0 * b * (1.0 - p_ij) * q_ij / (0.001 + dist_sq); // 0.001 prevents div by 0

            float force = attractive + repulsive;

            grad_y0 = grad_y0 + (force * (Y.data[(i * 2) + 0] - Y.data[(j * 2) + 0]));
            grad_y1 = grad_y1 + (force * (Y.data[(i * 2) + 1] - Y.data[(j * 2) + 1]));
        }

        Y.data[(i * 2) + 0] = Y.data[(i * 2) + 0] - (learning_rate * grad_y0);
        Y.data[(i * 2) + 1] = Y.data[(i * 2) + 1] - (learning_rate * grad_y1);
    }
}
```

---

# 9.10 Data Pipelines

Modern machine learning systems organize preprocessing into reproducible pipelines.

A typical pipeline consists of:

```text
Raw Data
      │
      ▼
Data Cleaning
      │
      ▼
Missing Value Imputation
      │
      ▼
Outlier Detection
      │
      ▼
Outlier Handling
      │
      ▼
Feature Scaling
      │
      ▼
Categorical Encoding
      │
      ▼
Feature Engineering
      │
      ▼
Feature Selection
      │
      ▼
Dimensionality Reduction
      │
      ▼
Training Dataset
```

Advantages of preprocessing pipelines include:

* Reproducibility
* Modular preprocessing
* Reduced human error
* Consistent train/test transformations
* Easier deployment
* Better maintainability
