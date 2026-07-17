# 11. Model Evaluation & Validation

Building a machine learning model is only half the task. Knowing whether that model is actually any good—and whether it will perform reliably in production—requires rigorous evaluation.

This chapter covers the theory behind model generalization, the strategies for splitting data to validate performance, and the mathematical metrics used to quantify success for both classification and regression tasks.

---

## 11.1 The Generalization Problem

The ultimate goal of a machine learning model is to **generalize**—to perform well on new, unseen data, not just the data it was trained on.

### The Bias-Variance Tradeoff

This is the central dilemma in machine learning.

* **Bias (Error from erroneous assumptions):** High bias algorithms (like linear regression) simplify the problem too much. They miss complex relationships between features and target outputs.
* **Variance (Error from sensitivity to fluctuations):** High variance algorithms (like deep decision trees) model the training data *too* closely, capturing the noise as if it were a true signal.
* **The Tradeoff:** As you increase model complexity, bias decreases but variance increases. The goal is to find the "sweet spot" in the middle.

![Bias Variance Tradeoff](assets/bias_variance_tradeoff.png)

```cpp
import { Vector } from "../../02. Vectors/code_examples/Vector"

// Estimates Bias^2 and Variance given a model's predictions across multiple training sets
public void calculate_bias_variance(Vector predictions, float true_value, Vector result) {
    float sum_preds = 0.0;
    for (int i = 0; i < predictions.size; i = i + 1) {
        sum_preds = sum_preds + predictions.data[i];
    }
    float mean_pred = sum_preds / cast<float>(predictions.size);
    
    // Bias = E[Prediction] - True Value
    float bias = mean_pred - true_value;
    float bias_sq = bias * bias;
    
    // Variance = E[(Prediction - E[Prediction])^2]
    float var_sum = 0.0;
    for (int i = 0; i < predictions.size; i = i + 1) {
        float diff = predictions.data[i] - mean_pred;
        var_sum = var_sum + (diff * diff);
    }
    float variance = var_sum / cast<float>(predictions.size);
    
    result.data[0] = bias_sq;
    result.data[1] = variance;
}

void main() {
    Vector preds = new Vector(4);
    preds.data = [4.8, 5.1, 4.9, 5.2]; // Predictions across different data samples
    float true_val = 5.0;
    
    Vector res = new Vector(2);
    calculate_bias_variance(preds, true_val, res);
    
    println(`Bias^2: ${res.data[0]}, Variance: ${res.data[1]}`);
}
```

### Underfitting vs. Overfitting

* **Underfitting (High Bias):** The model is too simple. It performs poorly on the training data and poorly on the test data.
* **Overfitting (High Variance):** The model is too complex. It essentially memorizes the training data (near perfect score), but performs terribly on unseen test data.

```cpp
import { Vector } from "../../02. Vectors/code_examples/Vector"

// Diagnoses the state of the model based on Train and Test MSE
public void diagnose_fit(float train_error, float test_error, float acceptable_error) {
    if (train_error > acceptable_error && test_error > acceptable_error) {
        println("Diagnosis: Underfitting (High Bias). Model is too simple.");
    } else if (train_error <= acceptable_error && test_error > acceptable_error) {
        println("Diagnosis: Overfitting (High Variance). Model memorized training data.");
    } else if (train_error <= acceptable_error && test_error <= acceptable_error) {
        println("Diagnosis: Optimal Fit. Model generalizes well.");
    } else {
        println("Diagnosis: Unusual State. Test error is lower than Train error.");
    }
}

void main() {
    float acceptable_mse = 0.5;
    println("Model A:"); diagnose_fit(2.5, 2.8, acceptable_mse);
    println("Model B:"); diagnose_fit(0.1, 3.2, acceptable_mse);
    println("Model C:"); diagnose_fit(0.2, 0.3, acceptable_mse);
}
```

---

## 11.2 Validation Strategies

To ensure a model isn't just memorizing data, we must test it on data it has never seen.

### Data Leakage Prevention

Data leakage occurs when information from outside the training dataset is used to create the model. This leads to wildly optimistic (and false) performance metrics.

* **Rule 1:** Always split your data into Train and Test sets *before* doing any feature scaling, imputation, or feature selection.
* **Rule 2:** If dealing with time-series data, never use future data to predict past data.

```cpp
import { Vector } from "../../02. Vectors/code_examples/Vector"

// Proper Scaling: Fit scaler ONLY on Training data, then apply to Test data
public void proper_scaling(Vector train_data, Vector test_data) {
    float min_tr = train_data.data[0];
    float max_tr = train_data.data[0];
    
    // Fit strictly on TRAIN
    for (int i = 1; i < train_data.size; i = i + 1) {
        if (train_data.data[i] < min_tr) min_tr = train_data.data[i];
        if (train_data.data[i] > max_tr) max_tr = train_data.data[i];
    }
    
    float range = max_tr - min_tr;
    if (range == 0.0) range = 1e-9;
    
    // Apply to TRAIN
    for (int i = 0; i < train_data.size; i = i + 1) {
        train_data.data[i] = (train_data.data[i] - min_tr) / range;
    }
    // Apply to TEST (Leakage prevented!)
    for (int i = 0; i < test_data.size; i = i + 1) {
        test_data.data[i] = (test_data.data[i] - min_tr) / range;
    }
}

void main() {
    Vector train = new Vector(3); train.data = [10.0, 20.0, 30.0];
    Vector test = new Vector(2); test.data = [5.0, 40.0]; // Extends beyond train bounds
    
    proper_scaling(train, test);
    
    println(`Scaled Test [0] (Expected < 0): ${test.data[0]}`);
    println(`Scaled Test [1] (Expected > 1): ${test.data[1]}`);
    println("Data leakage successfully prevented.");
}
```

### Cross-Validation & K-Fold Validation

A standard 80/20 train/test split is risky if the dataset is small. The dataset is randomly divided into $K$ equal-sized "folds." The model is trained $K$ times. In each iteration, 1 fold is held out as the test set, and the other $K-1$ folds are used for training. The final score is the average of all $K$ tests.

```cpp
import { Vector } from "../../02. Vectors/code_examples/Vector"

// Computes the start and end row indices for the test set of a specific fold
public void get_kfold_indices(int total_samples, int k, int current_fold, Vector bounds) {
    int fold_size = total_samples / k;
    int start_idx = current_fold * fold_size;
    int end_idx = start_idx + fold_size;
    
    // Handle remainder for the last fold
    if (current_fold == k - 1) {
        end_idx = total_samples;
    }
    
    bounds.data[0] = cast<float>(start_idx);
    bounds.data[1] = cast<float>(end_idx);
}

// A generic evaluation wrapper that computes the mean of K cross-validation scores
public float compute_cv_mean_score(Vector fold_scores) {
    float sum = 0.0;
    for (int i = 0; i < fold_scores.size; i = i + 1) {
        sum = sum + fold_scores.data[i];
    }
    return sum / cast<float>(fold_scores.size);
}

void main() {
    Vector bounds = new Vector(2);
    int total = 105;
    int k = 5;
    
    println("K-Fold Splits:");
    for (int i = 0; i < k; i = i + 1) {
        get_kfold_indices(total, k, i, bounds);
        println(`Fold ${i}: Test Indices [${bounds.data[0]}, ${bounds.data[1]})`);
    }

    // Simulated scores from 5 separate training loops
    Vector scores = new Vector(5);
    scores.data = [0.85, 0.88, 0.82, 0.89, 0.86];
    println(`Cross-Validation Mean Accuracy: ${compute_cv_mean_score(scores)}`);
}
```

### Stratified Validation

A variation of K-Fold used for Classification. It ensures that every fold has the exact same proportion of class labels as the original dataset. Crucial for highly imbalanced datasets.

```cpp
import { Vector } from "../../02. Vectors/code_examples/Vector"

// Identifies the count of each class to prepare for proportional stratified splitting
public void calculate_strata_counts(Vector y_true, Vector class_counts) {
    float c0 = 0.0; float c1 = 0.0;
    
    for (int i = 0; i < y_true.size; i = i + 1) {
        if (y_true.data[i] == 0.0) c0 = c0 + 1.0;
        else if (y_true.data[i] == 1.0) c1 = c1 + 1.0;
    }
    
    class_counts.data[0] = c0;
    class_counts.data[1] = c1;
}

void main() {
    Vector y = new Vector(10);
    // Highly imbalanced: 8 zeros, 2 ones
    y.data = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0];
    
    Vector counts = new Vector(2);
    calculate_strata_counts(y, counts);
    
    float ratio = counts.data[1] / counts.data[0];
    println(`Class 0: ${counts.data[0]}, Class 1: ${counts.data[1]}`);
    println(`To stratify a split, you must sample preserving the ratio: ${ratio}`);
}
```

### Time-Series Validation

Standard random splitting destroys time dependency. Time-series validation uses "Rolling Window" or "Expanding Window" techniques. The model is trained on data from $T_0$ to $T_n$, and tested on $T_{n+1}$.

```cpp
import { Vector } from "../../02. Vectors/code_examples/Vector"

// Generates expanding window bounds for Time Series Cross Validation
public void get_timeseries_split(int total_samples, int initial_train_size, int step_size, int fold, Vector bounds) {
    int train_start = 0;
    int train_end = initial_train_size + (fold * step_size);
    int test_start = train_end;
    int test_end = test_start + step_size;
    
    if (test_end > total_samples) test_end = total_samples;
    
    bounds.data[0] = cast<float>(train_start);
    bounds.data[1] = cast<float>(train_end);
    bounds.data[2] = cast<float>(test_start);
    bounds.data[3] = cast<float>(test_end);
}

void main() {
    Vector b = new Vector(4);
    int total = 100;
    int init_train = 50;
    int step = 10;
    
    for (int i = 0; i < 3; i = i + 1) {
        get_timeseries_split(total, init_train, step, i, b);
        println(`Fold ${i} -> Train: [${b.data[0]}, ${b.data[1]}), Test: [${b.data[2]}, ${b.data[3]})`);
    }
}
```

---

## 11.3 Classification Metrics

Evaluating a classifier requires looking beyond simple accuracy, especially when classes are imbalanced.

### The Confusion Matrix

A $2 \times 2$ table that breaks down the predictions for a binary classifier.

* **True Positives (TP):** Predicted 1, Actual 1.
* **True Negatives (TN):** Predicted 0, Actual 0.
* **False Positives (FP):** Predicted 1, Actual 0 (Type I Error).
* **False Negatives (FN):** Predicted 0, Actual 1 (Type II Error).

![Confusion Matrix](assets/confusion_matrix.jpg)

```cpp
import { Vector } from "../../02. Vectors/code_examples/Vector"

public void compute_confusion_matrix(Vector y_true, Vector y_pred, Vector counts) {
    float tp = 0.0; float fp = 0.0; float fn = 0.0; float tn = 0.0;
    
    for (int i = 0; i < y_true.size; i = i + 1) {
        float t = y_true.data[i];
        float p = y_pred.data[i];
        
        if (t == 1.0 && p == 1.0) tp = tp + 1.0;
        else if (t == 0.0 && p == 1.0) fp = fp + 1.0;
        else if (t == 1.0 && p == 0.0) fn = fn + 1.0;
        else if (t == 0.0 && p == 0.0) tn = tn + 1.0;
    }
    
    counts.data[0] = tp; counts.data[1] = fp; 
    counts.data[2] = fn; counts.data[3] = tn;
}

void main() {
    Vector y = new Vector(5); y.data = [1.0, 0.0, 1.0, 1.0, 0.0];
    Vector p = new Vector(5); p.data = [1.0, 0.0, 0.0, 1.0, 1.0]; 
    
    Vector conf = new Vector(4);
    compute_confusion_matrix(y, p, conf);
    println(`TP:${conf.data[0]}, FP:${conf.data[1]}, FN:${conf.data[2]}, TN:${conf.data[3]}`);
}
```

### Core Metrics

* **Accuracy:** $(TP + TN) / (TP + TN + FP + FN)$
* **Precision:** $TP / (TP + FP)$ (Optimizes for reducing False Positives).
* **Recall (Sensitivity):** $TP / (TP + FN)$ (Optimizes for reducing False Negatives).
* **F1-Score:** $2 \times \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}$ (Harmonic mean of Precision and Recall).

```cpp
public float compute_accuracy(float tp, float fp, float fn, float tn) {
    float total = tp + fp + fn + tn;
    if (total == 0.0) return 0.0;
    return (tp + tn) / total;
}

public float compute_precision(float tp, float fp) {
    if (tp + fp == 0.0) return 0.0;
    return tp / (tp + fp);
}

public float compute_recall(float tp, float fn) {
    if (tp + fn == 0.0) return 0.0;
    return tp / (tp + fn);
}

public float compute_f1(float precision, float recall) {
    if (precision + recall == 0.0) return 0.0;
    return 2.0 * ((precision * recall) / (precision + recall));
}
```

### ROC-AUC & Calibration

* **AUC (Area Under the Curve):** A scalar value from 0 to 1 representing the model's ability to rank positive instances higher than negative instances.
* **Calibration:** Adjusts model output so predicted probabilities match real empirical frequencies (e.g., measuring with Brier Score).

![ROC Curve](assets/roc.png)

```cpp
import { Vector } from "../../02. Vectors/code_examples/Vector"

// Estimates AUC using Trapezoidal rule on ranked probabilities. 
public float compute_auc(Vector y_true_sorted) {
    float auc = 0.0;
    float sum_pos = 0.0;
    float sum_neg = 0.0;
    
    for (int i = 0; i < y_true_sorted.size; i = i + 1) {
        if (y_true_sorted.data[i] == 1.0) {
            sum_pos = sum_pos + 1.0;
        } else {
            sum_neg = sum_neg + 1.0;
            auc = auc + sum_pos; 
        }
    }
    
    if (sum_pos == 0.0 || sum_neg == 0.0) return 0.0;
    return auc / (sum_pos * sum_neg);
}

// Brier Score evaluates calibration. Lower is better (0.0 is perfect).
public float compute_brier_score(Vector y_true, Vector y_prob) {
    float sum_sq = 0.0;
    for (int i = 0; i < y_true.size; i = i + 1) {
        float diff = y_prob.data[i] - y_true.data[i];
        sum_sq = sum_sq + (diff * diff);
    }
    return sum_sq / cast<float>(y_true.size);
}
```

---

## 11.4 Regression Metrics

Evaluating a regression model involves quantifying the distance (error) between the predicted continuous value and the actual value.

### Common Metrics Summary

* **MAE (Mean Absolute Error):** $\frac{1}{n}\sum \vert{}y - \hat{y}\vert{}$ (Easy to interpret, doesn't penalize extreme outliers).
* **MSE (Mean Squared Error):** $\frac{1}{n}\sum (y - \hat{y})^2$ (Heavily penalizes large errors, differentiable for gradient descent).
* **RMSE (Root Mean Squared Error):** $\sqrt{\text{MSE}}$ (Brings error back to original units).
* **R-Squared ($R^2$):** Proportion of the variance in the dependent variable predictable from the features (Scale: 0 to 1).

```cpp
import { Vector } from "../../02. Vectors/code_examples/Vector"

public void compute_all_regression_metrics(Vector y_true, Vector y_pred, Vector metrics_out) {
    int m = y_true.size;
    float mf = cast<float>(m);
    
    float sum_y = 0.0;
    float sum_abs_err = 0.0;
    float sum_sq_err = 0.0;
    
    for (int i = 0; i < m; i = i + 1) {
        float yt = y_true.data[i];
        float yp = y_pred.data[i];
        sum_y = sum_y + yt;
        
        float diff = yt - yp;
        if (diff < 0.0) sum_abs_err = sum_abs_err - diff;
        else sum_abs_err = sum_abs_err + diff;
        
        sum_sq_err = sum_sq_err + (diff * diff);
    }
    
    float mean_y = sum_y / mf;
    float ss_tot = 0.0;
    for (int i = 0; i < m; i = i + 1) {
        float diff_tot = y_true.data[i] - mean_y;
        ss_tot = ss_tot + (diff_tot * diff_tot);
    }
    
    float mae = sum_abs_err / mf;
    float mse = sum_sq_err / mf;
    float rmse = sqrt(mse);
    float r2 = (ss_tot == 0.0) ? 1.0 : 1.0 - (sum_sq_err / ss_tot);
    
    metrics_out.data[0] = mae;
    metrics_out.data[1] = mse;
    metrics_out.data[2] = rmse;
    metrics_out.data[3] = r2;
}

void main() {
    Vector y = new Vector(5); y.data = [10.0, 15.0, 20.0, 25.0, 30.0];
    Vector p = new Vector(5); p.data = [11.0, 14.5, 19.5, 26.0, 29.0];
    
    Vector metrics = new Vector(4);
    compute_all_regression_metrics(y, p, metrics);
    
    println(`MAE:  ${metrics.data[0]}`);
    println(`MSE:  ${metrics.data[1]}`);
    println(`RMSE: ${metrics.data[2]}`);
    println(`R^2:  ${metrics.data[3]}`);
}
```
