# 7. Probability & Statistics

If Calculus provides the engine for optimizing AI models, **Probability and Statistics** define the objective reality those models are trying to learn. Neural networks do not learn absolute deterministic rules; they learn to approximate underlying probability distributions from noisy, real-world data.

In systems programming, statistical algorithms dictate how we initialize memory (e.g., Gaussian weight initialization), sample from generative models (e.g., LLM temperature and Top-P sampling), and measure the fundamental "surprise" or error of a system using Information Theory.

---

## 1. Probability Basics & Bayes' Theorem

This section covers foundational probabilities, including conditional probability ($P(A\vert{}B)$) and updating beliefs using Bayes' Theorem.

![Probability Tree Diagram](assets/probability_tree_diagram.png)

```cpp
// A rare disease affects 1% of the population
float p_disease = 0.01;
float p_no_disease = 1.0 - p_disease;

// Test accuracy metrics (Conditional Probabilities)
float p_pos_given_disease = 0.99;        // True Positive Rate
float p_pos_given_no_disease = 0.05;     // False Positive Rate

// Law of Total Probability
float p_positive = (p_pos_given_disease * p_disease) + (p_pos_given_no_disease * p_no_disease);

// Bayes' Theorem: P(Disease | Positive) = P(Positive | Disease) * P(Disease) / P(Positive)
float p_disease_given_pos = (p_pos_given_disease * p_disease) / p_positive;

println(`Probability of testing positive: ${p_positive}`);
println(`Actual probability you have the disease if positive: ${p_disease_given_pos}`);
```

---

## 2. Random Variables

A random variable assigns a numerical value to each outcome in a sample space. Here we calculate the **Expected Value $E[X]$** and **Variance $Var(X)$** of a discrete random variable.

```cpp
// Computes Expected Value E[X] = sum(x * P(x))
float compute_expected_value(float[] values, float[] probs, int size) {
    float expected = 0.0;
    for (int i = 0; i < size; i = i + 1) {
        expected = expected + (values[i] * probs[i]);
    }
    return expected;
}

// Computes Variance Var(X) = E[(X - E[X])^2]
float compute_rv_variance(float[] values, float[] probs, int size, float expected_value) {
    float variance = 0.0;
    for (int i = 0; i < size; i = i + 1) {
        float diff = values[i] - expected_value;
        variance = variance + ((diff * diff) * probs[i]);
    }
    return variance;
}

// Example: A fair 6-sided die
float[] die_faces = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
float p = 1.0 / 6.0;
float[] probabilities = [p, p, p, p, p, p];

float expected = compute_expected_value(die_faces, probabilities, 6);
float variance = compute_rv_variance(die_faces, probabilities, 6, expected);

println(`Expected Value E[X]: ${expected}`);
println(`Variance Var(X): ${variance}`);
```

---

## 3. Descriptive Statistics

Functions to measure central tendency (Mean, Median) and dispersion (Variance, Standard Deviation).

```cpp
void sort_array(float[] arr, int n) {
    for (int i = 0; i < n; i = i + 1) {
        for (int j = 0; j < n - i - 1; j = j + 1) {
            if (arr[j] > arr[j + 1]) {
                float temp = arr[j];
                arr[j] = arr[j + 1];
                arr[j + 1] = temp;
            }
        }
    }
}

float compute_median(float[] data, int len) {
    sort_array(data, len);
    if (len % 2 == 0) {
        return (data[(len / 2) - 1] + data[len / 2]) / 2.0;
    } else {
        return data[len / 2];
    }
}

float compute_mean(float[] data, int len) {
    float sum = 0.0;
    for (int i = 0; i < len; i = i + 1) {
        sum = sum + data[i];
    }
    return sum / cast<float>(len);
}

float compute_variance(float[] data, int len, float mean) {
    float sum_sq_diff = 0.0;
    for (int i = 0; i < len; i = i + 1) {
        float diff = data[i] - mean;
        sum_sq_diff = sum_sq_diff + (diff * diff);
    }
    return sum_sq_diff / cast<float>(len); 
}
```

---

## 4. Covariance & Correlation

Calculates the linear relationship between two continuous random variables.

![Covariance & Correlation Scatter Plot](assets/covariance_correlation.png)

```cpp
float compute_covariance(float[] x, float[] y, int len, float mean_x, float mean_y) {
    float cov_sum = 0.0;
    for (int i = 0; i < len; i = i + 1) {
        cov_sum = cov_sum + ((x[i] - mean_x) * (y[i] - mean_y));
    }
    return cov_sum / cast<float>(len);
}

float[] X = [1.0, 2.0, 3.0, 4.0, 5.0];
float[] Y = [2.1, 3.9, 6.2, 8.1, 9.8]; 
int N = 5;

// Using descriptive stats functions from above...
float mean_x = 3.0; 
float mean_y = 6.02;
float var_x = 2.0;
float var_y = 8.1976;

float covariance = compute_covariance(X, Y, N, mean_x, mean_y);
float correlation = covariance / (sqrt(var_x) * sqrt(var_y));

println(`Covariance: ${covariance}`);
println(`Pearson Correlation: ${correlation}`);
```

---

## 5. Probability Distributions

Mathematical models detailing the probabilities of specific outcomes.

![Bernouli vs Binomial vs Poisson](assets/bernouli_binomial_poisson.png)

```cpp
// 1. Bernoulli Distribution (Single trial, binary outcome)
float bernoulli_pmf(int k, float p) {
    if (k == 1) return p;
    else if (k == 0) return 1.0 - p;
    return 0.0; 
}

// 2. Binomial Distribution (Sum of independent Bernoulli trials)
int nCr(int n, int k) {
    if (k < 0 || k > n) return 0;
    if (k > n - k) k = n - k; 
    int res = 1;
    for (int i = 1; i <= k; i = i + 1) {
        res = res * (n - i + 1);
        res = res / i;
    }
    return res;
}

float binomial_pmf(int k, int n, float p) {
    float p_k = 1.0;
    for (int i = 0; i < k; i = i + 1) { p_k = p_k * p; }
    
    float p_n_k = 1.0;
    for (int i = 0; i < (n - k); i = i + 1) { p_n_k = p_n_k * (1.0 - p); }
    
    return cast<float>(nCr(n, k)) * p_k * p_n_k;
}

// 3. Poisson Distribution (Events occurring in a fixed interval)
float poisson_pmf(int k, float lambda) {
    if (k < 0) return 0.0;
    float res = exp(-lambda);
    for (int i = 1; i <= k; i = i + 1) {
        res = res * (lambda / cast<float>(i));
    }
    return res;
}

// 4. Gaussian (Normal) Distribution PDF
float gaussian_pdf(float x, float mean, float std_dev) {
    if (std_dev <= 0.0) return 0.0;
    float variance = std_dev * std_dev;
    float coeff = 1.0 / sqrt(2.0 * PI * variance);
    float exponent = -((x - mean) * (x - mean)) / (2.0 * variance);
    return coeff * exp(exponent);
}
```
![Probability Distribution Family](assets/probability_distribution_family.png)

---

## 6. Information Theory (Entropy & KL Divergence)

These functions measure the unpredictability of a distribution and the informational distance between two distributions.

![Entropy](assets/entropy.png)

```cpp
float compute_entropy(float[] p, int size) {
    float h = 0.0;
    float eps = 1e-9; // Prevent log(0)
    for (int i = 0; i < size; i = i + 1) {
        if (p[i] > 0.0) {
            h = h - (p[i] * log(p[i] + eps));
        }
    }
    return h;
}

float compute_kl_divergence(float[] p, float[] q, int size) {
    float d_kl = 0.0;
    float eps = 1e-9;
    for (int i = 0; i < size; i = i + 1) {
        if (p[i] > 0.0) {
            if (q[i] <= 0.0) return -1.0; // Invalid
            d_kl = d_kl + (p[i] * log((p[i] + eps) / (q[i] + eps)));
        }
    }
    return d_kl;
}
```

![KL Divergence](assets/kl_divergence.png)

---

## 7. Hypothesis Testing

Demonstrates a basic One-Sample Z-Test to determine if a sample mean significantly deviates from a population mean.

![Decision Boundary](assets/decision_boundary.webp)

```cpp
float population_mean = 50.0;
float population_stddev = 5.0;
float sample_mean = 52.5;
float sample_size = 30.0;

float standard_error = population_stddev / sqrt(sample_size);
float z_score = (sample_mean - population_mean) / standard_error;

println(`Calculated Z-Score: ${z_score}`);

// Alpha = 0.05
if (z_score > 1.96 || z_score < -1.96) {
    println("Result: Reject the Null Hypothesis.");
} else {
    println("Result: Fail to reject the Null Hypothesis.");
}
```

---

## 8. Sampling Methods

### A. Box-Muller Transform

Transforms uniform pseudo-random floats into standard normal distribution samples $N(0, 1)$.

![Box-Muller Transform](assets/box_muller_transform.png)

```cpp
int my_seed = 123456789;

float rand_uniform() {
    my_seed = ((1103515245 * my_seed) + 12345) & 2147483647;
    return cast<float>(my_seed) / 2147483647.0;
}

public float generate_gaussian() {
    float u1 = rand_uniform();
    float u2 = rand_uniform();
    if (u1 <= 1e-7) u1 = 1e-7;
    
    return sqrt(-2.0 * log(u1)) * cos(2.0 * PI * u2);
}
```

### B. Central Limit Theorem (CLT)

Proves that the sum of independent random variables tends toward a normal distribution.

![Central Limit Theorem](assets/central_limit_theorm.jpg)

```cpp
int my_seed = 123456789;

float rand_uniform() {
    my_seed = ((1103515245 * my_seed) + 12345) & 2147483647;
    return cast<float>(my_seed) / 2147483647.0;
}

float sample_sum(int N) {
    float sum = 0.0;
    for (int i = 0; i < N; i = i + 1) {
        sum = sum + rand_uniform();
    }
    return sum;
}

int n_variables = 12; 
println("CLT Samples (Target Mean = 6.0):");
for (int i = 0; i < 3; i = i + 1) {
    println(sample_sum(n_variables));
}
```
