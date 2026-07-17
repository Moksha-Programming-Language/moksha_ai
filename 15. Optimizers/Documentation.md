# 15. Optimizers

While Autograd (Chapter 14) computes the gradients, **Optimizers** are the algorithms that actually *use* those gradients to update the model's weights. The goal of an optimizer is to navigate the high-dimensional loss landscape and find the global (or a "good enough" local) minimum as quickly and stably as possible.

This chapter covers the evolution of optimization algorithms, from basic Gradient Descent to modern adaptive methods like AdamW, alongside critical training stabilization strategies.

---

## 15.1 Gradient Descent & Batching Strategies

At its core, gradient descent updates a parameter $\theta$ by taking a step in the opposite direction of the gradient $\nabla L$, scaled by a learning rate $\eta$:

$$\theta_{t+1} = \theta_t - \eta \nabla L(\theta_t)$$

The primary difference between standard descent algorithms is *how much data* is used to compute $\nabla L$ before taking a step.

### Batch Gradient Descent

Computes the gradient using the **entire training dataset**.

* **Pros:** Produces a highly accurate, stable gradient pointing directly toward the local minimum.
* **Cons:** Extremely slow. Cannot fit into GPU memory for large datasets.

```cpp
import { Vector } from "../../02. Vectors/code_examples/Vector"

void main() {
    int dataset_size = 4;
    Vector x = new Vector(dataset_size); x.data = [1.0, 2.0, 3.0, 4.0];
    Vector y = new Vector(dataset_size); y.data = [2.0, 4.0, 6.0, 8.0]; // y = 2x
    
    float w = 0.0; // Learnable parameter
    float lr = 0.05;
    
    for (int epoch = 1; epoch <= 3; epoch = epoch + 1) {
        float batch_gradient_sum = 0.0;
        
        // 1. Accumulate over entire batch
        for (int i = 0; i < dataset_size; i = i + 1) {
            float pred = w * x.data[i];
            float error = pred - y.data[i];
            float grad = 2.0 * error * x.data[i]; // d(MSE)/dw
            batch_gradient_sum = batch_gradient_sum + grad;
        }
        
        // 2. Average the gradient
        float avg_grad = batch_gradient_sum / cast<float>(dataset_size);
        
        // 3. Take ONE step
        w = w - (lr * avg_grad);
        println(`Epoch ${epoch} | BGD Weight: ${w}`);
    }
}
```

### Stochastic Gradient Descent (SGD)

Computes the gradient and updates the weights using a **single data point** at a time.

* **Pros:** Very fast updates. The high noise can help the model "bounce" out of shallow local minima.
* **Cons:** The path to the minimum is extremely erratic.

```cpp
void main() {
    int dataset_size = 4;
    Vector x = new Vector(dataset_size); x.data = [1.0, 2.0, 3.0, 4.0];
    Vector y = new Vector(dataset_size); y.data = [2.0, 4.0, 6.0, 8.0];
    
    float w = 0.0;
    float lr = 0.05;
    
    for (int epoch = 1; epoch <= 1; epoch = epoch + 1) {
        for (int i = 0; i < dataset_size; i = i + 1) {
            float pred = w * x.data[i];
            float error = pred - y.data[i];
            float grad = 2.0 * error * x.data[i];
            
            // Take IMMEDIATE step per data point
            w = w - (lr * grad);
            println(`Point ${i} | SGD Weight: ${w}`);
        }
    }
}
```

### Mini-batch Gradient Descent

The industry standard. Computes the gradient over a small subset of the data (e.g., 32, 64, or 256 samples).

* **The Sweet Spot:** Smooths out the extreme noise of pure SGD while allowing for highly efficient parallel matrix multiplication on GPUs.

```cpp
void main() {
    int dataset_size = 4;
    Vector x = new Vector(dataset_size); x.data = [1.0, 2.0, 3.0, 4.0];
    Vector y = new Vector(dataset_size); y.data = [2.0, 4.0, 6.0, 8.0];
    
    float w = 0.0;
    float lr = 0.05;
    int batch_size = 2; // Mini-batch
    
    for (int i = 0; i < dataset_size; i = i + batch_size) {
        float batch_grad_sum = 0.0;
        int items_in_batch = 0;
        
        // Process a chunk of the data
        for (int j = i; j < i + batch_size; j = j + 1) {
            float pred = w * x.data[j];
            float error = pred - y.data[j];
            batch_grad_sum = batch_grad_sum + (2.0 * error * x.data[j]);
            items_in_batch = items_in_batch + 1;
        }
        
        float avg_grad = batch_grad_sum / cast<float>(items_in_batch);
        w = w - (lr * avg_grad);
        println(`Mini-batch end | Weight: ${w}`);
    }
}
```

---

## 15.2 Momentum-Based Methods

Vanilla SGD struggles when navigating "ravines". Momentum algorithms solve this by accumulating a velocity vector.

### Momentum

Takes an Exponential Moving Average (EMA) of *past* gradients, acting like a ball rolling down a hill.

* **Math:** $v_t = \beta v_{t-1} + (1 - \beta) \nabla L$

```cpp
// Velocity = (beta * Velocity) + (1 - beta) * grad
public void momentum_step(Vector w, Vector grad, Vector velocity, float lr, float beta) {
    for (int i = 0; i < w.size; i = i + 1) {
        velocity.data[i] = (beta * velocity.data[i]) + ((1.0 - beta) * grad.data[i]);
        w.data[i] = w.data[i] - (lr * velocity.data[i]);
    }
}
```

### Nesterov Momentum (NAG)

Nesterov first jumps in the direction of the momentum, and *then* calculates the gradient at that "lookahead" position to make a correction, preventing the optimizer from overshooting the minimum.

```cpp
// 1. Calculate the lookahead position: w - beta * v
public void compute_lookahead(Vector w, Vector v, Vector lookahead, float beta) {
    for (int i = 0; i < w.size; i = i + 1) {
        lookahead.data[i] = w.data[i] - (beta * v.data[i]);
    }
}

// 2. Update velocity and weights using the gradient calculated AT the lookahead
public void nesterov_update(Vector w, Vector grad_at_lookahead, Vector v, float lr, float beta) {
    for (int i = 0; i < w.size; i = i + 1) {
        v.data[i] = (beta * v.data[i]) + ((1.0 - beta) * grad_at_lookahead.data[i]);
        w.data[i] = w.data[i] - (lr * v.data[i]);
    }
}
```

---

## 15.3 Adaptive Learning Rate Methods

Adaptive optimizers assign a custom, dynamic learning rate to *each individual parameter*.

### AdaGrad

Divides the learning rate by the square root of the sum of all historical squared gradients.

* **Flaw:** The denominator constantly grows, causing the learning rate to eventually shrink to zero.

```cpp
public void adagrad_step(Vector w, Vector grad, Vector sum_sq, float lr) {
    float eps = 1e-8;
    for (int i = 0; i < w.size; i = i + 1) {
        float g = grad.data[i];
        sum_sq.data[i] = sum_sq.data[i] + (g * g); // Accumulate squares
        
        float adapted_lr = lr / (sqrt(sum_sq.data[i]) + eps);
        w.data[i] = w.data[i] - (adapted_lr * g);
    }
}
```

### RMSProp

Fixes AdaGrad by using an **Exponential Moving Average** of squared gradients, "forgetting" the very distant past.

```cpp
public void rmsprop_step(Vector w, Vector grad, Vector v, float lr, float beta) {
    float eps = 1e-8;
    for (int i = 0; i < w.size; i = i + 1) {
        float g = grad.data[i];
        // Exponential Moving Average of squared gradients
        v.data[i] = (beta * v.data[i]) + ((1.0 - beta) * (g * g));
        
        float adapted_lr = lr / (sqrt(v.data[i]) + eps);
        w.data[i] = w.data[i] - (adapted_lr * g);
    }
}
```

### Adam (Adaptive Moment Estimation)

Combines **Momentum** (First Moment) and **RMSProp** (Second Moment) with bias correction.

```cpp
public float power(float base, float exp_val) { return exp(exp_val * log(base)); }

public void adam_step(Vector w, Vector grad, Vector m, Vector v, int t, float lr, float b1, float b2) {
    float eps = 1e-8;
    float ft = cast<float>(t);
    
    // O(1) bias correction factors using exponentiation
    float b1_t = power(b1, ft);
    float b2_t = power(b2, ft);
    
    for (int i = 0; i < w.size; i = i + 1) {
        float g = grad.data[i];
        
        m.data[i] = (b1 * m.data[i]) + ((1.0 - b1) * g); // First moment
        v.data[i] = (b2 * v.data[i]) + ((1.0 - b2) * (g * g)); // Second moment
        
        float m_hat = m.data[i] / (1.0 - b1_t);
        float v_hat = v.data[i] / (1.0 - b2_t);
        
        w.data[i] = w.data[i] - (lr * m_hat / (sqrt(v_hat) + eps));
    }
}
```

### AdamW

Decouples L2 regularization (Weight Decay) from the gradient update step, providing superior generalization. It is the standard for modern Transformers.

```cpp
// AdamW completely decouples weight decay from the gradient update computation
public void adamw_step(Vector w, Vector grad, Vector m, Vector v, int t, float lr, float b1, float b2, float weight_decay) {
    float eps = 1e-8; float ft = cast<float>(t);
    
    float b1_t = power(b1, ft); float b2_t = power(b2, ft);
    
    for (int i = 0; i < w.size; i = i + 1) {
        // 1. Apply decoupled weight decay directly to the weight
        w.data[i] = w.data[i] - (lr * weight_decay * w.data[i]);
        
        // 2. Standard Adam updates using unmodified gradients
        float g = grad.data[i];
        m.data[i] = (b1 * m.data[i]) + ((1.0 - b1) * g);
        v.data[i] = (b2 * v.data[i]) + ((1.0 - b2) * (g * g));
        
        float m_hat = m.data[i] / (1.0 - b1_t);
        float v_hat = v.data[i] / (1.0 - b2_t);
        
        w.data[i] = w.data[i] - (lr * m_hat / (sqrt(v_hat) + eps));
    }
}
```

---

## 15.4 Regularization & Stability

### Learning Rates

* **Too high:** The model overshoots the minimum and diverges.
* **Too low:** The model learns too slowly or gets stuck.

```cpp
public float test_learning_rate(float lr) {
    float w = 10.0;
    for (int step = 0; step < 10; step = step + 1) {
        float grad = 2.0 * w; // f(w) = w^2
        w = w - (lr * grad);
    }
    return w;
}
// 0.1 -> Smoothly reaches 0
// 0.001 -> Barely moves
// 1.05 -> Explodes towards infinity
```

### Weight Decay (L2 Regularization)

Adds a small penalty to the loss function based on the squared magnitude of the weights to prevent overfitting.

```cpp
public void gd_with_l2_regularization(Vector w, Vector grad, float lr, float lambda) {
    for (int i = 0; i < w.size; i = i + 1) {
        // L2 Regularization adds lambda * w to the gradient
        float penalized_grad = grad.data[i] + (lambda * w.data[i]);
        w.data[i] = w.data[i] - (lr * penalized_grad);
    }
}
```

### Gradient Clipping

Calculates the global norm of all gradients. If the norm exceeds a threshold, all gradients are proportionately scaled down, preventing "exploding" gradients.

```cpp
public void clip_gradients_by_norm(Vector grad, float max_norm) {
    float sum_sq = 0.0;
    for (int i = 0; i < grad.size; i = i + 1) {
        sum_sq = sum_sq + (grad.data[i] * grad.data[i]);
    }
    float norm = sqrt(sum_sq);
    
    if (norm > max_norm) {
        float scale = max_norm / norm;
        for (int i = 0; i < grad.size; i = i + 1) {
            grad.data[i] = grad.data[i] * scale;
        }
    }
}
```

---

## 15.5 Advanced Scheduling

Keeping the learning rate constant throughout training is sub-optimal.

### Learning Rate Scheduling

* **Step Decay:** Drops the learning rate by a factor at specific epochs.
* **Cosine Annealing:** Smoothly decreases the learning rate following a cosine curve.

```cpp
// Drops LR by a factor at specific epochs
public float step_decay(float initial_lr, float drop_factor, int epoch, int drop_every) {
    int drops = epoch / drop_every;
    float lr = initial_lr;
    for(int i=0; i<drops; i=i+1) lr = lr * drop_factor;
    return lr;
}

// Smoothly decays LR to 0 over T_max epochs
public float cosine_annealing(float initial_lr, int epoch, int T_max) {
    float fraction = cast<float>(epoch) / cast<float>(T_max);
    return initial_lr * 0.5 * (1.0 + cos(PI * fraction));
}
```

### Warmup Strategies

At step 0, gradients can be massive. **Linear Warmup** starts the learning rate at $0.0$ and linearly increases it until it reaches the target maximum, preventing immediate divergence.

```cpp
// Linearly scales LR from 0 to target_lr over warmup_steps
public float get_warmed_up_lr(int current_step, int warmup_steps, float target_lr) {
    if (current_step >= warmup_steps) return target_lr;
    
    float fraction = cast<float>(current_step) / cast<float>(warmup_steps);
    return target_lr * fraction;
}
```
