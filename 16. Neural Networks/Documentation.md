# 16. Neural Networks

In the previous chapters, we built the foundational mathematical engines: **Tensors** to hold multidimensional data, **Computational Graphs** and **Autograd** to calculate derivatives, and **Optimizers** to update variables.

A **Neural Network** is simply the orchestration of these engines into structured, stacked layers of mathematical operations designed to recognize patterns.

---

## 16.1 Core Building Blocks

### Perceptrons

The Perceptron is the fundamental unit (or "neuron") of a neural network. It takes multiple inputs, multiplies them by learnable weights, adds a bias, and passes the result through an activation function.

* **Math:** $y = f(\sum (w_i \cdot x_i) + b)$

```cpp
public float perceptron_forward(Vector x, Vector w, float b) {
    float sum = 0.0;
    for (int i = 0; i < x.size; i = i + 1) {
        sum = sum + (x.data[i] * w.data[i]);
    }
    return sum + b;
}
```

### Dense (Linear) Layers

A Dense layer (also called a Fully Connected or Linear layer) is simply a collection of perceptrons operating in parallel. Every input is connected to every output.
In a modern framework, we do not use `for` loops for individual perceptrons. We use heavily optimized Matrix Multiplication (Tensor Contraction).

* **Math:** $Y = X \cdot W^T + B$
* $X$ is the input batch of shape `(Batch, In_Features)`
* $W$ is the weight matrix of shape `(Out_Features, In_Features)`
* $B$ is the bias vector of shape `(Out_Features)`

```cpp
public Vector dense_forward(Vector x, Matrix W, Vector B) {
    // W is shape (ot_features, in_features)
    int ot_features = W.rows;
    int in_features = W.cols;

    Vector y = new Vector(ot_features);
    for (int i = 0; i < ot_features; i = i + 1) {
        float sum = 0.0;
        for (int j = 0; j < in_features; j = j + 1) {
            sum = sum + (W.get(i, j) * x.data[j]);
        }
        y.data[i] = sum + B.data[i];
    }
    return y;
}
```

---

## 16.2 Activation Functions

Without activation functions, a neural network—no matter how many layers deep—would collapse mathematically into a single linear transformation ($W_1 \cdot W_2 \cdot W_3 = W_{combined}$). Activation functions inject **non-linearity**, allowing the network to learn complex, curved boundaries.

### ReLU (Rectified Linear Unit)

The default activation function for deep learning. It simply zeroes out negative numbers.

* **Math:** $f(x) = \max(0, x)$
* **Pros:** Extremely fast to compute, prevents vanishing gradients.
* **Cons:** "Dying ReLU" problem—if a neuron outputs a large negative number, its gradient becomes exactly $0$, and it may never recover.

```cpp
public void relu(Vector x, Vector ot) {
    for (int i = 0; i < x.size; i = i + 1) {
        if (x.data[i] > 0.0) ot.data[i] = x.data[i];
        else ot.data[i] = 0.0;
    }
}
```

### Leaky ReLU

Fixes the "Dying ReLU" problem by allowing a tiny, non-zero gradient when the input is negative.

* **Math:** $f(x) = \max(0.01x, x)$

```cpp
public void leaky_relu(Vector x, Vector ot) {
    for (int i = 0; i < x.size; i = i + 1) {
        if (x.data[i] > 0.0) ot.data[i] = x.data[i];
        else ot.data[i] = 0.01 * x.data[i];
    }
}
```

### GELU (Gaussian Error Linear Unit)

The standard activation function used in modern Transformers (like GPT and BERT). It is a smoother, probabilistic version of ReLU.

* **Math:** $f(x) = x \cdot \Phi(x)$ (where $\Phi(x)$ is the cumulative distribution function of the standard normal distribution).

```cpp
public void gelu(Vector x, Vector ot) {
    float sqrt_2_over_pi = sqrt(2.0 / PI);
    for (int i = 0; i < x.size; i = i + 1) {
        float val = x.data[i];
        float cube = val * val * val;
        float inner = sqrt_2_over_pi * (val + 0.044715 * cube);

        // tanh(x) = (exp(2x) - 1) / (exp(2x) + 1)
        float e2x = exp(2.0 * inner);
        float tanh_val = (e2x - 1.0) / (e2x + 1.0);

        ot.data[i] = 0.5 * val * (1.0 + tanh_val);
    }
}
```

### Sigmoid

Squeezes all inputs into a strict range between $0$ and $1$.

* **Math:** $f(x) = \frac{1}{1 + e^{-x}}$
* **Use:** Historically used for hidden layers, but now mostly used strictly at the final output layer for binary classification (predicting probabilities).


```cpp
public void sigmoid(Vector x, Vector ot) {
    for (int i = 0; i < x.size; i = i + 1) {
        ot.data[i] = 1.0 / (1.0 + exp(-x.data[i]));
    }
}
```

### Tanh (Hyperbolic Tangent)

Squeezes inputs into a range between $-1$ and $1$. It is zero-centered, making it better for hidden layers than Sigmoid.

* **Math:** $f(x) = \tanh(x) = \frac{e^x - e^{-x}}{e^x + e^{-x}}$

```cpp
public void tanh(Vector x, Vector ot) {
    for (int i = 0; i < x.size; i = i + 1) {
        float e2x = exp(2.0 * x.data[i]);
        ot.data[i] = (e2x - 1.0) / (e2x + 1.0);
    }
}
```

### Softmax

Used exclusively at the final layer of a network for multi-class classification. It converts a vector of raw scores (logits) into a normalized probability distribution where all elements sum to $1.0$.

* **Math:** $f(x_i) = \frac{e^{x_i}}{\sum e^{x_j}}$

```cpp
public void softmax(Vector logits, Vector probs) {
    // 1. Find max for numerical stability
    float max_val = logits.data[0];
    for (int i = 1; i < logits.size; i = i + 1) {
        if (logits.data[i] > max_val) max_val = logits.data[i];
    }

    // 2. Exponentiate and sum
    float sum_exp = 0.0;
    for (int i = 0; i < logits.size; i = i + 1) {
        probs.data[i] = exp(logits.data[i] - max_val);
        sum_exp = sum_exp + probs.data[i];
    }

    // 3. Normalize
    for (int i = 0; i < logits.size; i = i + 1) {
        probs.data[i] = probs.data[i] / sum_exp;
    }
}
```

---

## 16.3 Loss Functions

The Loss function defines the "goal" of the neural network by quantifying how far off the predictions are from the true targets.

### MSE (Mean Squared Error)

Used for **Regression** tasks (predicting continuous continuous numbers, like a stock price or temperature).

* Heavily penalizes large errors because the difference is squared.
* **Math:** $L = \frac{1}{n} \sum (y - \hat{y})^2$

```cpp
public float mse_loss(Vector y_true, Vector y_pred) {
    float sum_sq = 0.0;
    for (int i = 0; i < y_true.size; i = i + 1) {
        float diff = y_true.data[i] - y_pred.data[i];
        sum_sq = sum_sq + (diff * diff);
    }
    return sum_sq / cast<float>(y_true.size);
}
```

### Cross Entropy

Used for **Classification** tasks (predicting categories, like "Cat" vs "Dog"). It measures the difference between two probability distributions.

* It logarithmically penalizes confident but incorrect predictions. If the network is 99% confident in the wrong answer, the loss explodes towards infinity.
* **Math:** $L = - \sum y \cdot \log(\hat{y})$

```cpp
public float cross_entropy_loss(Vector y_true, Vector y_prob) {
    float loss = 0.0;
    float eps = 1e-15; // Prevent log(0)
    for (int i = 0; i < y_true.size; i = i + 1) {
        float prob = y_prob.data[i];
        if (prob < eps) prob = eps;
        loss = loss - (y_true.data[i] * log(prob));
    }
    return loss;
}
```

---

## 16.4 Training Mechanics

Training a neural network requires orchestrating the graph we built in the previous chapters.

### Forward Propagation

The process of passing input data $X$ through the stacked Dense layers and Activation functions to produce a prediction $\hat{y}$, and eventually calculating the scalar Loss. In a static graph, this is evaluating the operations topologically.

```cpp
import { Vector } from "../../02. Vectors/code_examples/Vector"
import { Matrix } from "../../04. Matrices/code_examples/Matrix"
import { dense_forward } from "./02_dense_layer"
import { relu } from "./03_relu_activation"
import { softmax } from "./08_softmax_activation"

// We simulate a 2-Layer Neural Network Forward Pass manually
// X -> Dense1 -> ReLU -> Dense2 -> Softmax
void main() {
    // Input (e.g., 2 features)
    Vector X = new Vector(2); X.data = [0.5, -0.2];

    // Layer 1
    Matrix W1 = new Matrix(3, 2); // 3 Hidden Neurons
    W1.set(0,0, 0.8); W1.set(0,1, 0.2);
    W1.set(1,0, -0.5); W1.set(1,1, 0.9);
    W1.set(2,0, 0.1); W1.set(2,1, 0.1);
    Vector B1 = new Vector(3); B1.data = [0.1, 0.0, -0.1];

    // Layer 2
    Matrix W2 = new Matrix(2, 3); // 2 otput Classes
    W2.set(0,0, 1.2); W2.set(0,1, -0.4); W2.set(0,2, 0.5);
    W2.set(1,0, -0.8); W2.set(1,1, 1.5); W2.set(1,2, -0.2);
    Vector B2 = new Vector(2); B2.data = [0.0, 0.0];

    // --- FORWARD PASS ---
    // 1. Z1 = W1*X + B1
    Vector Z1 = dense_forward(X, W1, B1);

    // 2. A1 = ReLU(Z1)
    Vector A1 = new Vector(3);
    relu(Z1, A1);

    // 3. Z2 = W2*A1 + B2 (Logits)
    Vector Z2 = dense_forward(A1, W2, B2);

    // 4. otput = Softmax(Z2)
    Vector ot = new Vector(2);
    softmax(Z2, ot);

    println(`Network Prediction Probabilities: [${ot.data[0]}, ${ot.data[1]}]`);
}
```

### Backpropagation

Once the Loss is calculated, we trigger the Autograd engine. The engine reverses through the computational tape, applying the Chain Rule to calculate $\frac{\partial Loss}{\partial Weight}$ for every parameter in the network. The Optimizer then steps the weights downward.

```cpp
import { AutogradGraph } from "../../14. Autograd/code_examples/AutogradGraph"

void main() {
    AutogradGraph g = new AutogradGraph(100);

    // A single linear neuron predicting: z = w * x
    // Loss = (z - Target)^2
    int x = g.add_input(2.0, false);
    int w = g.add_input(0.5, true); // Learnable weight
    int target = g.add_const(3.0);

    // Forward Pass
    int z = g.add_op(4, w, x);          // z = w * x (Prediction)
    int diff = g.add_op(3, z, target);  // diff = z - target
    int loss = g.add_op(4, diff, diff); // MSE equivalent

    // Backward Pass
    g.backward(loss);

    println(`Loss: ${g.values[loss]}`);
    println(`Gradient dL/dw: ${g.grads[w]}`);

    // Optimizer step
    float lr = 0.1;
    g.values[w] = g.values[w] - (lr * g.grads[w]);
    println(`Updated Weight: ${g.values[w]}`);
}
```

---

## 16.5 Initialization & Stability

As networks get deeper (e.g., 50+ layers), the gradients and activations tend to either explode to infinity or vanish to zero. Deep learning requires stabilization techniques.

### Weight Initialization

You cannot initialize all weights to zero. If you do, every neuron computes the same output, receives the exact same gradient, and learns the exact same feature (Symmetry Breaking failure).

* **Xavier (Glorot) Initialization:** Samples weights from a normal distribution scaled by $\sqrt{\frac{2}{In + Out}}$. Best for Sigmoid/Tanh activations.
* **He (Kaiming) Initialization:** Scaled by $\sqrt{\frac{2}{In}}$. Best for ReLU activations.

```cpp
// Calculates the standard deviation boundaries for initialization
public float get_xavier_std(int fan_in, int fan_ot) {
    return sqrt(2.0 / cast<float>(fan_in + fan_ot));
}

public float get_he_std(int fan_in) {
    return sqrt(2.0 / cast<float>(fan_in));
}
```

### Batch Normalization

Normalizes the activations of a layer across the **Batch** dimension.

* Subtracts the batch mean and divides by the batch standard deviation, then applies learnable `scale` ($\gamma$) and `shift` ($\beta$) parameters.
* **Result:** Allows for much higher learning rates and significantly faster convergence in Convolutional Neural Networks (CNNs).

```cpp
import { Matrix } from "../../04. Matrices/code_examples/Matrix"
import { Vector } from "../../02. Vectors/code_examples/Vector"

void main() {
    // Activations of shape (Batch=3, Features=4)
    Matrix A = new Matrix(3, 4);
    A.set(0,0, 1.0); A.set(0,1, 2.0); A.set(0,2, 3.0); A.set(0,3, 4.0);
    A.set(1,0, 5.0); A.set(1,1, 6.0); A.set(1,2, 7.0); A.set(1,3, 8.0);
    A.set(2,0, 9.0); A.set(2,1, 10.0); A.set(2,2, 11.0); A.set(2,3, 12.0);

    println("--- Batch Normalization ---");
    // Normalizes vertically (per feature, across all 3 batch samples)
    for (int f = 0; f < 4; f = f + 1) {
        float mean = (A.get(0,f) + A.get(1,f) + A.get(2,f)) / 3.0;
        println(`Feature ${f} Mean: ${mean}`);
    }
}
```

### Layer Normalization

Normalizes the activations across the **Feature** dimension independently for every single item in the batch.

* **Result:** Standard for Sequential and Transformer models (where Batch Norm fails due to varying sequence lengths).

```cpp
import { Matrix } from "../../04. Matrices/code_examples/Matrix"
import { Vector } from "../../02. Vectors/code_examples/Vector"

void main() {
    // Activations of shape (Batch=3, Features=4)
    Matrix A = new Matrix(3, 4);
    A.set(0,0, 1.0); A.set(0,1, 2.0); A.set(0,2, 3.0); A.set(0,3, 4.0);
    A.set(1,0, 5.0); A.set(1,1, 6.0); A.set(1,2, 7.0); A.set(1,3, 8.0);
    A.set(2,0, 9.0); A.set(2,1, 10.0); A.set(2,2, 11.0); A.set(2,3, 12.0);

    println("--- Layer Normalization ---");
    // Normalizes horizontally (per sample, across all 4 features)
    for (int b = 0; b < 3; b = b + 1) {
        float mean = (A.get(b,0) + A.get(b,1) + A.get(b,2) + A.get(b,3)) / 4.0;
        println(`Sample ${b} Mean: ${mean}`);
    }
}
```

### Dropout

A powerful regularization technique to prevent overfitting.

* During the forward pass, Dropout randomly sets a percentage (e.g., $20\%$) of the layer's activations to $0$.
* It forces the network to distribute its learning across all neurons rather than relying on a few "memorized" pathways. (Dropout is turned *off* during inference/testing).

### Residual Connections Basics

Invented by the creators of ResNet, this is arguably the most important architectural breakthrough in deep learning.

* Instead of passing $x$ through a layer to get $y = Layer(x)$, a residual connection adds the original input back to the output:
**Math:** $y = Layer(x) + x$
* **Why it works:** During backpropagation, the gradient flows directly through the `+ x` addition (since the derivative of $x$ is $1$). This creates an "express highway" for gradients, allowing them to travel backward through hundreds of layers without vanishing.

```cpp
import { Vector } from "../../02. Vectors/code_examples/Vector"

// Simulates a complex nonlinear layer
public void block_forward(Vector x, Vector ot) {
    for (int i = 0; i < x.size; i = i + 1) {
        // e.g., Layer(x) = ReLU(W*x)
        ot.data[i] = x.data[i] * 0.5; // Arbitrary transformation
    }
}

void main() {
    Vector x = new Vector(3); x.data = [2.0, 4.0, 6.0];
    Vector layer_ot = new Vector(3);
    Vector final_ot = new Vector(3);

    // 1. Pass through layer
    block_forward(x, layer_ot);

    // 2. Add Residual Connection: ot = Layer(x) + x
    for (int i = 0; i < 3; i = i + 1) {
        final_ot.data[i] = layer_ot.data[i] + x.data[i];
    }

    println(`Original Input: [${x.data[0]}, ${x.data[1]}, ${x.data[2]}]`);
    println(`Layer otput:   [${layer_ot.data[0]}, ${layer_ot.data[1]}, ${layer_ot.data[2]}]`);
    println(`Residual ot:   [${final_ot.data[0]}, ${final_ot.data[1]}, ${final_ot.data[2]}]`);
}
```
