# 17. Core Deep Learning Architectures

While Dense (Fully Connected) layers are mathematically universal, they are incredibly inefficient for certain types of data. An image has spatial structure; a sentence has sequential time dependency. Flattening an image or a sentence into a 1D vector destroys this structural information.

To process these complex data types, the Deep Learning community developed specialized architectures: **Convolutional Neural Networks (CNNs)** for spatial data (vision) and **Recurrent Neural Networks (RNNs)** for sequential data (text/time-series).

---

## 17.1 Convolutional Neural Networks (CNNs)

A Dense layer connects every input pixel to every output neuron, resulting in millions of parameters for a single small image. A CNN instead uses **Convolution Operations**, which slide a small, learnable filter (kernel) across the image.

### The Convolution Operation

Instead of learning a global weight matrix, a CNN learns a $K \times K$ filter (e.g., $3 \times 3$). This filter slides across the input matrix, computing the dot product between the filter and the underlying image patch.

* **Result:** The network learns local features (edges, corners) that are **translation invariant** (an eye is recognized as an eye whether it's in the top-left or bottom-right of the image).
* **Weight Sharing:** A single $3 \times 3$ filter uses only 9 parameters across the entire image, massively reducing memory overhead.

```cpp
import { Matrix } from "../../04. Matrices/code_examples/Matrix"

// Basic 2D Convolution (Stride=1, Padding=0)
public Matrix conv2d(Matrix img, Matrix kernel) {
    int out_rows = img.rows - kernel.rows + 1;
    int out_cols = img.cols - kernel.cols + 1;
    Matrix output = new Matrix(out_rows, out_cols);

    for (int i = 0; i < out_rows; i = i + 1) {
        for (int j = 0; j < out_cols; j = j + 1) {
            float sum = 0.0;
            // Dot product between Kernel and Image Patch
            for (int ki = 0; ki < kernel.rows; ki = ki + 1) {
                for (int kj = 0; kj < kernel.cols; kj = kj + 1) {
                    sum = sum + (img.get(i + ki, j + kj) * kernel.get(ki, kj));
                }
            }
            output.set(i, j, sum);
        }
    }
    return output;
}
```

### Strides & Padding

To control the size of the output feature map, we adjust two hyperparameters:

* **Stride ($S$):** How many pixels the filter shifts per step. A stride of 2 halves the spatial dimensions of the output.
* **Padding ($P$):** Adding zeros around the border of the input image so the filter can process the edges. "Same" padding ensures the output shape matches the input shape.
* **Output Shape Formula:** For an input width $W$ and filter size $K$:

$$Output = \frac{W - K + 2P}{S} + 1$$

```cpp
// Adds 'p' zeros around the border of the matrix
public Matrix apply_padding(Matrix img, int p) {
    int n_rows = img.rows + (2 * p);
    int n_cols = img.cols + (2 * p);
    Matrix padded = new Matrix(n_rows, n_cols);

    // Matrix initializes to 0.0, just copy the inner image
    for (int i = 0; i < img.rows; i = i + 1) {
        for (int j = 0; j < img.cols; j = j + 1) {
            padded.set(i + p, j + p, img.get(i, j));
        }
    }
    return padded;
}
```

### The `im2col` Algorithm

Naively writing nested `for` loops to slide a filter across an image is incredibly slow on a CPU/GPU. Modern frameworks (like PyTorch and Moksha) use the **im2col (Image to Column)** algorithm.

* `im2col` unwraps the local image patches into a massive 2D matrix.
* The filters are flattened into another 2D matrix.
* The entire convolution is then executed as a single, highly optimized **Matrix Multiplication** (GEMM), followed by a reshape.

```cpp
// Converts image patches into flattened columns for fast Matrix Multiplication
public Matrix im2col(Matrix img, int k_size) {
    int out_rows = img.rows - k_size + 1;
    int out_cols = img.cols - k_size + 1;
    int num_patches = out_rows * out_cols;
    int patch_size = k_size * k_size;

    Matrix cols = new Matrix(patch_size, num_patches);
    int patch_idx = 0;

    for (int i = 0; i < out_rows; i = i + 1) {
        for (int j = 0; j < out_cols; j = j + 1) {
            int row_idx = 0;
            for (int ki = 0; ki < k_size; ki = ki + 1) {
                for (int kj = 0; kj < k_size; kj = kj + 1) {
                    cols.set(row_idx, patch_idx, img.get(i + ki, j + kj));
                    row_idx = row_idx + 1;
                }
            }
            patch_idx = patch_idx + 1;
        }
    }
    return cols;
}
```

---

## 17.2 Pooling Layers

Pooling layers are used to progressively reduce the spatial size of the representation, reducing the amount of parameters and computation in the network. Pooling operates independently on every depth slice of the input.

### Max Pooling

Slides a window (typically $2 \times 2$ with a stride of 2) over the feature map and takes the **maximum** value in that window.

* **Why it works:** It acts as a feature selector. If an "edge" was detected strongly in a $2 \times 2$ patch, Max Pooling retains that strong signal while discarding the exact pixel location, granting the network spatial robustness.

```cpp
public Matrix max_pool_2x2(Matrix img) {
    int out_rows = img.rows / 2;
    int out_cols = img.cols / 2;
    Matrix out = new Matrix(out_rows, out_cols);

    for (int i = 0; i < out_rows; i = i + 1) {
        for (int j = 0; j < out_cols; j = j + 1) {
            float max_val = img.get(i*2, j*2);
            if (img.get(i*2+1, j*2) > max_val) max_val = img.get(i*2+1, j*2);
            if (img.get(i*2, j*2+1) > max_val) max_val = img.get(i*2, j*2+1);
            if (img.get(i*2+1, j*2+1) > max_val) max_val = img.get(i*2+1, j*2+1);
            out.set(i, j, max_val);
        }
    }
    return out;
}
```

### Average Pooling

Takes the arithmetic mean of the values in the window. Historically used in older architectures (like LeNet), it is less common today for intermediate layers but heavily used at the very end of modern networks (Global Average Pooling) to collapse spatial dimensions before the final classification layer.

```cpp
public Matrix avg_pool_2x2(Matrix img) {
    int out_rows = img.rows / 2;
    int out_cols = img.cols / 2;
    Matrix out = new Matrix(out_rows, out_cols);

    for (int i = 0; i < out_rows; i = i + 1) {
        for (int j = 0; j < out_cols; j = j + 1) {
            float sum = img.get(i*2, j*2) + img.get(i*2+1, j*2) +
                        img.get(i*2, j*2+1) + img.get(i*2+1, j*2+1);
            out.set(i, j, sum / 4.0);
        }
    }
    return out;
}
```

---

## 17.3 Recurrent Neural Networks (RNNs)

If CNNs are for space, RNNs are for time. In Sequence Modeling (predicting the next word in a sentence, or tomorrow's stock price), the input is a series of vectors: $X_1, X_2, X_3, \dots, X_t$.

### Sequence Modeling Basics

An RNN processes a sequence one step at a time. It maintains a **Hidden State** ($H_t$), which acts as the network's "memory."
At time step $t$, the RNN calculates the new hidden state using the current input $X_t$ and the *previous* hidden state $H_{t-1}$:

$$H_t = \tanh(W_{ih}X_t + W_{hh}H_{t-1} + b)$$

```cpp
import { Vector } from "../../02. Vectors/code_examples/Vector"
import { Matrix } from "../../04. Matrices/code_examples/Matrix"

// h_t = tanh(W_x*x_t + W_h*h_{t-1} + b)
public Vector rnn_step(Vector x_t, Vector h_prev, Matrix Wx, Matrix Wh, Vector b) {
    Vector wx_x = Wx.multiply_vector(x_t);
    Vector wh_h = Wh.multiply_vector(h_prev);

    Vector sum_vec = wx_x.add(wh_h).add(b);
    Vector h_t = new Vector(sum_vec.size);

    for (int i = 0; i < sum_vec.size; i = i + 1) {
        float val = sum_vec.data[i];
        float e2x = exp(2.0 * val);
        h_t.data[i] = (e2x - 1.0) / (e2x + 1.0); // tanh
    }
    return h_t;
}
```

### Vanishing & Exploding Gradients

To train an RNN, we use **Backpropagation Through Time (BPTT)**. The computational graph is "unrolled" across the entire sequence.

* Because the *same* weight matrix $W_{hh}$ is multiplied repeatedly at every time step, the gradients (via the Chain Rule) are repeatedly multiplied by $W_{hh}$.
* If the weights are slightly $< 1.0$, the gradient exponentially shrinks to $0$ (**Vanishing Gradient**). The network forgets long-term dependencies.
* If the weights are slightly $> 1.0$, the gradient exponentially grows to infinity (**Exploding Gradient**), crashing the model.

```cpp
float grad_vanish = 1.0; float w_vanish = 0.5; // Weight < 1
float grad_explode = 1.0; float w_explode = 1.5; // Weight > 1

for (int t = 0; t < 20; t = t + 1) {
    grad_vanish = grad_vanish * w_vanish;
    grad_explode = grad_explode * w_explode;
}
// Vanishing Gradient (W=0.5): 9.536743e-7 (Approaches 0)
// Exploding Gradient (W=1.5): 3325.256836 (Grows to infinity)
```

---

## 17.4 Advanced Sequence Models (LSTM & GRU)

To solve the vanishing gradient problem, the AI community invented "gated" RNNs.

### Long Short-Term Memory (LSTM)

An LSTM introduces a parallel "Cell State" ($C_t$) that acts like a conveyor belt running straight down the entire sequence. It uses neural **gates** (sigmoid layers outputting values between 0 and 1) to carefully control what information is added or removed from the cell state.

1. **Forget Gate:** Decides what information to throw away from the past.
2. **Input Gate:** Decides what new information from the current step to store.
3. **Output Gate:** Decides what parts of the Cell State to output as the new Hidden State.
Because the cell state uses *addition* instead of repeated *multiplication*, gradients flow backward much more easily.

```cpp
// Gate Weights (Simplified w_x * x + u_h * h)
float f = sigmoid((0.1 * x_t) + (0.8 * h_prev)); // Forget Gate
float i = sigmoid((0.5 * x_t) + (0.2 * h_prev)); // Input Gate
float o = sigmoid((0.3 * x_t) + (0.4 * h_prev)); // Output Gate
float c_tilde = tanh_val((0.9 * x_t) + (0.1 * h_prev)); // Candidate Cell

// Cell State Update (Additions instead of Multiplications fix vanishing grads!)
float c_new = (f * c_prev) + (i * c_tilde);

// Hidden State Update
float h_new = o * tanh_val(c_new);
```

### Gated Recurrent Unit (GRU)

A simplified, faster alternative to the LSTM.

* It combines the cell state and hidden state into a single vector.
* It merges the forget and input gates into a single **Update Gate**.
* It performs very similarly to LSTMs but requires less memory and compute.

```cpp
// GRU merges Forget and Input into a single 'Update Gate' (z)
float z = sigmoid((0.2 * x_t) + (0.5 * h_prev)); // Update Gate
float r = sigmoid((0.8 * x_t) + (0.1 * h_prev)); // Reset Gate

// Candidate Hidden State uses the reset gate on h_prev
float h_tilde = tanh_val((0.9 * x_t) + (0.3 * (r * h_prev)));

// Interpolate using Update Gate
float h_new = ((1.0 - z) * h_prev) + (z * h_tilde);
```

---

## 17.5 Encoder-Decoder & Attention Basics

For tasks like translation (English to French), the input sequence and output sequence have different lengths.

### Encoder-Decoder Models (Seq2Seq)

* **The Encoder:** An RNN processes the English sentence word by word and compresses the entire meaning into its final hidden state (the "Context Vector").
* **The Decoder:** A second RNN takes that Context Vector and generates the French translation word by word.
* **The Flaw:** The "Bottleneck Problem." Forcing a 50-word sentence into a single, fixed-size Context Vector causes massive information loss.

### Attention Basics

**Attention** solves the bottleneck problem.
Instead of only looking at the final Encoder state, the Decoder is allowed to "look back" at *all* the hidden states of the Encoder at every single step of translation.

* The model calculates an **Attention Score** (using a dot product) to figure out which English words are most relevant to the French word it is currently trying to generate.
* It then takes a weighted sum of the Encoder states, focusing intensely on the relevant words while ignoring the rest.
* *Note: The concept of Attention eventually evolved into the Transformer architecture, which completely replaced RNNs in modern AI (e.g., ChatGPT).*

```cpp
// 1. Encoder produced 3 states for "I", "love", "code"
Vector e1 = new Vector(2); e1.data = [1.0, 0.0];
Vector e2 = new Vector(2); e2.data = [0.0, 1.0];
Vector e3 = new Vector(2); e3.data = [1.0, 1.0];

// 2. Decoder is trying to generate the French word for "love"
Vector dec_state = new Vector(2); dec_state.data = [0.1, 0.9];

// 3. Compute Attention Scores using Dot Product
Vector scores = new Vector(3);
scores.data[0] = dec_state.dot(e1);
scores.data[1] = dec_state.dot(e2); // Highest match
scores.data[2] = dec_state.dot(e3);

// 4. Softmax to get probability distribution
Vector weights = new Vector(3);
softmax(scores, weights);

// 5. Calculate Dynamic Context Vector: sum(weight * enc)
Vector ctx = new Vector(2);
for (int i = 0; i < 2; i = i + 1) {
    ctx.data[i] = (weights.data[0] * e1.data[i]) +
                  (weights.data[1] * e2.data[i]) +
                  (weights.data[2] * e3.data[i]);
}
```
