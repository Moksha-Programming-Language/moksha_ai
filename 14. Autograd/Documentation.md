# 14. Autograd (Automatic Differentiation)

In modern machine learning, calculating the exact derivatives of complex functions containing billions of parameters is impossible to do by hand, and numerically approximating them (using tiny changes like $f(x+h) - f(x)$) is far too slow and inaccurate.

**Autograd** (Automatic Differentiation) solves this. By leveraging Computational Graphs, Autograd calculates exact, analytic derivatives for any arbitrary sequence of mathematical operations using the fundamental rules of calculus.

---

## 14.1 The Core Autograd Engine

To perform automatic differentiation, we extend our base Computational Graph to include `grads` arrays, `requires_grad` flags, and a `backward()` traversal function.

```cpp
// Op Codes: 0=Input, 1=Const, 2=Add, 3=Sub, 4=Mul, 5=Div, 6=Detach

public ref class AutogradGraph {
    public int[] op_types; public float[] values; public float[] grads;
    public int[] in1; public int[] in2; public float[] requires_grad;
    public int size;

    constructor(int max_nodes) {
        this.op_types = []; resize(this.op_types, max_nodes);
        this.values = []; resize(this.values, max_nodes);
        this.grads = []; resize(this.grads, max_nodes);
        this.in1 = []; resize(this.in1, max_nodes);
        this.in2 = []; resize(this.in2, max_nodes);
        this.requires_grad = []; resize(this.requires_grad, max_nodes);
        this.size = 0;
    }

    // ... [add_input, add_const, add_op implementations] ...

    public void zero_grad() {
        for(int i = 0; i < this.size; i = i + 1) this.grads[i] = 0.0;
    }

    // The core of Autograd: Reverse-Mode Traversal
    public void backward(int target_id) {
        this.grads[target_id] = 1.0; // dL/dL = 1.0

        // Process nodes in reverse topological order
        for (int i = target_id; i >= 0; i = i - 1) {
            float g = this.grads[i];
            if (g == 0.0) continue;

            int op = this.op_types[i];
            int i1 = this.in1[i]; int i2 = this.in2[i];

            // Push gradients downstream based on Local Gradients
            if (op == 2) { // Add
                if (this.requires_grad[i1] == 1.0) this.grads[i1] = this.grads[i1] + g;
                if (this.requires_grad[i2] == 1.0) this.grads[i2] = this.grads[i2] + g;
            } else if (op == 4) { // Mul
                if (this.requires_grad[i1] == 1.0) this.grads[i1] = this.grads[i1] + (g * this.values[i2]);
                if (this.requires_grad[i2] == 1.0) this.grads[i2] = this.grads[i2] + (g * this.values[i1]);
            } // (Sub and Div omitted for brevity)
        }
    }
}
```

---

## 14.2 The Core Math: Chain Rule on Graphs

The entire Autograd engine is built upon one principle from calculus: **The Chain Rule**.
If $y = f(x)$ and $z = g(y)$, then the derivative of $z$ with respect to $x$ is:

$$\frac{\partial z}{\partial x} = \frac{\partial z}{\partial y} \cdot \frac{\partial y}{\partial x}$$

When traversing the graph, a node receives an **Upstream Gradient** from the node ahead of it, multiplies it by its **Local Gradient**, and passes the **Downstream Gradient** backward.

```cpp
import { AutogradGraph } from "./AutogradGraph"

void main() {
    AutogradGraph g = new AutogradGraph(100);

    // y = x * 2
    // z = y * 3
    // dz/dx = dz/dy * dy/dx = 3 * 2 = 6

    int x = g.add_input(5.0, true);
    int c2 = g.add_const(2.0);
    int c3 = g.add_const(3.0);

    int y = g.add_op(4, x, c2); // Mul
    int z = g.add_op(4, y, c3); // Mul

    g.backward(z);

    println(`Result z: ${g.values[z]}`); // 30
    println(`Chain Rule Gradient dz/dx: ${g.grads[x]}`); // Expected 6
}
```

---

## 14.3 Modes of Automatic Differentiation

### Forward-Mode Autodiff

In Forward-mode, the gradient is calculated alongside the forward execution using Dual Numbers (Value + Epsilon). It tracks how one specific _input_ affects every single node in the graph.

```cpp
public ref class Dual {
    public float val;
    public float eps; // The derivative

    constructor(float v, float e) { this.val = v; this.eps = e; }

    public Dual add(Dual other) {
        return new Dual(this.val + other.val, this.eps + other.eps);
    }
    public Dual mul(Dual other) { // Product Rule: f'g + fg'
        return new Dual(this.val * other.val, (this.eps * other.val) + (this.val * other.eps));
    }
}

void main() {
    // f(x, y) = x * (x + y). Find df/dx (seed x.eps = 1, y.eps = 0)
    Dual x = new Dual(2.0, 1.0);
    Dual y = new Dual(3.0, 0.0);

    Dual f = x.mul(x.add(y));
    println(`Forward Mode df/dx: ${f.eps}`); // Expected: 2x + y = 7
}
```

### Reverse-Mode Autodiff (Backpropagation)

In Reverse-mode, a second pass runs _backwards_ from the output to the inputs. This is the standard for deep learning, as a single backward pass calculates the gradient of the Loss with respect to _every single parameter_ simultaneously.

```cpp
void main() {
    AutogradGraph g = new AutogradGraph(100);

    // f(x, y) = (x + y) / (x * y)
    int x = g.add_input(2.0, true);
    int y = g.add_input(4.0, true);

    int num = g.add_op(2, x, y); // x + y
    int den = g.add_op(4, x, y); // x * y
    int f = g.add_op(5, num, den); // num / den

    g.backward(f);

    println(`Reverse Mode df/dx: ${g.grads[x]}`); // Expected -0.25
    println(`Reverse Mode df/dy: ${g.grads[y]}`); // Expected -0.0625
}
```

---

## 14.4 The Mechanics of Backpropagation

### Computational Tapes (Wengert Lists)

How does a dynamic framework (like PyTorch) remember the graph to run it backward? As the forward pass executes, every operation records what it did onto a sequential "tape".

```cpp
void main() {
    AutogradGraph tape = new AutogradGraph(100);
    int a = tape.add_input(2.0, true);
    int b = tape.add_input(3.0, true);
    int c = tape.add_op(2, a, b); // Add
    int d = tape.add_op(4, c, a); // Mul

    println("Computational Tape Recorded:");
    for (int i = 0; i < tape.size; i = i + 1) {
        println(`Node ${i} | Op: ${tape.op_types[i]} | Val: ${tape.values[i]} | In1: ${tape.in1[i]} | In2: ${tape.in2[i]}`);
    }
}
```

### Shared Node Gradient Accumulation

If a single tensor is used in multiple operations, the gradients flowing backward from all branches must be **summed together** at the parent node.

```cpp
void main() {
    AutogradGraph g = new AutogradGraph(100);

    // f = (x * 2) + (x * 3) -> f = 5x
    int x = g.add_input(2.0, true);
    int c2 = g.add_const(2.0);
    int c3 = g.add_const(3.0);

    int b1 = g.add_op(4, x, c2); // branch 1
    int b2 = g.add_op(4, x, c3); // branch 2
    int f = g.add_op(2, b1, b2); // sum

    g.backward(f);
    println(`Shared Node Gradient df/dx: ${g.grads[x]}`); // Expected 5.0
}
```

### The Vector-Jacobian Product (VJP)

During backpropagation, we don't need the massive Jacobian matrix. The VJP multiplies the upstream gradient vector by the Jacobian efficiently. $\text{VJP} = v^T \cdot J$.

```cpp
import { Vector } from "../../02. Vectors/code_examples/Vector"
import { Matrix } from "../../04. Matrices/code_examples/Matrix"

void main() {
    // VJP for a layer: y = W * x -> dL/dx = W^T * v
    Matrix W = new Matrix(3, 2);
    W.set(0,0, 1.0); W.set(0,1, 2.0);
    W.set(1,0, 3.0); W.set(1,1, 4.0);
    W.set(2,0, 5.0); W.set(2,1, 6.0);

    Vector v = new Vector(3); // Upstream gradient dL/dy
    v.data = [0.1, 0.5, 0.2];

    Matrix W_T = W.transpose();
    Vector down_grad = W_T.multiply_vector(v);

    println(`dL/dx (VJP): [${down_grad.data[0]}, ${down_grad.data[1]}]`);
}
```

---

## 14.5 Advanced Memory & Optimization

### Gradient Accumulation

If a model is too large for GPU VRAM, you run multiple smaller forward/backward passes without calling `zero_grad()`. The gradients accumulate across micro-batches before taking an optimization step.

```cpp
void main() {
    AutogradGraph g = new AutogradGraph(100);
    int x = g.add_input(2.0, true);
    int c = g.add_const(3.0);

    // Simulated multiple batches (not calling zero_grad)
    for (int batch = 0; batch < 3; batch = batch + 1) {
        int f = g.add_op(4, x, c); // f = x * 3
        g.backward(f);
    }

    // Each pass adds a gradient of 3.0 to x.
    println(`Gradient of x after 3 accumulated batches: ${g.grads[x]}`); // Expected 9.0
}
```

### Gradient Checkpointing (Activation Recomputation)

To save memory during training, intermediate activations are deleted during the forward pass and quickly recomputed right before they are needed in the backward pass.

```cpp
void main() {
    AutogradGraph g = new AutogradGraph(100);
    int x = g.add_input(2.0, true);
    int c = g.add_const(5.0);

    int hidden = g.add_op(4, x, c);
    g.values[hidden] = 0.0; // Simulated checkpointing: Delete intermediate

    // Recompute hidden state instantly before backward pass
    g.values[hidden] = g.values[x] * g.values[c];
    g.backward(hidden);

    println(`Gradient successful: ${g.grads[x]}`); // Expected 5.0
}
```

### Detaching and Stop Gradients

You can explicitly block gradient flow using `.detach()` operations or by marking specific inputs with `requires_grad = false` (e.g., freezing pre-trained layers).

```cpp
void main() {
    AutogradGraph g = new AutogradGraph(100);

    // z = detach(x) * y
    int x = g.add_input(2.0, true);
    int y = g.add_input(3.0, true);

    int detached_x = g.add_op(6, x, -1); // Op 6 is Detach (Stop Gradient)
    int z = g.add_op(4, detached_x, y);

    g.backward(z);
    println(`Gradient dL/dy: ${g.grads[y]} (Flows normally)`);
    println(`Gradient dL/dx: ${g.grads[x]} (Stopped by Detach!)`); // 0.0
}
```

---

## 14.6 Putting It All Together: End-to-End Optimization

Here is a full training loop using our Autograd engine to optimize a parameter `x` using Gradient Descent.

```cpp
void main() {
    AutogradGraph g = new AutogradGraph(1000);

    // Find the minimum of f(x) = (x - 4)^2
    int x = g.add_input(0.0, true); // Start guess at 0.0
    int target = g.add_const(4.0);
    float lr = 0.1;

    for (int epoch = 0; epoch < 10; epoch = epoch + 1) {
        int diff = g.add_op(3, x, target);  // x - 4
        int loss = g.add_op(4, diff, diff); // (x - 4)^2

        g.zero_grad();
        g.backward(loss); // Autograd computes dLoss/dx

        // Gradient Descent Step
        g.values[x] = g.values[x] - (lr * g.grads[x]);

        if (epoch % 2 == 0) {
            println(`Epoch ${epoch} | Loss: ${g.values[loss]} | x: ${g.values[x]}`);
        }
    }
    println(`Final Optimized x: ${g.values[x]}`); // Converges toward 4.0
}
```
