# 6. Calculus

If Linear Algebra is the study of data structures and transformations, **Calculus** is the study of *continuous change* and *optimization*. In Artificial Intelligence, calculus is the engine of learning. Neural networks learn by mapping a landscape of errors (the loss landscape) and using calculus to find the quickest path to the bottom (the minimum error).

In systems programming and compiler engineering, calculus also dictates how we approximate complex mathematical functions (like $e^x$ or $tanh$) down to raw hardware additions and multiplications.

---

## 6.1 Limits and Continuity

At its core, calculus is built on the concept of the **Limit**—what happens to a function $f(x)$ as $x$ gets infinitely close to a specific value. A function is **Continuous** if small changes in the input produce predictably small changes in the output, with no sudden jumps.

In deep learning, we require our activation functions and loss functions to be (mostly) continuous and differentiable. If a network's loss function has sudden, discontinuous jumps, gradient-based optimization will fail.

![Limits and Continuity](assets/linear_continuous.jpg)

---

## 6.2 Derivatives & Numerical Differentiation

A **Derivative** measures the instantaneous rate of change of a function. It answers the question: *If I tweak this weight by a tiny amount, exactly how much will the output change?*

$$f'(x) = \lim_{h \to 0} \frac{f(x + h) - f(x)}{h}$$

While AI frameworks use Automatic Differentiation (AutoDiff) to compute exact derivatives symbolically, the mathematical foundation is rooted in finite differences.

![Tangent Line](assets/tangent_line.jpg)

```cpp
// A simple non-linear function: f(x) = x^3 + 2x^2
float f(float x) {
    return (x * x * x) + (2.0 * x * x);
}

// Numerical differentiation using the central difference method
// f'(x) approx = (f(x + h) - f(x - h)) / (2h)
float compute_derivative(float x) {
    float h = 1e-4; // A small step size
    return (f(x + h) - f(x - h)) / (2.0 * h);
}

float x_val = 2.0;
float analytical_deriv = (3.0 * x_val * x_val) + (4.0 * x_val); // 3x^2 + 4x = 20.0
float numerical_deriv = compute_derivative(x_val);

println(`Analytical Derivative at x=2: ${analytical_deriv}`);
println(`Numerical Derivative at x=2:  ${numerical_deriv}`);
```

---

## 6.3 Multivariable Calculus & Partial Derivatives

AI models don't have one variable; they have billions. **Multivariable Calculus** extends derivatives to functions with many inputs.

A **Partial Derivative** ($\frac{\partial f}{\partial x}$) measures the rate of change of a multivariable function with respect to *one specific variable*, treating all other variables as constants. This isolates the impact of a single specific weight in a neural network.

```cpp
// Multivariable function: f(x, y) = x^2 * y + y^3
float f_xy(float x, float y) {
    return (x * x * y) + (y * y * y);
}

// Partial derivative with respect to X (treat y as constant)
float partial_x(float x, float y) {
    float h = 1e-4;
    return (f_xy(x + h, y) - f_xy(x - h, y)) / (2.0 * h);
}

// Partial derivative with respect to Y (treat x as constant)
float partial_y(float x, float y) {
    float h = 1e-4;
    return (f_xy(x, y + h) - f_xy(x, y - h)) / (2.0 * h);
}

println(`df/dx at (2,3): ${partial_x(2.0, 3.0)}`); // Analytical: 2xy = 12.0
println(`df/dy at (2,3): ${partial_y(2.0, 3.0)}`); // Analytical: x^2 + 3y^2 = 31.0
```

---

## 6.4 Implicit Differentiation

Sometimes, equations define relationships between variables implicitly (where $y$ cannot easily be isolated). We can find the derivative $\frac{dy}{dx}$ by differentiating both sides with respect to $x$ and applying the chain rule to $y$.

```cpp
// Example: The equation of a circle is x^2 + y^2 = r^2
// Differentiating both sides with respect to x: 2x + 2y * (dy/dx) = 0
// Solving for dy/dx: dy/dx = -x / y

float implicit_derivative_circle(float x, float y) {
    if (y == 0.0) {
        println("Error: Derivative is undefined (vertical tangent).");
        return 0.0;
    }
    return -x / y;
}

// Circle with radius 5: x^2 + y^2 = 25
// Known point on this circle is (3.0, 4.0)
float x = 3.0;
float y = 4.0;
float slope = implicit_derivative_circle(x, y);

println(`Equation: x^2 + y^2 = 25`);
println(`Point on circle: (${x}, ${y})`);
println(`Slope of the tangent line (dy/dx) at this point: ${slope}`);
```

---

## 6.5 The Chain Rule & Backpropagation

The **Chain Rule** states that the derivative of a nested function is the product of their individual derivatives:

$$\frac{d}{dx}[f(g(x))] = f'(g(x)) \cdot g'(x)$$

**Backpropagation** is the chain rule applied iteratively from a neural network's output layer back to its input layer, multiplying the local gradient of each layer by the gradient passed down from above.

```cpp
// Simulating a 2-layer network: Output = relu(linear(x))

// Layer 1: g(x) = w * x + b
float linear_forward(float x, float w, float b) { return (w * x) + b; }
float linear_backward_w(float x) { return x; } // d(wx+b)/dw = x

// Layer 2: f(z) = max(0, z)
float relu_forward(float z) { return z > 0.0 ? z : 0.0; }
float relu_backward(float z) { return z > 0.0 ? 1.0 : 0.0; } 

float x = 1.5; float w = 2.0; float b = -1.0;

// Forward Pass
float z = linear_forward(x, w, b); // z = 2.0
float output = relu_forward(z);    // output = 2.0

// Backward Pass (Chain Rule to find dL/dw)
float dL_dOut = 1.0;
float dL_dz = dL_dOut * relu_backward(z);
float dL_dw = dL_dz * linear_backward_w(x);

println(`Gradient of Loss w.r.t weight (dL/dw): ${dL_dw}`);
```

### Analytical Shortcuts (The Sigmoid Derivative)

Many activation functions are chosen specifically because their analytical derivatives are fast to compute. For example, the derivative of the Sigmoid function can be expressed entirely using its own output.

```cpp
float sigmoid(float z) {
    return 1.0 / (1.0 + exp(-z));
}

// d(sigma)/dz = sigma(z) * (1 - sigma(z))
float sigmoid_derivative(float a) {
    return a * (1.0 - a);
}

float z = 1.5;
float activation = sigmoid(z);
float derivative = sigmoid_derivative(activation);

println(`Sigmoid(${z}) = ${activation}`);
println(`Derivative at z=1.5 = ${derivative}`);
```

### Full Single-Neuron Backpropagation

Combining these concepts gives us the full forward and backward pass for a neuron, including the optimization step.

![Gradient Loss on a Surface](assets/gradient_loss_surface.jpg)

```cpp
float sigmoid(float z) { return 1.0 / (1.0 + exp(-z)); }
float sigmoid_derivative(float a) { return a * (1.0 - a); }

// Inputs & Parameters
float x1 = 0.5; float x2 = -0.2;
float w1 = 0.4; float w2 = 0.6; float b = 0.1;
float target = 1.0;

// === FORWARD PASS ===
float z = (w1 * x1) + (w2 * x2) + b;
float a = sigmoid(z);
float loss = 0.5 * (a - target) * (a - target); // MSE
println(`Initial Forward Loss: ${loss}`);

// === BACKWARD PASS ===
float dL_da = a - target; 
float da_dz = sigmoid_derivative(a);
float dL_dz = dL_da * da_dz;

float dL_dw1 = dL_dz * x1;
float dL_dw2 = dL_dz * x2;
float dL_db  = dL_dz * 1.0;

// === OPTIMIZATION STEP ===
float lr = 0.1;
w1 = w1 - (lr * dL_dw1);
w2 = w2 - (lr * dL_dw2);
b  = b  - (lr * dL_db);

// === VERIFY IMPROVEMENT ===
float z_new = (w1 * x1) + (w2 * x2) + b;
float a_new = sigmoid(z_new);
float loss_new = 0.5 * (a_new - target) * (a_new - target);
println(`New Loss after 1 Gradient Step: ${loss_new} (Decreased!)`);
```

---

## 6.6 Gradients, Jacobians, and Hessians

When we aggregate partial derivatives into linear algebra structures, we unlock high-dimensional calculus.

* **Gradient Vector ($\nabla f$):** Contains all first-order partial derivatives of a scalar function. It points in the direction of steepest ascent.
* **Jacobian Matrix ($J$):** If a function outputs a vector (like an entire network layer), its derivative is the Jacobian matrix, mapping all outputs to all inputs.
* **Hessian Matrix ($H$):** A matrix containing *second-order* partial derivatives, describing the **curvature** of a space.

![Gradients, Jacobians and Hessians](assets/gradient_jacobian_hessian.png)

```cpp
import { Vector } from "../../02. Vectors/code_examples/Vector"

// f(x, y) = x^2 * y
float f(float x, float y) { return x * x * y; }

Vector gradient(float x, float y) {
    float h = 1e-4;
    float df_dx = (f(x + h, y) - f(x - h, y)) / (2.0 * h);
    float df_dy = (f(x, y + h) - f(x, y - h)) / (2.0 * h);

    Vector g = new Vector(2);
    g.data[0] = df_dx; g.data[1] = df_dy;
    return g;
}

Vector grad = gradient(3.0, 2.0);
println(`Gradient at (3, 2): [${grad.data[0]}, ${grad.data[1]}]`);
```

```cpp
import { Matrix } from "../../04. Matrices/code_examples/Matrix"

// f1(x, y) = x^2 + y
// f2(x, y) = 5x + sin(y)
public Matrix compute_jacobian(float x, float y) {
    Matrix J = new Matrix(2, 2);
    
    // df1/dx = 2x, df1/dy = 1
    J.set(0, 0, 2.0 * x);
    J.set(0, 1, 1.0);
    
    // df2/dx = 5, df2/dy = cos(y)
    J.set(1, 0, 5.0);
    J.set(1, 1, cos(y)); 
    
    return J;
}

Matrix J = compute_jacobian(2.0, 0.0);
println("Jacobian Matrix evaluated at (2, 0):");
println(`[${J.get(0,0)}, ${J.get(0,1)}]`);
println(`[${J.get(1,0)}, ${J.get(1,1)}]`);
```

```cpp
import { Matrix } from "../../04. Matrices/code_examples/Matrix"

// f(x, y) = x^3 + 2*x*y^2
float f(float x, float y) { 
    return (x * x * x) + (2.0 * x * y * y); 
}

Matrix compute_hessian(float x, float y) {
    Matrix H = new Matrix(2, 2);
    float h = 1e-3; // Note: For higher-order numerical derivatives, f64 is highly recommended to avoid catastrophic cancellation errors.
    
    float d2f_dx2 = (f(x + h, y) - (2.0 * f(x, y)) + f(x - h, y)) / (h * h);
    float d2f_dy2 = (f(x, y + h) - (2.0 * f(x, y)) + f(x, y - h)) / (h * h);
    float d2f_dxdy = (f(x + h, y + h) - f(x + h, y - h) - f(x - h, y + h) + f(x - h, y - h)) / (4.0 * h * h);

    H.set(0, 0, d2f_dx2);
    H.set(0, 1, d2f_dxdy);
    H.set(1, 0, d2f_dxdy);
    H.set(1, 1, d2f_dy2);
    
    return H;
}

Matrix H = compute_hessian(2.0, 1.0);
println("Hessian Matrix evaluated at (2, 1):");
println(`Hessian[0,0] (d2f/dx2):  ${H.get(0,0)}`);
println(`Hessian[0,1] (d2f/dxdy): ${H.get(0,1)}`);
```

---

## 6.7 Taylor Series Expansions

Hardware CPUs do not have magical instructions to instantly evaluate $e^x$, $\ln(x)$, or $\sin(x)$. To compute complex activations (like Sigmoid or GeLU), systems libraries evaluate **Taylor Series**, using calculus to approximate any continuous function as an infinite sum of polynomials.

$$f(x) \approx f(a) + f'(a)(x-a) + \frac{f''(a)}{2!}(x-a)^2 + \frac{f'''(a)}{3!}(x-a)^3 + \dots$$

![Taylor Series](assets/taylor_series.png)

```cpp
// Approximating e^x around a=0 using Maclaurin series (Taylor series at 0)
// e^x = 1 + x + x^2/2! + x^3/3! + x^4/4! ...
public float hardware_exp_approx(float x) {
    float term = 1.0;
    float sum = 1.0;
    
    for (int n = 1; n < 10; n = n + 1) {
        term = term * (x / cast<float>(n)); // Computes x^n / n! incrementally
        sum = sum + term;
    }
    return sum;
}

float x = 2.5;
println(`Built-in exp(2.5):       ${exp(x)}`);
println(`Taylor Series approx:    ${hardware_exp_approx(x)}`);
```

---

## 6.8 Optimization Basics & Convexity

### Gradient Descent

The foundation of AI learning. We initialize weights randomly, compute the gradient of the loss $\nabla L$, and subtract a small scaled portion of it (the learning rate $\alpha$) from the weights.

$$\theta_{t+1} = \theta_t - \alpha \nabla L(\theta_t)$$

```cpp
// Optimizing a simple convex function: L(w) = w^2 + 5
float compute_loss(float w) { return (w * w) + 5.0; }
float compute_gradient(float w) { return 2.0 * w; } 

float w = 10.0; // Initial random weight guess
float learning_rate = 0.1;
int epochs = 20;

println(`Initial Weight: ${w}, Initial Loss: ${compute_loss(w)}`);

for (int step = 1; step <= epochs; step = step + 1) {
    float grad = compute_gradient(w);
    w = w - (learning_rate * grad);
    
    if (step % 5 == 0) {
        println(`Epoch ${step}: Weight = ${w}, Loss = ${compute_loss(w)}`);
    }
}
```

### Newton's Method (2nd-Order Optimization)

Gradient Descent uses the slope (1st derivative) and takes fixed steps. **Newton's Method** uses the curvature (2nd derivative / Hessian) to jump directly to the minimum of a quadratic curve.

$$x_{t+1} = x_t - \frac{f'(x_t)}{f''(x_t)}$$

```cpp
// We want to minimize f(x) = (x - 2)^2. The minimum is clearly at x = 2.
float f(float x) { return (x - 2.0) * (x - 2.0); }
float f_prime(float x) { return 2.0 * (x - 2.0); } // First derivative (Gradient)
float f_double_prime(float x) { return 2.0; }      // Second derivative (1D Hessian)

float x = 10.0; // Initial guess
int iterations = 4;

println(`Starting Newton's Method Optimization at x = ${x}`);

for (int i = 1; i <= iterations; i = i + 1) {
    float grad = f_prime(x);
    float curv = f_double_prime(x);
    
    // Update step: move against the gradient, scaled by the inverse curvature
    x = x - (grad / curv);
    
    println(`Iteration ${i}: x = ${x}, f(x) = ${f(x)}`);
}
```

### Applied Optimization: Logistic Regression

```cpp
float sigmoid(float z) { return 1.0 / (1.0 + exp(-z)); }

// Dataset: 3 Samples, 1 Feature
float[] X = [1.0, 2.0, 3.0];
float[] Y = [0.0, 0.0, 1.0]; // Labels

float w = 0.0; float b = 0.0;
float lr = 0.5;
int epochs = 100;

for (int e = 1; e <= epochs; e = e + 1) {
    float dw = 0.0; float db = 0.0; float loss = 0.0;
    
    for (int i = 0; i < 3; i = i + 1) {
        float z = (w * X[i]) + b;
        float pred = sigmoid(z);
        
        // Binary Cross Entropy (BCE) Loss
        float eps = 1e-7;
        loss = loss - (Y[i] * log(pred + eps) + (1.0 - Y[i]) * log(1.0 - pred + eps));
        
        float error = pred - Y[i];
        dw = dw + (error * X[i]);
        db = db + error;
    }
    
    dw = dw / 3.0; db = db / 3.0; loss = loss / 3.0;
    w = w - (lr * dw); b = b - (lr * db);
    
    if (e % 20 == 0 || e == 1) println(`Epoch ${e}: Loss = ${loss}`);
}
println(`Prediction for X=3.0: ${sigmoid((w * 3.0) + b)} (Expected 1)`);
```

---

## 6.9 Lagrange Multipliers (Constrained Optimization)

Standard gradient descent optimizes a function universally. If we want to minimize a loss function *subject to a strict constraint*, we use **Lagrange Multipliers** ($\lambda$) to combine the target function $f(x)$ and the constraint function $g(x) = c$ into a new equation called the Lagrangian:

$$\mathcal{L}(x, \lambda) = f(x) - \lambda (g(x) - c)$$

By taking the gradient of $\mathcal{L}$ and setting it to zero, we find the exact points where the contours of our target function are perfectly tangent to our constraint boundaries (used heavily in SVMs).

```cpp
import { Vector } from "../../02. Vectors/code_examples/Vector"

// Maximize f(x, y) = x * y subject to constraint g(x, y) = x + y - 10 = 0

// Analytic Optima: x = 5, y = 5
float x = 5.0;
float y = 5.0;

Vector grad_f = new Vector(2);
grad_f.data[0] = y; // df/dx
grad_f.data[1] = x; // df/dy

Vector grad_g = new Vector(2);
grad_g.data[0] = 1.0; // dg/dx
grad_g.data[1] = 1.0; // dg/dy

// At the optima, the gradients are parallel: grad_f = lambda * grad_g
float lambda_x = grad_f.data[0] / grad_g.data[0];
float lambda_y = grad_f.data[1] / grad_g.data[1];

println(`At optima (5,5), lambda from X partials: ${lambda_x}`);
println(`At optima (5,5), lambda from Y partials: ${lambda_y}`);
```
