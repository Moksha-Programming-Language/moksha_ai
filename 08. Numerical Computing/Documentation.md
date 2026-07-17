# 8. Numerical Computing

Modern AI systems rely on **Numerical Computing** to perform billions of mathematical operations while maintaining stability, accuracy, and performance. Although mathematical formulas are exact, computers execute arithmetic using finite-precision floating-point numbers, introducing rounding errors, approximation errors, and numerical instability.

A robust AI framework must therefore implement algorithms that remain accurate despite hardware limitations. Numerical computing studies how to design algorithms that converge reliably, minimize floating-point error, and maximize computational efficiency.

It is one of the most important foundations for optimization, machine learning, scientific computing, graphics, and high-performance systems programming.

---

# 8.1 Floating-Point Arithmetic & Numerical Stability

Computers represent real numbers using the IEEE-754 floating-point format rather than exact real arithmetic. Since only a finite number of bits are available, most decimal numbers cannot be represented exactly.

This introduces small approximation errors that accumulate during computation.

Numerical stability measures how resistant an algorithm is to these unavoidable errors. Stable algorithms produce nearly correct answers despite floating-point rounding, while unstable algorithms amplify tiny errors into significant inaccuracies.

One important quantity is the **Machine Epsilon**, representing the smallest floating-point value that changes 1.0 when added.

```cpp
// Calculates the machine epsilon (the upper bound on relative approximation error).
public float calculate_machine_epsilon() {
    float eps = 1.0;
    while ((1.0 + (eps / 2.0)) > 1.0) {
        eps = eps / 2.0;
    }
    return eps;
}
```

---

## Error Accumulation

Every floating-point operation introduces a tiny rounding error.

When millions or billions of operations are performed—as in neural network training—these tiny errors accumulate and may noticeably affect the final result.

Naive summation is especially vulnerable because rounding occurs after every addition.

```cpp
import { Vector } from "../../02. Vectors/code_examples/Vector"

// Demonstrates naive summation which is prone to accumulating rounding errors.
public float naive_summation(Vector arr) {
    float sum = 0.0;
    for (int i = 0; i < arr.size; i = i + 1) {
        sum = sum + arr.data[i];
    }
    return sum;
}
```

---

# 8.2 Floating-Point Errors

Floating-point arithmetic introduces several distinct classes of numerical errors.

* Rounding error
* Truncation error
* Overflow
* Underflow
* Loss of significance

Understanding these errors allows programmers to choose algorithms that minimize their impact.

---

## Cancellation Errors

Catastrophic cancellation occurs when subtracting two nearly equal floating-point numbers.

Although both operands are individually accurate, most significant digits cancel out, leaving only rounding noise.

A mathematically equivalent reformulation often eliminates this issue.

```cpp
// Calculates sqrt(x+1) - sqrt(x). Susceptible to catastrophic cancellation for large x.
public float unstable_difference(float x) {
    return sqrt(x + 1.0) - sqrt(x);
}

// Stable algebraic equivalent: 1 / (sqrt(x+1) + sqrt(x))
public float stable_difference(float x) {
    return 1.0 / (sqrt(x + 1.0) + sqrt(x));
}
```

---

# 8.3 Approximation Methods

Many mathematical functions cannot be computed exactly or would be too expensive to evaluate repeatedly.

Approximation methods replace expensive computations with finite polynomial approximations.

The most common approximation is the **Taylor Series**, which approximates smooth functions using derivatives evaluated at a single point.

For example,

$$e^x = 1 + x + \frac{x^2}{2!} + \frac{x^3}{3!} + \cdots$$

Increasing the number of terms increases accuracy.

```cpp
// Approximates exponential function exp(x) using the Taylor series.
public float taylor_exp(float x, int terms) {
    float sum = 1.0;
    float term = 1.0;
    for (int i = 1; i < terms; i = i + 1) {
        term = term * (x / cast<float>(i));
        sum = sum + term;
    }
    return sum;
}
```

---

# 8.4 Iterative Methods

Rather than solving equations directly, many numerical algorithms improve an approximate solution through repeated refinement.

These algorithms continue until the solution converges within a desired tolerance.

---

## Newton-Raphson Method

Newton's Method is among the fastest iterative methods for solving nonlinear equations.

It repeatedly uses tangent lines to approach the root.

It exhibits **quadratic convergence**, making it extremely popular for optimization and scientific computing.

```cpp
// Finds the square root of S using the Newton-Raphson method.
public float sqrt_newton(float S, float tolerance, int max_iter) {
    if (S < 0.0) return 0.0;
    float x = S / 2.0;
    for (int i = 0; i < max_iter; i = i + 1) {
        float next_x = 0.5 * (x + (S / x));
        float diff = next_x - x;
        if (diff < 0.0) diff = -diff; // Absolute value
        if (diff < tolerance) return next_x;
        x = next_x;
    }
    return x;
}
```

---

## Bisection Method

Unlike Newton's Method, the Bisection Method always converges provided the initial interval brackets a root.

Although slower, it is guaranteed to find a solution.

```cpp
// Guaranteed root-finding algorithm. f(x) = (x^2) - 4.0, Roots at 2 and -2.
float f_quadratic(float x) {
    return (x * x) - 4.0;
}

public float bisection_root(float a, float b, float tol, int max_iter) {
    float fa = f_quadratic(a);
    float fb = f_quadratic(b);
    if ((fa * fb) >= 0.0) return 0.0; // Invalid bracket

    float c = a;
    for (int i = 0; i < max_iter; i = i + 1) {
        c = (a + b) / 2.0;
        float fc = f_quadratic(c);

        float diff = b - a;
        if (diff < 0.0) diff = -diff;
        if (diff / 2.0 < tol) return c;

        if ((fc * fa) < 0.0) {
            b = c;
            fb = fc;
        } else {
            a = c;
            fa = fc;
        }
    }
    return c;
}
```

---

# 8.5 Convergence

An iterative algorithm should gradually approach the desired solution.

Convergence depends upon

* learning rate
* stopping criteria
* numerical stability
* conditioning of the problem

Gradient-based optimization in AI is fundamentally an iterative convergence process.

```cpp
// Minimizes f(x) = x^2 (where the derivative is 2x).
public float minimize_quadratic(float initial_x, float learning_rate, int iterations) {
    float x = initial_x;
    for (int i = 0; i < iterations; i = i + 1) {
        float grad = 2.0 * x;
        x = x - (learning_rate * grad);
    }
    return x;
}
```

---

## Convergence Tolerance

Most iterative algorithms terminate when successive iterations differ by less than predefined absolute and relative tolerances.

```cpp
// Determines if an iterative algorithm has converged using absolute and relative tolerance.
public bool is_converged(float current, float previous, float rtol, float atol) {
    float diff = current - previous;
    if (diff < 0.0) diff = -diff;

    float abs_prev = previous;
    if (abs_prev < 0.0) abs_prev = -abs_prev;

    return diff <= (atol + (rtol * abs_prev));
}
```

---

# 8.6 Stable Softmax & Log-Sum-Exp

Neural networks frequently compute exponentials.

Unfortunately,

[
e^{1000}
]

overflows standard floating-point numbers.

The standard solution subtracts the maximum value before exponentiation.

This produces mathematically identical probabilities while avoiding overflow.

```cpp
import { Vector } from "../../02. Vectors/code_examples/Vector"

// Prevents overflow in exponentiation by shifting values relative to the maximum logit.
public Vector stable_softmax(Vector logits) {
    Vector probs = new Vector(logits.size);
    if (logits.size == 0) return probs;

    float max_logit = logits.data[0];
    for (int i = 1; i < logits.size; i = i + 1) {
        if (logits.data[i] > max_logit) {
            max_logit = logits.data[i];
        }
    }

    float sum_exp = 0.0;
    for (int i = 0; i < logits.size; i = i + 1) {
        probs.data[i] = exp(logits.data[i] - max_logit);
        sum_exp = sum_exp + probs.data[i];
    }

    for (int i = 0; i < probs.size; i = i + 1) {
        probs.data[i] = probs.data[i] / sum_exp;
    }

    return probs;
}
```

---

## Stable Log-Sum-Exp

The Log-Sum-Exp trick computes

[
\log\left(\sum_i e^{x_i}\right)
]

without numerical overflow.

It is widely used in

* Cross Entropy
* Hidden Markov Models
* Conditional Random Fields
* Transformer attention
* Probabilistic graphical models

```cpp
import { Vector } from "../../02. Vectors/code_examples/Vector"

// The Log-Sum-Exp trick prevents overflow when calculating log(sum(exp(x_i))).
public float log_sum_exp(Vector x) {
    if (x.size == 0) return 0.0;

    float max_x = x.data[0];
    for (int i = 1; i < x.size; i = i + 1) {
        if (x.data[i] > max_x) {
            max_x = x.data[i];
        }
    }

    float sum = 0.0;
    for (int i = 0; i < x.size; i = i + 1) {
        sum = sum + exp(x.data[i] - max_x);
    }

    return max_x + log(sum);
}
```

---

# 8.7 Error Propagation

Small input errors often become larger after mathematical operations.

Error propagation estimates how uncertainty flows through computations.

For multiplication,

[
\frac{\Delta z}{z}
\approx
\frac{\Delta x}{x}
+
\frac{\Delta y}{y}
]

Understanding propagation is essential in numerical simulation, robotics, and sensor fusion.

```cpp
// Calculates maximum relative error bounds for a multiplication z = x * y.
public float relative_error_mult(float x, float y, float dx, float dy) {
    float abs_x = x; if (abs_x < 0.0) abs_x = -abs_x;
    float abs_y = y; if (abs_y < 0.0) abs_y = -abs_y;

    float rel_dx = dx / abs_x;
    float rel_dy = dy / abs_y;
    return rel_dx + rel_dy;
}
```

---

# 8.8 Numerical Differentiation

When analytic derivatives are unavailable, derivatives may be approximated numerically.

The most common approach is the finite difference method.

---

## Finite Difference

Central difference provides a second-order accurate approximation of the first derivative.

[
f'(x)
\approx
\frac{f(x+h)-f(x-h)}{2h}
]

```cpp
// Approximates f'(x) using the central difference method for f(x) = x^3.
float f_cubic(float x) {
    return x * x * x;
}

public float central_difference(float x, float h) {
    return (f_cubic(x + h) - f_cubic(x - h)) / (2.0 * h);
}
```

---

## Numerical Differentiation

Higher-order derivatives may also be approximated using neighboring samples.

```cpp
import { Vector } from "../../02. Vectors/code_examples/Vector"

// Approximates the second derivative f''(x) using a central finite difference.
public float second_derivative(Vector fx, float h, int index) {
    if (index < 1 || index >= fx.size - 1) return 0.0;

    float f_plus = fx.data[index + 1];
    float f_x = fx.data[index];
    float f_minus = fx.data[index - 1];

    return (f_plus - (2.0 * f_x) + f_minus) / (h * h);
}
```

---

# 8.9 Numerical Integration

Many functions cannot be integrated analytically.

Numerical integration estimates the area under a curve using discrete samples.

The **Trapezoidal Rule** approximates the curve using trapezoids.

As the sampling interval decreases, the approximation becomes increasingly accurate.

```cpp
import { Vector } from "../../02. Vectors/code_examples/Vector"

// Integrates an array of evenly spaced Y values over step dx.
public float trapezoidal_rule(Vector y, float dx) {
    if (y.size < 2) return 0.0;

    float sum = (y.data[0] + y.data[y.size - 1]) / 2.0;
    for (int i = 1; i < y.size - 1; i = i + 1) {
        sum = sum + y.data[i];
    }

    return sum * dx;
}
```

---

# 8.10 Precision-Safe Algorithms

Certain algorithms are specifically designed to minimize floating-point error.

These are indispensable in machine learning and scientific computing.

---

## Kahan Summation

Kahan Summation introduces a compensation term that dramatically reduces accumulated rounding error during repeated additions.

```cpp
import { Vector } from "../../02. Vectors/code_examples/Vector"

// Significantly reduces numerical error compared to naive addition when summing many small floats.
public float kahan_sum(Vector data) {
    float sum = 0.0;
    float c = 0.0;
    for (int i = 0; i < data.size; i = i + 1) {
        float y = data.data[i] - c;
        float t = sum + y;
        c = (t - sum) - y;
        sum = t;
    }
    return sum;
}
```

---

## Welford's Online Variance

Computing variance using the traditional formula can suffer catastrophic cancellation.

Welford's algorithm computes mean and variance simultaneously in a single pass while remaining numerically stable.

```cpp
import { Vector } from "../../02. Vectors/code_examples/Vector"

// Computes variance in a single pass over a stream without catastrophic cancellation.
public float welford_variance(Vector data) {
    float mean = 0.0;
    float M2 = 0.0;

    for (int i = 0; i < data.size; i = i + 1) {
        float count = cast<float>(i + 1);
        float delta = data.data[i] - mean;
        mean = mean + (delta / count);
        float delta2 = data.data[i] - mean;
        M2 = M2 + (delta * delta2);
    }

    if (data.size < 2) return 0.0;
    return M2 / cast<float>(data.size - 1);
}
```

---

## Pairwise Summation

Pairwise summation recursively groups additions, reducing accumulated rounding error compared with sequential summation.

This strategy is widely used in parallel numerical libraries.

```cpp
import { Vector } from "../../02. Vectors/code_examples/Vector"

// Recursively groups additions to minimize precision loss (simulated strided reduction in-place).
public float pairwise_sum(Vector data) {
    int sze = data.size;
    if (sze == 0) return 0.0;

    int step = 1;
    while (step < sze) {
        for (int i = 0; i < sze - step; i = i + (step * 2)) {
            data.data[i] = data.data[i] + data.data[i + step];
        }
        step = step * 2;
    }

    return data.data[0];
}
```

---

## Horner's Method

Evaluating high-degree polynomials using explicit powers is computationally expensive and numerically unstable.

Horner's Method rewrites the polynomial into a nested form, minimizing multiplications and improving numerical stability.

```cpp
import { Vector } from "../../02. Vectors/code_examples/Vector"

// Evaluates P(x) = c[0] + c[1]x + c[2]x^2 ... efficiently and stably avoiding large exponents.
public float horner_eval(Vector coeffs, float x) {
    if (coeffs.size == 0) return 0.0;

    int degree = coeffs.size - 1;
    float result = coeffs.data[degree];

    for (int i = degree - 1; i >= 0; i = i - 1) {
        result = (result * x) + coeffs.data[i];
    }

    return result;
}
```

---

# 8.11 Conditioning

Some mathematical problems are inherently sensitive to small input perturbations.

The **Condition Number** quantifies this sensitivity.

A large condition number indicates that tiny input errors may produce very large output errors.

Poorly conditioned problems frequently arise in

* Linear algebra
* Optimization
* Deep learning
* Scientific simulation

```cpp
// Condition number approximation for a function. C = |x * f'(x) / f(x)|
public float condition_number(float x) {
    float h = 1e-5;
    // Using f(x) = exp(x). f'(x) = exp(x)
    float fx = exp(x);
    float d_fx = (exp(x + h) - exp(x - h)) / (2.0 * h);

    float cond = x * d_fx / fx;
    if (cond < 0.0) cond = -cond;
    return cond;
}
```

---

# 8.12 Numerical ODE Solvers

Many physical systems and machine learning models are governed by Ordinary Differential Equations (ODEs).

Since closed-form solutions are often unavailable, numerical methods approximate the solution over small time steps.

The **Euler Method** is the simplest explicit ODE solver and forms the conceptual basis for more advanced methods such as Runge-Kutta solvers.

```cpp
import { Vector } from "../../02. Vectors/code_examples/Vector"

// Solves Ordinary Differential Equation dy/dt = f(t, y). Example: exponential decay.
float dy_dt(float t, float y) {
    return -y;
}

public void euler_solve(Vector y_out, float y0, float t0, float dt) {
    float y = y0;
    float t = t0;
    if (y_out.size > 0) y_out.data[0] = y;

    for (int i = 1; i < y_out.size; i = i + 1) {
        y = y + (dt * dy_dt(t, y));
        t = t + dt;
        y_out.data[i] = y;
    }
}
```

---

# 8.13 Performance Optimization

Numerical algorithms should maximize both accuracy and hardware efficiency.

Common optimization strategies include

* Loop unrolling
* SIMD vectorization
* Cache-friendly memory layouts
* Branch elimination
* Blocking and tiling
* Parallel execution

LLVM automatically vectorizes many arithmetic loops when they follow predictable access patterns.

The following example manually unrolls a vector addition loop to encourage SIMD auto-vectorization.

```cpp
import { Vector } from "../../02. Vectors/code_examples/Vector"

// Unrolling loops gives the LLVM compiler explicit hints for SIMD auto-vectorization.
public void vector_add_unrolled(Vector a, Vector b, Vector result) {
    if (a.size != b.size || a.size != result.size) return;

    int sze = a.size;
    int i = 0;

    // Process 4 elements at a time
    while (i <= sze - 4) {
        result.data[i] = a.data[i] + b.data[i];
        result.data[i+1] = a.data[i+1] + b.data[i+1];
        result.data[i+2] = a.data[i+2] + b.data[i+2];
        result.data[i+3] = a.data[i+3] + b.data[i+3];
        i = i + 4;
    }

    // Handle remainder
    while (i < sze) {
        result.data[i] = a.data[i] + b.data[i];
        i = i + 1;
    }
}
```
