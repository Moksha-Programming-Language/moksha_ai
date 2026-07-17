# 1. Number Systems in Moksha

As a language designed for systems programming and Artificial Intelligence, Moksha's number systems map directly to hardware registers while providing robust built-in mathematical utilities. 

---

## 1.1 Integer Representations

Moksha uses standard C-ABI primitive names for integers. This ensures seamless interoperability with C-based CUDA, OpenCL, and native OS libraries.

| Type | Description | Common AI / Systems Use Case |
| :--- | :--- | :--- |
| `char` / `unsigned char`| 8-bit | Quantized INT8 weights, raw byte buffers |
| `short` / `unsigned short`| 16-bit | Audio processing, half-precision indices |
| `int` / `unsigned int` | 32-bit | Tensor shapes, array indices, loop counters |
| `long` / `unsigned long` | 64-bit | Massive dataset indexing, bitboards |
| `isize` / `usize` | Pointer-sized | Pointer arithmetic, memory offsets |

### Two's Complement & Base Literals
Moksha uses **Two's Complement** for signed integers. Integer overflow and underflow wrap around silently by default, mirroring native hardware.
You can declare integers in multiple bases using standard prefixes:
```cpp
int dec_val = 1_000_000;    // Base 10
int bin_val = 0b1010_1010;  // Base 2 (Binary)
int oct_val = 0o755; // Base 8 (Octal)
int hex_val = 0x1A4F;       // Base 16 (Hexadecimal)
```

---

## 1.2 Floating-Point Representation (IEEE-754)

Moksha adheres to the **IEEE-754 standard** for floating-point arithmetic. Choosing the right precision is the most critical factor in optimizing Deep Learning models for memory bandwidth.

* **`quarter`:** 8-bit floating-point type intended for tensor quantization and low-precision inference workloads.
* **`half`:** 16-bit float. The standard for mixed-precision neural network training.
* **`float`:** 32-bit single precision. The default for activations and gradients.
* **`double`:** 64-bit double precision. Used in high-fidelity numerical computing.

### Infinity & NaN Checks

Exploding gradients result in Infinity, and invalid math (like $0.0 / 0.0$) results in NaN. Moksha provides explicit built-in checks for numerical stability:

```cpp
if (isnan(NAN) || isinf(INF)) {
    println("Warning: Tensor collapse detected!");
}
boolean is_safe = isfinite(5.0); // true

```

---

## 1.3 The Standard Math Built-ins

Moksha provides a lean, fast standard library of math functions essential for AI and graphics programming. These are globally available:

### Constants

* `PI` ($3.14159...$)
* `E` ($2.71828...$)

### Core Operations & Roots

* `abs(x)`: Absolute value.
* `sqrt(x)`: Square root.
* `cbrt(x)`: Cube root.
* `hypot(x, y)`: Euclidean distance ($\sqrt{x^2 + y^2}$).

### Utilities & Interpolation

* `min(x, y)` / `max(x, y)`: Bounding functions.
* `clamp(val, min_val, max_val)`: Restricts a value within a range (useful for gradient clipping).
* `sign(x)`: Returns `-1.0`, `0.0`, or `1.0`.
* `lerp(a, b, t)`: Linear interpolation. Essential for weight blending and animations.

### Trigonometry & Exponents

* `sin(x)`, `cos(x)`, `tan(x)`: Standard trigonometric functions.
* `exp(x)`: Exponential function ($e^x$), required for Softmax.
* `log2(x)`, `log10(x)`: Logarithms (base 2 and base 10).

### Rounding & Modulo

* `floor(x)`: Rounds down.
* `ceil(x)`: Rounds up.
* `round(x)`: Rounds to nearest integer.
* `trunc(x)`: Drops the decimal portion.
* `mod(x, y)` / `fmod(x, y)`: Floating-point division remainders.

### Bitwise & Randomization

* `popcount(int)`: Returns the number of set bits (1s) in an integer.
* `isPowerOf2(int)`: Fast check for power-of-two alignments.
* `seed(val)`: Seeds the PRNG.
* `randint(min, max)`: Generates a random integer between bounds.

---

## 1.4 Native Decimal Arithmetic (`decimal<P, S>`)

Because IEEE-754 floats approximate numbers using binary fractions, `0.1 + 0.2` often yields `0.30000000000000004` in standard languages. Moksha provides an exact base-10 decimal type, `decimal<P, S>`, whose arithmetic preserves decimal precision and avoids the binary rounding errors inherent to IEEE-754 floating-point numbers.

* **Precision (P):** Total number of significant digits.
* **Scale (S):** Number of digits after the decimal point.

```cpp
// Exact base-10 arithmetic
if (0.1d + 0.2d == 0.3d) {
    println("True mathematical equality!");
}

```

### Type Widening and Scale Inference

The Moksha compiler automatically infers and widens the precision and scale when assigning or performing operations between decimals of different sizes:

```cpp
decimal<5, 2> a = 123.45d;
decimal<4, 1> b = 12.3d;

// Widening Assignment
decimal<9, 2> balance = a; 

// Arithmetic Scaling
decimal<6, 2> sum = a + b;       // Addition aligns to highest scale
decimal<9, 3> product = a * b;   // Multiplication adds scales (2 + 1 = 3)
decimal<7, 2> quotient = a / b;  // Division scale inference

```

### Cross-Scale Comparisons

Moksha safely evaluates equality and relational operators (`<`, `>`, `==`, `!=`, `<=`, `>=`) even if the compile-time scales differ, so long as their mathematical values are equivalent.

```cpp
decimal<4, 1> c = 123.4d;
decimal<6, 3> d = 123.400d;
println(c == d); // Evaluates to true

```

### Division by Zero

Division or modulo by zero on `decimal<P, S>` values results in a runtime panic. If the divisor is known to be zero at compile time, the compiler emits an error. Otherwise, a runtime panic is raised when the operation is executed.

```cpp
decimal<5, 2> a = 123.45d;
decimal<4, 1> zero = 0.0d;

decimal<7, 2> div_zero = a / zero; // PANIC: Math Error: Division by zero.
```
