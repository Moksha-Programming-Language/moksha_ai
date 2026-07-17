# 2. Vectors in Moksha

In Artificial Intelligence and high-performance systems programming, vectors are the fundamental unit of data computation. Whether representing a token embedding in a Large Language Model, an image pixel array, or a mathematical gradient, Moksha treats vectors as contiguous blocks of memory optimized for cache locality and hardware acceleration.

---

## 2.1 Scalars vs. Vectors

- **Scalar:** A single, zero-dimensional numerical value (e.g., `float temperature = 98.6f32;`). It occupies a single hardware register.
- **Vector:** A one-dimensional, ordered sequence of scalars.

In Moksha, vectors can be represented in several ways:

- `float[4]` : fixed-size stack array
- `float[]` : dynamically-sized heap array
- `Vector` (`ref class`) : heap-allocated vector abstraction with methods
- `struct Vec3` : fixed-size spatial vectors for graphics and physics

![Scalar vs Vector Memory Layout](assets/scalar_vector.png)

```cpp
public ref class Vector {
    public float[] data;
    public int size;

    constructor(int n) {
        this.size = n;
        this.data = [];
        resize(this.data, n);
    }
}

Vector v = new Vector(3);
v.data[0] = 1.0;
v.data[1] = 2.0;
v.data[2] = 3.0;
```

---

## 2.2 Core Vector Arithmetic

Standard vector arithmetic operates **element-wise**. In Moksha, these loops are written in a form that is amenable to compiler optimizations such as loop unrolling, auto-vectorization, and SIMD code generation.

_Note: Moksha pointers are immutable by default. Input arrays use `*float`, while the output array requires explicit mutable memory access via `*mut float`._

### Vector Addition

Used to combine feature embeddings or calculate positional translations.

```cpp
public Vector add(Vector other) {
    if (this.size != other.size) {
        println("Error: Vector size mismatch");
        return new Vector(0);
    }
    Vector res = new Vector(this.size);
    for (int i = 0; i < this.size; i = i + 1) {
        res.data[i] = this.data[i] + other.data[i];
    }
    return res;
}
```

### Scalar Multiplication

Scales the magnitude of a vector across all dimensions without changing its fundamental direction.

```cpp
public Vector multiply(float scalar) {
    Vector res = new Vector(this.size);
    for (int i = 0; i < this.size; i = i + 1) {
        res.data[i] = this.data[i] * scalar;
    }
    return res;
}
```

---

## 2.3 Dot Product & Cross Product

### The Dot Product

The **Dot Product** is arguably the most important operation in Deep Learning. It measures how much two vectors "overlap" and forms the mathematical basis for Linear (Dense) Layers and Transformer Attention mechanisms. It returns a single **scalar**.
The computational complexity of the dot product is \(O(n)\).

$$A \cdot B = \sum_{i=1}^{n} (A_i \times B_i)$$

```cpp
public float dot(Vector other) {
    // Bounds check to prevent memory access violations
    if (this.size != other.size) {
        println("Error: Vector size mismatch");
        return 0.0;
    }

    float sum = 0.0;
    for (int i = 0; i < this.size; i = i + 1) {
        sum = sum + (this.data[i] * other.data[i]);
    }
    return sum;
}
```

### The Cross Product

Unlike the dot product, the **Cross Product** is strictly defined in 3D space and returns a **new vector** that is orthogonal (perpendicular) to the plane created by the two input vectors. It is primarily used in 3D graphics and electromagnetism.

_(Here we use Moksha's `ref` syntax to pass the structs safely by immutable reference, avoiding expensive memory copies)._

```cpp
public Vector cross(Vector other) {
    if (this.size != 3 || other.size != 3) {
        println("Error: Cross product requires 3D vectors");
        return new Vector(0);
    }
    Vector res = new Vector(3);
    res.data[0] = this.data[1] * other.data[2] - this.data[2] * other.data[1];
    res.data[1] = this.data[2] * other.data[0] - this.data[0] * other.data[2];
    res.data[2] = this.data[0] * other.data[1] - this.data[1] * other.data[0];
    return res;
}
```

---

## 2.4 Magnitude, Norms, & Normalization

### Magnitude (L2 Norm)

The magnitude (or length) of a vector is the square root of the sum of its squared components (the Pythagorean theorem generalized to N-dimensions).

```cpp
public float magnitude() {
    float sum = 0.0;
    for (int i = 0; i < this.size; i = i + 1) {
        sum = sum + (this.data[i] * this.data[i]);
    }
    return sqrt(sum);
}
```

### Vector Normalization (Unit Vectors)

Normalizing a vector transforms it into a **Unit Vector** (a vector with a magnitude of `1.0f32`) while preserving its direction up to floating-point precision. This is critical in AI (e.g., LayerNorm, RMSNorm) to prevent exploding or vanishing activations before passing data into the next layer.

```cpp
public Vector normalize() {
    float mag = this.magnitude();
    if (mag == 0.0) return new Vector(this.size);
    return this.multiply(1.0 / mag);
}
```

---

## 2.5 Distance Metrics & Cosine Similarity

When building clustering algorithms (like K-Means) or search-retrieval systems (like Vector Databases), we must mathematically define how "close" two vectors are.

### Distance Metrics

- **Euclidean Distance (L2 Distance):** The straight-line distance between two points in space.
- **Manhattan Distance (L1 Distance):** The sum of absolute differences. Often more robust to extreme outliers in high-dimensional AI spaces.

```cpp
Vector v1 = new Vector(2); v1.data = [0.0, 0.0];
Vector v2 = new Vector(2); v2.data = [3.0, 4.0];
// dist = sqrt(sum((a-b)^2))
float diff0 = v1.data[0] - v2.data[0];
float diff1 = v1.data[1] - v2.data[1];
println(`Euclidean Distance: ${sqrt(diff0*diff0 + diff1*diff1)}`);
```

```cpp
Vector v1 = new Vector(2); v1.data = [1.0, 2.0];
Vector v2 = new Vector(2); v2.data = [4.0, 6.0];
float dist = abs(v1.data[0] - v2.data[0]) + abs(v1.data[1] - v2.data[1]);
println(`Manhattan Distance: ${dist}`);
```

### Cosine Similarity

While Euclidean distance scales with the magnitude of the vectors, **Cosine Similarity** isolates the _angle_ between them. It returns a value between `-1.0f32` (exact opposites) and `1.0f32` (identical directions). This is the gold standard for comparing text embeddings and LLM semantic search.

```cpp
Vector v1 = new Vector(2); v1.data = [1.0, 0.0];
Vector v2 = new Vector(2); v2.data = [0.0, 1.0];
float denom = v1.magnitude() * v2.magnitude();

if (denom == 0.0) {
    println("Cosine Similarity: 0");
} else {
    float sim = v1.dot(v2) / denom;
    println(`Cosine Similarity: ${sim}`);
}
```

---

## 2.6 Vector Projection & Orthogonality

### Orthogonal Vectors

Two vectors are mathematically orthogonal if their dot product is zero. In floating-point computations, approximate comparisons using `is_close()` are generally preferred.

```cpp
Vector v1 = new Vector(2); v1.data = [1.0, 0.0];
Vector v2 = new Vector(2); v2.data = [0.0, 1.0];
bool orthogonal = is_close(v1.dot(v2), 0.0, 1e-6);
println(`Are Orthogonal: ${orthogonal}`);
```

### Vector Projection

Projection isolates the component of vector $A$ that points in the exact same direction as vector $B$. It answers: _"How much of A goes in the direction of B?"_

$$proj_B A = \left( \frac{A \cdot B}{B \cdot B} \right) B$$

```cpp
Vector a = new Vector(2); a.data = [2.0, 1.0];
Vector b = new Vector(2); b.data = [1.0, 0.0];
// proj = (a.dot(b) / b.mag^2) * b
float denom = b.dot(b);

if (is_close(denom, 0.0, 1e-6)) {
    println("Cannot project onto a zero vector.");
}
else {
    float scalar = a.dot(b) / denom;
    Vector proj = b.multiply(scalar);
    println(`Projection: ${proj.data[0]}, ${proj.data[1]}`);
}
```

---

## 2.7 Vector Spaces Basics (AI Context)

When developing AI architectures in Moksha, computations occur inside mathematical **Vector Spaces**.

A vector space is a collection of vectors that can be added together and multiplied by scalars while remaining within the same space.

### Dimensionality

The **dimension** of a vector space is the number of components contained in each vector.

For example:

```cpp
Vector embedding = new Vector(4096);
```

This represents a point in a **4096-dimensional vector space**, which is typical for Large Language Model embeddings.

### Basis Vectors

A **basis** is a set of linearly independent vectors that span an entire vector space.

The standard basis for a two-dimensional space is:

```cpp
Vector e1 = new Vector(2);
e1.data = [1.0, 0.0];

Vector e2 = new Vector(2);
e2.data = [0.0, 1.0];

println("Basis vectors defined.");
```

Every vector in two-dimensional space can be written as a linear combination of these basis vectors.

For example:

$$
(3,2)=3(1,0)+2(0,1)
$$

### Span

The **span** of a set of vectors is the collection of all vectors that can be produced through linear combinations of those vectors.

For basis vectors \(e_1\) and \(e_2\):

$$
span(e_1,e_2)=\mathbb{R}^2
$$

In AI applications:

- Word embeddings occupy high-dimensional vector spaces.
- Similar concepts cluster together geometrically.
- Neural networks learn transformations between vector spaces.
- Attention mechanisms project vectors into new representation spaces.

Dynamic vectors in Moksha store their elements contiguously in memory, traversing high-dimensional vector spaces benefits from:

- Excellent cache locality
- Efficient SIMD vectorization
- Straightforward GPU offloading
- Predictable memory layouts for numerical computing

## 2.8 Memory Layout

A dynamic vector:

[1.0][2.0][3.0][4.0]

occupies a contiguous region of memory.

Contiguous layouts provide:

- better cache locality,
- efficient SIMD vectorization,
- straightforward GPU transfers,
- predictable pointer arithmetic.

## Complexity Analysis

| Operation             | Complexity |
| --------------------- | ---------- |
| Element Access        | O(1)       |
| Addition              | O(n)       |
| Scalar Multiplication | O(n)       |
| Cross Product         | O(1)       |
| Dot Product           | O(n)       |
| Magnitude             | O(n)       |
| Normalization         | O(n)       |
| Distance Metrics      | O(n)       |
| Cosine Similarity     | O(n)       |
| Projection            | O(n)       |
