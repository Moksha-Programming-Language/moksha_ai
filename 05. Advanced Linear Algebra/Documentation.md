# 5. Advanced Linear Algebra

In modern Artificial Intelligence, basic vector and matrix arithmetic is only the starting point. Training deep neural networks, reducing the dimensionality of massive datasets, and stabilizing physics simulations require a rigorous understanding of **Advanced Linear Algebra**. 

In Moksha, these advanced concepts dictate how we structure memory, avoid numerically unstable operations (like naive matrix inversion), and extract the underlying patterns hidden within high-dimensional embedding spaces.

---

## 5.1 Vector Spaces, Span, Basis, and Linear Independence

Before operating on data, we must define the environment in which the data exists: the **Vector Space**.

* **Vector Space:** A collection of vectors that can be scaled and added together without leaving the space. In AI, a Large Language Model might operate in a 4096-dimensional vector space ($\mathbb{R}^{4096}$).
* **Linear Combinations & Span:** A linear combination is the sum of scaled vectors (e.g., $v = c_1v_1 + c_2v_2$). The **Span** of a set of vectors is the set of *all possible* vectors that can be reached via their linear combinations.
* **Linear Independence:** A set of vectors is linearly independent if no vector in the set can be constructed from a combination of the others. They represent entirely unique dimensions of information.
* **Basis:** A set of linearly independent vectors that perfectly spans the vector space. The standard basis in $\mathbb{R}^2$ is the X and Y axes. 

![Vector Span](assets/vector_span.gif)

```cpp
import { Vector } from "../../02. Vectors/code_examples/Vector"

// Basis vectors
Vector e1 = new Vector(2); e1.data[0] = 1.0; e1.data[1] = 0.0;
Vector e2 = new Vector(2); e2.data[0] = 0.0; e2.data[1] = 1.0;

// Exploring the span: Creating a new vector via linear combination
float c1 = 3.5;
float c2 = -2.0;

Vector scaled_e1 = e1.multiply(c1);
Vector scaled_e2 = e2.multiply(c2);

Vector v = scaled_e1.add(scaled_e2);

println(`Vector created from basis span: [${v.data[0]}, ${v.data[1]}]`);
```

![Linear Independence](assets/linear_independence.jpg)

```cpp
import { Matrix } from "../../04. Matrices/code_examples/Matrix"

// We can check if two 2D vectors are linearly independent by 
// forming a matrix with them and checking the determinant.
Matrix A = new Matrix(2, 2);

// Vector 1: (2, 4)
A.set(0, 0, 2.0); A.set(1, 0, 4.0);

// Vector 2: (1, 2) -- Exactly half of Vector 1! (Linearly dependent)
A.set(0, 1, 1.0); A.set(1, 1, 2.0);

float det = A.determinant2x2();

if (det == 0.0) {
    println("Determinant is 0. The vectors are Linearly Dependent.");
} else {
    println("Determinant is non-zero. The vectors are Linearly Independent.");
}
```

![Coordinate Transformation](assets/coordinates_transformation.png)

```cpp
import { Matrix } from "../../04. Matrices/code_examples/Matrix"
import { Vector } from "../../02. Vectors/code_examples/Vector"

// A vector in our standard Cartesian (X,Y) basis
Vector v_std = new Vector(2);
v_std.data[0] = 5.0; v_std.data[1] = 5.0;

// The transformation matrix defining our NEW basis
Matrix B = new Matrix(2, 2);
B.set(0, 0, 2.0); B.set(0, 1, 1.0);
B.set(1, 0, 1.0); B.set(1, 1, 3.0);

// To find the coordinates of `v_std` in the new basis `B`, 
// we multiply it by the inverse of B.  v_new = B^-1 * v_std
Matrix B_inv = B.inverse2x2();
Vector v_new = B_inv.multiply_vector(v_std);

println(`Coordinates in new basis: [${v_new.data[0]}, ${v_new.data[1]}]`);
```

---

## 5.2 Orthogonality and Orthogonal Projections

Two vectors are **Orthogonal** (perpendicular) if their dot product evaluates to exactly zero ($A \cdot B = 0$).

### Orthogonal Projections

An orthogonal projection casts one vector onto the line (or subspace) spanned by another. It answers the question: *"How much of vector A aligns perfectly with vector B?"*

$$proj_B(A) = \frac{A \cdot B}{B \cdot B} B$$

Projections are essential for algorithms like the **Gram-Schmidt Process**, which takes a set of linearly independent, messy vectors and strips away their overlapping projections to create a pristine set of strictly orthogonal basis vectors.

![Orthogonal Projections](assets/orthogonal_projections.png)

```cpp
import { Vector } from "../../02. Vectors/code_examples/Vector"

Vector u = new Vector(3); 
u.data[0] = 3.0; u.data[1] = 4.0; u.data[2] = 0.0;

Vector v = new Vector(3); 
v.data[0] = 1.0; v.data[1] = 0.0; v.data[2] = 0.0;

// Calculate Projection of U onto V: proj_v(u) = ((u dot v) / (v dot v)) * v
float dot_uv = u.dot(v);
float dot_vv = v.dot(v);
float scalar = dot_uv / dot_vv;

Vector proj = v.multiply(scalar);

println(`Projection of u onto v: [${proj.data[0]}, ${proj.data[1]}, ${proj.data[2]}]`);
```

![Gram-Schmidt Process](assets/gram_schmidt.ppm)

```cpp
import { Vector } from "../../02. Vectors/code_examples/Vector"

// Initial messy basis vectors
Vector v1 = new Vector(2); v1.data[0] = 3.0; v1.data[1] = 1.0;
Vector v2 = new Vector(2); v2.data[0] = 2.0; v2.data[1] = 2.0;

// 1. First orthogonal basis vector is just v1 normalized
Vector u1 = v1.normalize();

// 2. Second vector removes its projection onto u1
float proj_scalar = v2.dot(u1);
Vector proj_v2_u1 = u1.multiply(proj_scalar);

Vector v2_orthogonal = new Vector(2);
v2_orthogonal.data[0] = v2.data[0] - proj_v2_u1.data[0];
v2_orthogonal.data[1] = v2.data[1] - proj_v2_u1.data[1];

Vector u2 = v2_orthogonal.normalize();

println(`Orthogonal Basis 1: [${u1.data[0]}, ${u1.data[1]}]`);
println(`Orthogonal Basis 2: [${u2.data[0]}, ${u2.data[1]}]`);
println(`Verification (Dot product should be ~0): ${u1.dot(u2)}`);
```

---

## 5.3 Spectral Theory: Eigenvalues and Eigenvectors

When a square matrix $A$ transforms a vector $x$, it usually knocks it off its original span (changing its direction). However, for certain special vectors, the transformation acts just like standard scalar multiplication.

These vectors are called **Eigenvectors** ($v$), and the scalar they are stretched or shrunk by is the **Eigenvalue** ($\lambda$).

$$Av = \lambda v$$

**Spectral Theory** is the study of a matrix through its eigenvalues and eigenvectors.

* If an eigenvalue is $> 1$, the transformation expands space along that eigenvector.
* If an eigenvalue is $< 1$ (but $> 0$), it compresses space.
* If an eigenvalue is $0$, the matrix entirely collapses that dimension, losing information (making the matrix singular/non-invertible).

### Eigendecomposition

For symmetric matrices (like covariance matrices in statistics), eigendecomposition isolates the axes along which a linear transformation acts as a simple scalar stretch or compression.

![Eigendecomposition](assets/eigendecomposition.png)

```cpp
import { Matrix } from "../../04. Matrices/code_examples/Matrix"
import { Vector } from "../../02. Vectors/code_examples/Vector"

Matrix M = new Matrix(2, 2);
M.set(0,0, 4.0); M.set(0,1, 1.0);
M.set(1,0, 1.0); M.set(1,1, 3.0);

println("Computing Analytical 2x2 Eigendecomposition...");

// 1. Calculate Trace and Determinant
float trace = M.get(0,0) + M.get(1,1);
float det = (M.get(0,0) * M.get(1,1)) - (M.get(0,1) * M.get(1,0));

// 2. Solve the Characteristic Equation: lambda^2 - trace*lambda + det = 0
float gap = sqrt((trace * trace) - (4.0 * det));
float lambda1 = (trace + gap) / 2.0;
float lambda2 = (trace - gap) / 2.0;

println(`Eigenvalue 1: ${lambda1}`);
println(`Eigenvalue 2: ${lambda2}`);

// 3. Find Eigenvectors by solving (M - lambda*I)v = 0
float a = M.get(0,0);
float b = M.get(0,1);

Vector v1 = new Vector(2);
v1.data[0] = b; 
v1.data[1] = lambda1 - a;
v1 = v1.normalize();

Vector v2 = new Vector(2);
v2.data[0] = b; 
v2.data[1] = lambda2 - a;
v2 = v2.normalize();

println(`Eigenvector 1: [${v1.data[0]}, ${v1.data[1]}]`);
println(`Eigenvector 2: [${v2.data[0]}, ${v2.data[1]}]`);
```

### Power Iteration

In graph algorithms (like Google's PageRank) and Markov chains, finding the dominant eigenvector (the one with the largest eigenvalue) is critical. We use numerical methods like **Power Iteration**.

![Power Iteration](assets/power_iteration.gif)

```cpp
import { Matrix } from "../../04. Matrices/code_examples/Matrix"
import { Vector } from "../../02. Vectors/code_examples/Vector"

Matrix A = new Matrix(2, 2);
A.set(0,0, 4.0); A.set(0,1, 1.0);
A.set(1,0, 2.0); A.set(1,1, 3.0);

// Initial random guess for the eigenvector
Vector b = new Vector(2);
b.data[0] = 1.0; b.data[1] = 1.0;
b = b.normalize();

println("Starting Power Iteration to find Dominant Eigenvalue...");

int iterations = 15;
for (int i = 0; i < iterations; i = i + 1) {
    Vector Ab = A.multiply_vector(b);
    b = Ab.normalize(); // Normalize forces convergence to the top eigenvector
}

// Rayleigh quotient to extract the eigenvalue: (A*b) dot b
Vector Ab_final = A.multiply_vector(b);
float eigenvalue = Ab_final.dot(b);

println(`Dominant Eigenvalue: ${eigenvalue}`);
println(`Dominant Eigenvector: [${b.data[0]}, ${b.data[1]}]`);
```

---

## 5.4 Solving Systems: Matrix Decompositions

Computing the direct inverse of a massive matrix ($A^{-1}$) is numerically unstable due to floating-point rounding errors and computationally explosive ($O(N^3)$). High-performance systems use **Decompositions** (factorizations) to break complex matrices into simpler matrices (usually triangular or orthogonal) that are trivially easy to solve via forward/backward substitution.

### 1. LU Decomposition

Factors a square matrix $A$ into a **Lower** triangular matrix ($L$) and an **Upper** triangular matrix ($U$). Standard for solving general square linear systems ($Ax = b$).

```cpp
import { Matrix } from "../../04. Matrices/code_examples/Matrix"

// Doolittle Algorithm for LU Decomposition
Matrix A = new Matrix(3, 3);
A.set(0,0, 4.0); A.set(0,1, 3.0); A.set(0,2, 2.0);
A.set(1,0, -2.0); A.set(1,1, 2.0); A.set(1,2, 3.0);
A.set(2,0, 3.0); A.set(2,1, -5.0); A.set(2,2, 2.0);

Matrix L = Matrix.identity(3);
Matrix U = new Matrix(3, 3);
int n = 3;

for (int i = 0; i < n; i = i + 1) {
    // Upper Triangular U
    for (int k = i; k < n; k = k + 1) {
        float sum = 0.0;
        for (int j = 0; j < i; j = j + 1) {
            sum = sum + (L.get(i, j) * U.get(j, k));
        }
        U.set(i, k, A.get(i, k) - sum);
    }

    // Lower Triangular L
    for (int k = i + 1; k < n; k = k + 1) {
        float sum = 0.0;
        for (int j = 0; j < i; j = j + 1) {
            sum = sum + (L.get(k, j) * U.get(j, i));
        }
        L.set(k, i, (A.get(k, i) - sum) / U.get(i, i));
    }
}
println(`LU Decomposition Complete.`);
```

![LU Decomposition](assets/lu_decomposition.png)

Once decomposed into $L$ and $U$, systems are solved in two $O(N^2)$ steps:

1. **Forward Substitution:** Solve $Ly = b$
2. **Backward Substitution:** Solve $Ux = y$

```cpp
import { Matrix } from "../../04. Matrices/code_examples/Matrix"
import { Vector } from "../../02. Vectors/code_examples/Vector"

Matrix L = Matrix.identity(3);
L.set(1,0, -0.5); 
L.set(2,0, 0.75); L.set(2,1, -2.0714);

Vector b = new Vector(3);
b.data[0] = 5.0; b.data[1] = -2.0; b.data[2] = 4.0;

Vector y = new Vector(3);
int n = 3;

for (int i = 0; i < n; i = i + 1) {
    float sum = 0.0;
    for (int j = 0; j < i; j = j + 1) {
        sum = sum + (L.get(i, j) * y.data[j]);
    }
    y.data[i] = (b.data[i] - sum) / L.get(i, i);
}
println(`Forward Substitution Result y: [${y.data[0]}, ${y.data[1]}, ${y.data[2]}]`);
```

```cpp
import { Matrix } from "../../04. Matrices/code_examples/Matrix"
import { Vector } from "../../02. Vectors/code_examples/Vector"

Matrix U = new Matrix(3, 3);
U.set(0,0, 4.0); U.set(0,1, 3.0); U.set(0,2, 2.0);
U.set(1,1, 3.5); U.set(1,2, 4.0);
U.set(2,2, 8.7857);

Vector y = new Vector(3);
y.data[0] = 5.0; y.data[1] = 0.5; y.data[2] = 1.2857;

Vector x = new Vector(3);
int n = 3;

for (int i = n - 1; i >= 0; i = i - 1) {
    float sum = 0.0;
    for (int j = i + 1; j < n; j = j + 1) {
        sum = sum + (U.get(i, j) * x.data[j]);
    }
    x.data[i] = (y.data[i] - sum) / U.get(i, i);
}
println(`Backward Substitution Result x: [${x.data[0]}, ${x.data[1]}, ${x.data[2]}]`);
```

### 2. Cholesky Decomposition

A much faster variant of LU decomposition, strictly for matrices that are symmetric and positive-definite (common in physics simulations and covariance matrices). It factors $A$ into $L L^T$.

```cpp
import { Matrix } from "../../04. Matrices/code_examples/Matrix"

Matrix A = new Matrix(3, 3);
A.set(0,0, 4.0); A.set(0,1, 12.0); A.set(0,2, -16.0);
A.set(1,0, 12.0); A.set(1,1, 37.0); A.set(1,2, -43.0);
A.set(2,0, -16.0); A.set(2,1, -43.0); A.set(2,2, 98.0);

Matrix L = new Matrix(3, 3);
int n = 3;

for (int i = 0; i < n; i = i + 1) {
    for (int j = 0; j <= i; j = j + 1) {
        float sum = 0.0;
        for (int k = 0; k < j; k = k + 1) {
            sum = sum + (L.get(i, k) * L.get(j, k));
        }

        if (i == j) {
            L.set(i, j, sqrt(A.get(i, i) - sum));
        } else {
            L.set(i, j, (A.get(i, j) - sum) / L.get(j, j));
        }
    }
}
println("Cholesky Lower Matrix L:");
println(`[${L.get(0,0)}, 0.0, 0.0]`);
```

### 3. QR Decomposition

Breaks $A$ into an orthogonal matrix ($Q$) and an upper triangular matrix ($R$). Excellent for finding Least Squares solutions in Machine Learning.

```cpp
import { Matrix } from "../../04. Matrices/code_examples/Matrix"
import { Vector } from "../../02. Vectors/code_examples/Vector"

// QR Decomposition using Gram-Schmidt (A = Q * R)
Matrix A = new Matrix(3, 3);
A.set(0,0, 12.0); A.set(0,1, -51.0); A.set(0,2, 4.0);
A.set(1,0, 6.0);  A.set(1,1, 167.0); A.set(1,2, -68.0);
A.set(2,0, -4.0); A.set(2,1, 24.0);  A.set(2,2, -41.0);

int n = 3;
Matrix Q = new Matrix(n, n);
Matrix R = new Matrix(n, n);

Vector[] a_cols = [new Vector(n), new Vector(n), new Vector(n)];
Vector[] u_cols = [new Vector(n), new Vector(n), new Vector(n)];
Vector[] e_cols = [new Vector(n), new Vector(n), new Vector(n)];

for (int i = 0; i < n; i = i + 1) {
    for (int j = 0; j < n; j = j + 1) {
        a_cols[i].data[j] = A.get(j, i);
    }
}

for (int i = 0; i < n; i = i + 1) {
    u_cols[i] = a_cols[i];
    for (int j = 0; j < i; j = j + 1) {
        float r_val = e_cols[j].dot(a_cols[i]);
        R.set(j, i, r_val);
        Vector proj = e_cols[j].multiply(r_val);
        
        for (int p = 0; p < n; p = p + 1) {
            u_cols[i].data[p] = u_cols[i].data[p] - proj.data[p];
        }
    }
    
    float norm = u_cols[i].magnitude();
    R.set(i, i, norm);
    e_cols[i] = u_cols[i].multiply(1.0 / norm);
    
    for (int j = 0; j < n; j = j + 1) {
        Q.set(j, i, e_cols[i].data[j]);
    }
}
println(`QR Decomp R[0,0]: ${R.get(0,0)}, Q[0,0]: ${Q.get(0,0)}`);
```

![QR Decomposition](assets/qr_decomposition.png)

QR decomposition is the preferred method to solve Least-Squares problems ($Ax \approx b$) such as Linear Regression or Curve Fitting:

```cpp
import { Matrix } from "../../04. Matrices/code_examples/Matrix"
import { Vector } from "../../02. Vectors/code_examples/Vector"

// A: 3x2 matrix (3 data points, 2 features including intercept)
Matrix A = new Matrix(3, 2);
A.set(0,0, 1.0); A.set(0,1, 1.0);
A.set(1,0, 1.0); A.set(1,1, 2.0);
A.set(2,0, 1.0); A.set(2,1, 3.0);

// b: 3x1 target vector
Vector b = new Vector(3);
b.data[0] = 1.0; b.data[1] = 2.0; b.data[2] = 2.0;

// 1. Compute QR Decomposition of A (Gram-Schmidt)
Vector a1 = new Vector(3); 
a1.data[0] = A.get(0,0); a1.data[1] = A.get(1,0); a1.data[2] = A.get(2,0);
Vector a2 = new Vector(3); 
a2.data[0] = A.get(0,1); a2.data[1] = A.get(1,1); a2.data[2] = A.get(2,1);

Vector e1 = a1.normalize();
float r00 = e1.dot(a1);
float r01 = e1.dot(a2);

Vector proj_a2_e1 = e1.multiply(r01);
Vector u2 = new Vector(3);
for (int i = 0; i < 3; i = i + 1) {
    u2.data[i] = a2.data[i] - proj_a2_e1.data[i];
}

Vector e2 = u2.normalize();
float r11 = e2.dot(a2);

Matrix Q = new Matrix(3, 2);
for (int i = 0; i < 3; i = i + 1) {
    Q.set(i, 0, e1.data[i]);
    Q.set(i, 1, e2.data[i]);
}

Matrix R = new Matrix(2, 2);
R.set(0,0, r00); R.set(0,1, r01);
R.set(1,0, 0.0); R.set(1,1, r11);

// 2. Solve R * x = Q^T * b
Matrix Q_T = Q.transpose();
Vector QT_b = Q_T.multiply_vector(b);

// Backward substitution for 2x2 R matrix
Vector x = new Vector(2);
x.data[1] = QT_b.data[1] / R.get(1,1);
x.data[0] = (QT_b.data[0] - R.get(0,1) * x.data[1]) / R.get(0,0);

println("Least Squares Solution (Linear Regression):");
println(`Intercept (x0): ${x.data[0]}`);
println(`Slope (x1): ${x.data[1]}`);
```

---

## 5.5 SVD, PCA, and Low-Rank Approximations

### Singular Value Decomposition Theorem

SVD is the most powerful tool in linear algebra. While eigenvectors only apply to square matrices, **SVD can decompose *any* matrix** (even rectangular ones) into three highly informative matrices:

$$A = U \Sigma V^T$$

1. **$U$ (Left Singular Vectors):** Orthogonal matrix representing the outputs' basis.
2. **$\Sigma$ (Singular Values):** A diagonal matrix containing non-negative scalars in descending order. These dictate the "importance" or "variance" captured by each respective dimension.
3. **$V^T$ (Right Singular Vectors):** Orthogonal matrix representing the inputs' basis.

![SVD](assets/svd.jpg)

```cpp
import { Matrix } from "../../04. Matrices/code_examples/Matrix"

// U: Left Singular Vectors (Orthogonal)
Matrix U = new Matrix(2, 2);
U.set(0,0, 0.8506); U.set(0,1, -0.5257);
U.set(1,0, 0.5257); U.set(1,1, 0.8506);

// Sigma: Singular Values (Diagonal, descending importance)
Matrix Sigma = new Matrix(2, 2);
Sigma.set(0,0, 8.713); Sigma.set(0,1, 0.0);
Sigma.set(1,0, 0.0);   Sigma.set(1,1, 3.328);

// V^T: Right Singular Vectors (Orthogonal, Transposed)
Matrix VT = new Matrix(2, 2);
VT.set(0,0, 0.3863); VT.set(0,1, 0.9223);
VT.set(1,0, -0.9223); VT.set(1,1, 0.3863);

// Construct A = U * Sigma * V^T
Matrix U_Sigma = U.multiply(Sigma);
Matrix A = U_Sigma.multiply(VT);

println("Original Matrix A reconstructed from SVD components:");
println(`[${A.get(0,0)}, ${A.get(0,1)}]`);
println(`[${A.get(1,0)}, ${A.get(1,1)}]`);
```

### Low-Rank Approximations

Because the singular values in $\Sigma$ are sorted by importance, we can artificially set the smallest values to `0.0`. Re-multiplying the matrices yields a **Low-Rank Approximation** of $A$.

This is how modern AI compresses massive datasets: by dropping the "noise" dimensions and keeping only the top $k$ singular values (Truncated SVD), drastically reducing memory and compute costs with minimal loss of accuracy. Techniques like **LoRA (Low-Rank Adaptation)** for fine-tuning LLMs rely heavily on this mathematical guarantee.

![Low-Rank Approximation](assets/low_rank_approximation.ppm)

```cpp
import { Matrix } from "../../04. Matrices/code_examples/Matrix"

// Demonstrating a Rank-1 Approximation (Outer Product u * v^T)
Matrix U = new Matrix(3, 1);
U.set(0,0, 1.0); 
U.set(1,0, 2.0); 
U.set(2,0, 3.0);
    
Matrix V_T = new Matrix(1, 3);
V_T.set(0,0, 0.5); 
V_T.set(0,1, 1.0); 
V_T.set(0,2, 1.5);
    
// Approximate Matrix A = U * V^T
Matrix A_approx = U.multiply(V_T);

println("Rank-1 Approximated Matrix A:");
println(`[${A_approx.get(0,0)}, ${A_approx.get(0,1)}, ${A_approx.get(0,2)}]`);

```

### Principal Component Analysis (PCA)

PCA is a statistical procedure for dimensionality reduction that is directly powered by SVD.

1. Center the dataset (subtract the mean).
2. Compute the Covariance Matrix.
3. Perform SVD (or eigendecomposition) to find the Principal Components.

![PCA](assets/pca.png)

```cpp
import { Matrix } from "../../04. Matrices/code_examples/Matrix"

// Dataset X: 3 samples, 2 dimensions (features)
Matrix X = new Matrix(3, 2);
X.set(0,0, 2.5); X.set(0,1, 2.4);
X.set(1,0, 0.5); X.set(1,1, 0.7);
X.set(2,0, 2.2); X.set(2,1, 2.9);

// 1. Compute mean of each column
float mean0 = (X.get(0,0) + X.get(1,0) + X.get(2,0)) / 3.0;
float mean1 = (X.get(0,1) + X.get(1,1) + X.get(2,1)) / 3.0;

// 2. Mean-Center the data
Matrix X_centered = new Matrix(3, 2);
for (int i = 0; i < 3; i = i + 1) {
    X_centered.set(i, 0, X.get(i, 0) - mean0);
    X_centered.set(i, 1, X.get(i, 1) - mean1);
}

// 3. Compute Covariance Matrix: Cov = X^T * X / (N - 1)
Matrix X_T = X_centered.transpose();
Matrix Cov = X_T.multiply(X_centered);

for (int i = 0; i < 2; i = i + 1) {
    for (int j = 0; j < 2; j = j + 1) {
        Cov.set(i, j, Cov.get(i, j) / 2.0); // N - 1 = 3 - 1 = 2
    }
}

println("PCA Covariance Matrix (Ready for Eigendecomposition):");
println(`[${Cov.get(0,0)}, ${Cov.get(0,1)}]`);
```

The resulting orthogonal vectors from the decomposition are the directions of maximum variance. Projecting high-dimensional data onto the top principal components allows us to safely compress datasets while preserving core geometric relationships.

![PCA Reduced Dimensions](assets/pca_reduced_dimensions.png)

```cpp
import { Vector } from "../../02. Vectors/code_examples/Vector"
import { Matrix } from "../../04. Matrices/code_examples/Matrix"

Matrix X = new Matrix(3, 2);
X.set(0,0, 2.5); X.set(0,1, 2.4);
X.set(1,0, 0.5); X.set(1,1, 0.7);
X.set(2,0, 2.2); X.set(2,1, 2.9);

// 1. Mean-Center the data
float mean0 = (X.get(0,0) + X.get(1,0) + X.get(2,0)) / 3.0;
float mean1 = (X.get(0,1) + X.get(1,1) + X.get(2,1)) / 3.0;

Matrix X_centered = new Matrix(3, 2);
for (int i = 0; i < 3; i = i + 1) {
    X_centered.set(i, 0, X.get(i, 0) - mean0);
    X_centered.set(i, 1, X.get(i, 1) - mean1);
}

// 2. Define the first Principal Component (PC1)
// For this highly correlated data, PC1 points roughly at a 45-degree angle.
Vector pc1 = new Vector(2);
pc1.data[0] = 0.67787; 
pc1.data[1] = 0.73517;

println("Projecting 2D data down to 1D Principal Component...");

// 3. Project each 2D point onto the 1D PC1 axis (dot product)
Vector projected_1D = new Vector(3);
for (int i = 0; i < 3; i = i + 1) {
    float x0 = X_centered.get(i, 0);
    float x1 = X_centered.get(i, 1);
    projected_1D.data[i] = (x0 * pc1.data[0]) + (x1 * pc1.data[1]);
}

for (int i = 0; i < 3; i = i + 1) {
    println(`Point ${i} Original (2D): [${X.get(i,0)}, ${X.get(i,1)}] -> Compressed (1D): ${projected_1D.data[i]}`);
}
```
