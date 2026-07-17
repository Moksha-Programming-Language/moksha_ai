# 4. Matrices

In Artificial Intelligence and high-performance computing, if vectors represent individual data points (like an embedding), **matrices** represent the _transformations_ applied to that data. The weights of a Neural Network's linear layer, the self-attention scores in a Transformer, and the affine transformations in a 3D graphics engine are all mathematically defined as matrices.

At the hardware level, a matrix is simply a 2D tensor mapped onto 1D contiguous memory. Efficient matrix manipulation is the single most important factor in AI workload performance.

---

## 4.1 Dense vs. Sparse Matrices & Memory Layout

Before performing math on a matrix, we must decide how to map a 2D grid into the 1D physical RAM of the CPU or GPU.

- **Dense Matrices:** Every element (including zeros) is explicitly stored in memory. In Moksha, dense matrices use **Row-Major Order**, meaning consecutive elements of a row are stored contiguously in memory. This is highly optimized for SIMD vectorization.
  - _Formula:_ `index = (row * num_cols) + col`
- **Sparse Matrices:** Matrices where the vast majority of elements are zero (e.g., graph adjacency matrices, user-item recommendation interactions). Storing them densely wastes memory. Instead, they are stored using formats like **CSR (Compressed Sparse Row)** or **COO (Coordinate List)**, which only store non-zero values and their coordinates.

![Dense vs. Sparse Matrices & Memory Layout](assets/sparse_dense.gif)

```cpp
import { Matrix } from "Matrix"

// Demonstrating Row-Major 1D underlying memory layout
Matrix mat = new Matrix(3, 3);
mat.set(1, 2, 99.9);

println(`Matrix size: ${mat.rows}x${mat.cols}`);
println(`Total elements in 1D array: ${mat.rows * mat.cols}`);
println(`Value at (1, 2): ${mat.get(1, 2)}`);
```

![CSR Matrix](assets/csr_layout.png)

```cpp
import { Matrix, CSRMatrix } from "Matrix"

// Represents a 4x4 matrix with only 3 non-zero elements
CSRMatrix sparse = new CSRMatrix(4, 4);
sparse.allocate(3); // 3 non-zero elements

// Elements: 5.0 at (0, 1), 8.0 at (1, 2), 3.0 at (3, 3)
sparse.values[0] = 5.0; sparse.col_indices[0] = 1;
sparse.values[1] = 8.0; sparse.col_indices[1] = 2;
sparse.values[2] = 3.0; sparse.col_indices[2] = 3;

// Row pointer encodes the start/end index of values per row
sparse.row_ptr[0] = 0;
sparse.row_ptr[1] = 1; // Row 0 has 1 element
sparse.row_ptr[2] = 2; // Row 1 has 1 element
sparse.row_ptr[3] = 2; // Row 2 is empty
sparse.row_ptr[4] = 3; // Row 3 has 1 element

println(`CSR Matrix initialized: ${sparse.rows}x${sparse.cols}`);
println(`Total non-zero elements: ${length(sparse.values)}`);
```

---

## 4.2 Basic Matrix Operations

### Addition & Subtraction

Matrix addition and subtraction are strictly element-wise operations. They require both matrices to have the exact same dimensions ($M \times N$). Because they are element-wise and our data is contiguous, these loops are easily auto-vectorized by the LLVM backend into AVX/NEON instructions.

$$ C_{ij} = A_{ij} \pm B_{ij} $$

```cpp
public Matrix add(Matrix other) {
    if (this.rows != other.rows || this.cols != other.cols) {
        println("Error: Matrix dimension mismatch");
        return new Matrix(0, 0);
    }
    Matrix res = new Matrix(this.rows, this.cols);
    int total = this.rows * this.cols;
    for (int i = 0; i < total; i = i + 1) {
        res.data[i] = this.data[i] + other.data[i];
    }
    return res;
}

public Matrix subtract(Matrix other) {
    if (this.rows != other.rows || this.cols != other.cols) {
        println("Error: Matrix dimension mismatch");
        return new Matrix(0, 0);
    }
    Matrix res = new Matrix(this.rows, this.cols);
    int total = this.rows * this.cols;
    for (int i = 0; i < total; i = i + 1) {
        res.data[i] = this.data[i] - other.data[i];
    }
    return res;
}
```

---

## 4.3 Matrix Multiplication & The Identity Matrix

### Dense Matrix Multiplication

Matrix multiplication (MatMul or GEMM - General Matrix Multiplication) is not element-wise. To multiply matrix $A$ ($M \times K$) by matrix $B$ ($K \times N$), you calculate the dot product of the $i$-th row of $A$ and the $j$-th column of $B$.

$$ C_{ij} = \sum_{k=1}^{K} A_{ik} B_{kj} $$

The resulting matrix $C$ will have dimensions $M \times N$. This operation has a computational complexity of $O(M \cdot K \cdot N)$.

![Matrix Multiplication](assets/matrix_multiplication.jpg)

```cpp
public Matrix multiply(Matrix B) {
    if (this.cols != B.rows) {
        println("Error: Inner dimensions must match");
        return new Matrix(0, 0);
    }
    Matrix C = new Matrix(this.rows, B.cols);
    for (int i = 0; i < this.rows; i = i + 1) {
        for (int j = 0; j < B.cols; j = j + 1) {
            float sum = 0.0;
            for (int k = 0; k < this.cols; k = k + 1) {
                sum = sum + (this.get(i, k) * B.get(k, j));
            }
            C.set(i, j, sum);
        }
    }
    return C;
}

public static Matrix identity(int size) {
    Matrix I = new Matrix(size, size);
    for (int i = 0; i < size; i = i + 1) {
        for (int j = 0; j < size; j = j + 1) {
            if (i == j) {
                I.set(i, j, 1.0);
            } else {
                I.set(i, j, 0.0);
            }
        }
    }
    return I;
}
```

### Matrix-Vector Multiplication (Dense & Sparse)

Projecting a vector through a transformation matrix is foundational for evaluating neural network layers ($y = Wx + b$). Doing this efficiently across dense matrices and sparse matrices (SpMV) is critical.

![Matrix-Vector Multiplication](assets/matrix_vector_multiplication.png)

```cpp
import { Matrix } from "Matrix"
import { Vector } from "../../02. Vectors/code_examples/Vector"

Matrix weights = new Matrix(2, 3);
weights.set(0,0, 1.0); weights.set(0,1, -1.0); weights.set(0,2, 2.0);
weights.set(1,0, 0.0); weights.set(1,1, -3.0); weights.set(1,2, 1.0);

Vector inpt = new Vector(3);
inpt.data[0] = 2.0; inpt.data[1] = 1.0; inpt.data[2] = 0.0;

// Y = W * X
Vector output = weights.multiply_vector(inpt);
println(`Y[0] = ${output.data[0]}`);
println(`Y[1] = ${output.data[1]}`);
```

```cpp
import { Matrix, CSRMatrix } from "Matrix"
import { Vector } from "../../02. Vectors/code_examples/Vector"

CSRMatrix sparse = new CSRMatrix(3, 3);
sparse.allocate(3);
sparse.values[0] = 2.0; sparse.col_indices[0] = 1;
sparse.values[1] = 4.0; sparse.col_indices[1] = 2;
sparse.values[2] = 5.0; sparse.col_indices[2] = 0;
sparse.row_ptr[0] = 0; sparse.row_ptr[1] = 1; sparse.row_ptr[2] = 2; sparse.row_ptr[3] = 3;

Vector x = new Vector(3);
x.data[0] = 1.0; x.data[1] = 2.0; x.data[2] = 3.0;

// Extremely fast memory-bound SpMV
Vector y = sparse.multiply_vector(x);
println(`SpMV Result Y: [${y.data[0]}, ${y.data[1]}, ${y.data[2]}]`);
```

### The Identity Matrix

The Identity Matrix ($I$) is a square matrix with `1.0` on the main diagonal and `0.0` everywhere else. Multiplying any matrix by the identity matrix leaves it unchanged ($A \times I = A$).

```cpp
import { Matrix } from "Matrix"

Matrix I = Matrix.identity(3);
println("Identity Matrix (3x3):");
println(`[${I.get(0,0)}, ${I.get(0,1)}, ${I.get(0,2)}]`);
println(`[${I.get(1,0)}, ${I.get(1,1)}, ${I.get(1,2)}]`);
println(`[${I.get(2,0)}, ${I.get(2,1)}, ${I.get(2,2)}]`);
```

---

## 4.4 Cache-Aware & Block Matrix Multiplication

The naïve multiplication loop (`i, j, k`) is incredibly slow for large AI matrices. Why? **Cache Thrashing.**
While it reads the rows of matrix $A$ contiguously (cache-friendly), it reads the columns of matrix $B$ by jumping across memory rows. The CPU loads a 64-byte cache line for $B$, uses one float, and discards the rest, bottlenecking the entire system on RAM latency.

### Cache-Aware Tiling (Block Multiplication)

To solve this, HPC engineers use **Block Matrix Multiplication**. By dividing matrices $A$ and $B$ into smaller "tiles" (e.g., $16 \times 16$ or $32 \times 32$) that fit entirely within the CPU's ultra-fast L1 cache, we can perform all necessary arithmetic on that chunk of data before evicting it.

![Block Matrix Multiplication](assets/block_multiplication.png)

```cpp
import { Matrix } from "Matrix"

// Using a slightly larger matrix to demonstrate the tiling bounds checking
Matrix A = new Matrix(32, 32);
Matrix B = new Matrix(32, 32);

A.set(0,0, 2.0); A.set(31,31, 3.0);
B.set(0,0, 4.0); B.set(31,31, 5.0);

Matrix C = A.multiply_tiled(B);
println(`Tiled MatMul C[0,0]: ${C.get(0,0)}`);
println(`Tiled MatMul C[31,31]: ${C.get(31,31)}`);
```

---

## 4.5 Transpose

The Transpose of a matrix ($A^T$) flips the matrix over its main diagonal, switching rows into columns.
$$ A^T_{ij} = A_{ji} $$

![Matrix Transpose](assets/matrix_transpose.png)

```cpp
import { Matrix } from "Matrix"

Matrix A = new Matrix(2, 3);
A.set(0,0, 1.0); A.set(0,1, 2.0); A.set(0,2, 3.0);
A.set(1,0, 4.0); A.set(1,1, 5.0); A.set(1,2, 6.0);

Matrix AT = A.transpose();
println(`Original size: ${A.rows}x${A.cols}`);
println(`Transposed size: ${AT.rows}x${AT.cols}`);
println(`A[0,2] = ${A.get(0,2)} -> AT[2,0] = ${AT.get(2,0)}`);
```

---

## 4.6 Determinants, Inverse, & Rank

### Determinants & Inverses

The determinant is a scalar value calculated from a square matrix that describes how the linear transformation scales space. The inverse of a matrix ($A^{-1}$) is a matrix that, when multiplied by $A$, yields the identity matrix $I$.

_Crucially, a matrix is only invertible if its determinant is non-zero._ 

```cpp
public float determinant2x2() {
    if (this.rows != 2 || this.cols != 2) {
        println("Error: Determinant requires 2x2 matrix");
        return 0.0;
    }
    return (this.get(0, 0) * this.get(1, 1)) - (this.get(0, 1) * this.get(1, 0));
}
```

```cpp
public Matrix inverse2x2() {
    if (this.rows != 2 || this.cols != 2) return new Matrix(0, 0);
    float a = this.get(0, 0); float b = this.get(0, 1);
    float c = this.get(1, 0); float d = this.get(1, 1);

    float det = (a * d) - (b * c);
    if (is_close(det, 0.0, 1e-6)) {
        println("Error: Matrix is singular");
        return new Matrix(0, 0);
    }

    float inv_det = 1.0 / det;
    Matrix inv = new Matrix(2, 2);
    inv.set(0, 0, d * inv_det);
    inv.set(0, 1, -b * inv_det);
    inv.set(1, 0, -c * inv_det);
    inv.set(1, 1, a * inv_det);

    return inv;
}
```

### Matrix Rank & Low-Rank Approximation

The **Rank** of a matrix is the maximum number of linearly independent column (or row) vectors in the matrix. In Deep Learning, techniques like **LoRA (Low-Rank Adaptation)** rely heavily on the idea that despite neural networks having massive weight matrices, the _actual_ learned transformations occupy a much lower-rank subspace. We can simulate a massive matrix by multiplying two smaller ones.

```cpp
import { Matrix } from "Matrix"

// Demonstrating Rank-1 Approximation (Outer Product u * v^T)
Matrix u = new Matrix(3, 1);
u.set(0,0, 1.0); u.set(1,0, 2.0); u.set(2,0, 3.0);

Matrix v = new Matrix(1, 3);
v.set(0,0, 0.5); v.set(0,1, 1.0); v.set(0,2, 1.5);

// M = u * v (A 3x3 matrix constructed entirely from a 3x1 and 1x3 vector)
Matrix M = u.multiply(v);

println(`Low rank matrix M[2,2] = ${M.get(2,2)}`);
```

---

## 4.7 Linear Systems & Matrix Decomposition

Many scientific computing and optimization problems reduce to solving a system of linear equations in the form:
$$ Ax = b $$

```cpp
import { Matrix } from "Matrix"
import { Vector } from "../../02. Vectors/code_examples/Vector"

// Solve Ax = b
Matrix A = new Matrix(2, 2);
A.set(0,0, 2.0); A.set(0,1, 1.0);
A.set(1,0, 1.0); A.set(1,1, 3.0);

Vector b = new Vector(2);
b.data[0] = 5.0; b.data[1] = 10.0;

Matrix A_inv = A.inverse2x2();
Vector x = A_inv.multiply_vector(b);

println(`Solution x0: ${x.data[0]}`);
println(`Solution x1: ${x.data[1]}`);
```

### Matrix Decomposition Basics

Instead of inverting (which is numerically unstable for large matrices), systems programmers use **Decomposition** to break $A$ down into highly stable triangular or orthogonal matrices.

1. **LU Decomposition:** Breaks $A$ into a Lower triangular matrix ($L$) and an Upper triangular matrix ($U$). Standard for solving general square linear systems.
2. **QR Decomposition:** Breaks $A$ into an orthogonal matrix ($Q$) and an upper triangular matrix ($R$). Excellent for finding Least Squares solutions in Machine Learning.

```cpp
import { Matrix } from "Matrix"

// Conceptual Demonstration of LU factors reproducing A
Matrix L = Matrix.identity(3);
L.set(1, 0, 0.5);
L.set(2, 0, 0.2); L.set(2, 1, 0.8);

Matrix U = new Matrix(3, 3);
U.set(0,0, 2.0); U.set(0,1, 1.0); U.set(0,2, 1.0);
U.set(1,1, 3.0); U.set(1,2, 2.0);
U.set(2,2, 4.0);

// A = L * U
Matrix A = L.multiply(U);

println("Reconstructed Matrix A from L and U:");
println(`A[1,0] = ${A.get(1,0)}`);

```

```cpp
import { Matrix } from "Matrix"
import { Vector } from "../../02. Vectors/code_examples/Vector"

Matrix A = new Matrix(2, 2);
A.set(0, 0, 1.0); A.set(0, 1, 1.0);
A.set(1, 0, 0.0); A.set(1, 1, 1.0);

// Gram-Schmidt process extracts orthogonal columns
Vector a1 = new Vector(2); a1.data[0] = A.get(0, 0); a1.data[1] = A.get(1, 0);
Vector a2 = new Vector(2); a2.data[0] = A.get(0, 1); a2.data[1] = A.get(1, 1);

Vector e1 = a1.normalize();
float r00 = e1.dot(a1);
float r01 = e1.dot(a2);

Vector proj_a2_e1 = e1.multiply(r01);
Vector u2 = new Vector(2);
u2.data[0] = a2.data[0] - proj_a2_e1.data[0];
u2.data[1] = a2.data[1] - proj_a2_e1.data[1];

Vector e2 = u2.normalize();
float r11 = e2.dot(a2);

// Construct Q Matrix (Orthogonal Basis)
Matrix Q = new Matrix(2, 2);
Q.set(0, 0, e1.data[0]); Q.set(0, 1, e2.data[0]);
Q.set(1, 0, e1.data[1]); Q.set(1, 1, e2.data[1]);

// Construct R Matrix (Upper Triangular)
Matrix R = new Matrix(2, 2);
R.set(0, 0, r00); R.set(0, 1, r01);
R.set(1, 0, 0.0); R.set(1, 1, r11);

```

### Eigenvectors and Power Iteration

Power Iteration is an iterative algorithm used to find the dominant **Eigenvalue** and **Eigenvector** of a matrix. This algorithm mathematically underpins Google's PageRank algorithm and forms the basis for Principal Component Analysis (PCA) in data science.

```cpp
import { Matrix } from "Matrix"
import { Vector } from "../../02. Vectors/code_examples/Vector"

Matrix A = new Matrix(2, 2);
A.set(0,0, 4.0); A.set(0,1, 1.0);
A.set(1,0, 2.0); A.set(1,1, 3.0);

// Initial random guess for the eigenvector
Vector b = new Vector(2);
b.data[0] = 1.0; b.data[1] = 1.0;
b = b.normalize();

int iterations = 10;
for (int i = 0; i < iterations; i = i + 1) {
    Vector Ab = A.multiply_vector(b);
    b = Ab.normalize(); // Converges toward dominant eigenspace
}

Vector Ab_final = A.multiply_vector(b);
float eigenvalue = Ab_final.dot(b);

println(`Dominant Eigenvalue: ${eigenvalue}`);
println(`Dominant Eigenvector: [${b.data[0]}, ${b.data[1]}]`);
```
