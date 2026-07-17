# 12. Tensors

While classical machine learning often relies on 1D vectors and 2D matrices, modern numerical computing and deep learning require a more generalized data structure: the **Tensor**.

A tensor is an N-dimensional array of numbers. It is the fundamental building block of all modern AI frameworks (PyTorch, TensorFlow, JAX). Understanding how tensors are structured in memory is critical for writing high-performance numerical software.

---

## 12.1 Core Tensor Architecture

At a hardware level, RAM is strictly 1-dimensional (a flat line of memory addresses). A Tensor is simply a mathematical abstraction layered over a flat 1D array using metadata (Shape and Strides).

Here is the foundational `Tensor` class in Moksha that we will use throughout this chapter:

```cpp
public ref class Tensor {
    public float[] data;
    public int[] shape;
    public int[] strides;
    public int rank;
    public int size;
    public int offset; // Crucial for Tensor Views and Slicing without copying

    constructor(int r, int[] s) {
        this.rank = r;
        this.shape = []; resize(this.shape, r);
        this.strides = []; resize(this.strides, r);
        this.offset = 0;

        int total_size = 1;
        for (int i = 0; i < r; i = i + 1) {
            this.shape[i] = s[i];
            total_size = total_size * s[i];
        }
        this.size = total_size;
        
        this.data = []; resize(this.data, total_size);

        // Compute default Row-Major (C-Contiguous) strides
        int current_stride = 1;
        for (int i = r - 1; i >= 0; i = i - 1) {
            this.strides[i] = current_stride;
            current_stride = current_stride * this.shape[i];
        }
    }
    
    // Resolves an N-Dimensional index to a 1D flat memory index
    public int get_flat_index(int[] indices) {
        int flat_idx = this.offset;
        for (int i = 0; i < this.rank; i = i + 1) {
            flat_idx = flat_idx + (indices[i] * this.strides[i]);
        }
        return flat_idx;
    }

    public float get(int[] indices) { return this.data[this.get_flat_index(indices)]; }
    public void set(int[] indices, float val) { this.data[this.get_flat_index(indices)] = val; }
}
```

### Tensor Ranks & Shapes

* **Rank 0:** Scalar (Magnitude only, e.g., `5.0`)
* **Rank 1:** Vector (Magnitude and direction, e.g., `[1.0, 2.0, 3.0]`)
* **Rank 2:** Matrix (Grid of numbers, e.g., an image in grayscale)
* **Rank 3:** 3D Tensor (e.g., an RGB image with Height $\times$ Width $\times$ Color Channels)
* **Rank 4:** 4D Tensor (e.g., a Batch of RGB images)

```cpp
void main() {
    int[] shape_3d = [4, 256, 256]; // e.g., Batch of 4 grayscale images (256x256)
    Tensor img_batch = new Tensor(3, shape_3d);

    println(`Tensor Rank (Dimensions): ${img_batch.rank}`); // 3
    println(`Tensor Shape: (${img_batch.shape[0]}, ${img_batch.shape[1]}, ${img_batch.shape[2]})`); // (4, 256, 256)
    println(`Total Elements in RAM: ${img_batch.size}`); // 262144
}
```

### Tensor Strides & Flattened Memory

**Strides** are the secret engine of tensor math. A stride is the number of memory locations (or bytes) you must skip to move to the next element along a specific axis.

```cpp
void main() {
    int[] shape = [2, 3, 4]; 
    Tensor t = new Tensor(3, shape);

    println("Automatically Computed Row-Major Strides:");
    println(`Axis 0 (Depth) Stride: ${t.strides[0]}`); // Expect 3 * 4 = 12
    println(`Axis 1 (Rows)  Stride: ${t.strides[1]}`); // Expect 4
    println(`Axis 2 (Cols)  Stride: ${t.strides[2]}`); // Expect 1
}
```

---

## 12.2 Memory Management

### Memory Layouts

How is a 2D grid flattened into 1D RAM?

* **Row-Major (C-Contiguous):** Stores data row by row. Moving across columns is fast. Default in C, C++, Python (NumPy), and Moksha.
* **Column-Major (Fortran-Contiguous):** Stores data column by column. Moving down rows is fast.

```cpp
void main() {
    int[] shape = [3, 3];
    Tensor t = new Tensor(2, shape); // Defaults to Row-Major (3, 1)
    
    // Manually override strides to create Column-Major layout (Fortran-Contiguous)
    t.strides[0] = 1;          // Moving down a row takes 1 step
    t.strides[1] = t.shape[0]; // Moving across a column skips the whole row
    
    println(`Column-Major Strides: (${t.strides[0]}, ${t.strides[1]})`);
}
```

### Contiguous Memory

A tensor is **contiguous** if its elements are stored sequentially in memory without any gaps. If you iterate through a contiguous tensor, the CPU cache perfectly pre-fetches the next numbers.

```cpp
public bool is_c_contiguous(Tensor t) {
    int expected_stride = 1;
    for (int i = t.rank - 1; i >= 0; i = i - 1) {
        if (t.strides[i] != expected_stride) return false;
        expected_stride = expected_stride * t.shape[i];
    }
    return true;
}
```

### Tensor Views vs. Copies

* **View:** An $O(1)$ operation that returns a new Tensor object pointing to the *exact same* underlying 1D data array, but with different Shape and Stride metadata.
* **Copy:** An $O(N)$ operation that creates a brand new 1D array in memory and duplicates the data into it.

```cpp
// Inside Tensor.mox:
public Tensor create_view() {
    Tensor v = new Tensor(this.rank, this.shape);
    v.data = this.data; // Share memory reference! Zero-copy.
    v.offset = this.offset;
    v.size = this.size;
    for (int i = 0; i < this.rank; i = i + 1) {
        v.shape[i] = this.shape[i];
        v.strides[i] = this.strides[i];
    }
    return v;
}

void main() {
    int[] shape = [2, 2];
    Tensor original = new Tensor(2, shape);
    original.set([0, 0], 99.0);

    Tensor view_tensor = original.create_view();
    original.set([0, 0], 42.0); // Modifying original modifies the view!

    println(`View Tensor [0,0]: ${view_tensor.get([0,0])}`); // Outputs 42
}
```

---

## 12.3 Tensor Manipulation

### Tensor Indexing & Slicing

* **Indexing:** Accessing a single scalar value.
* **Slicing:** Extracting a sub-tensor using ranges. Slicing rarely copies data. Instead, it creates a **View** by adjusting the starting memory offset pointer.

```cpp
// Slices the first dimension. Returns a View, not a Copy!
public Tensor slice_first_dim(Tensor orig, int start_idx) {
    Tensor slice = orig.create_view();
    slice.rank = orig.rank - 1; // Reduce rank
    for (int i = 0; i < slice.rank; i = i + 1) {
        slice.shape[i] = orig.shape[i + 1];
        slice.strides[i] = orig.strides[i + 1];
    }
    // Shift the memory offset pointer to the start of the slice
    slice.offset = orig.offset + (start_idx * orig.strides[0]);
    return slice;
}
```

### Tensor Reshaping

Changing the layout without changing the underlying data simply involves updating the metadata.

```cpp
// Reshapes a tensor in O(1) time without moving data
public void reshape(Tensor t, int r, int[] new_shape) {
    t.rank = r;
    for (int i = 0; i < r; i = i + 1) t.shape[i] = new_shape[i];
    
    int current_stride = 1;
    for (int i = r - 1; i >= 0; i = i - 1) {
        t.strides[i] = current_stride;
        current_stride = current_stride * t.shape[i];
    }
}
```

### Tensor Transposition

In a modern Tensor framework, transposition is an $O(1)$ **View** operation. You simply swap the strides! Notice that reading the transposed view will cause cache misses because the memory is now non-contiguous.

```cpp
// O(1) Transpose via Stride Swapping
public Tensor transpose_2d(Tensor orig) {
    Tensor t = orig.create_view();
    
    // Swap shapes
    int temp_s = t.shape[0];
    t.shape[0] = t.shape[1];
    t.shape[1] = temp_s;
    
    // Swap strides
    int temp_st = t.strides[0];
    t.strides[0] = t.strides[1];
    t.strides[1] = temp_st;
    
    return t;
}
```

---

## 12.4 Advanced Operations

### Broadcasting

Broadcasting allows element-wise operations (like addition or multiplication) between tensors of different shapes *without* copying data.

* **Under the hood:** The framework sets the stride of the vector's expanded axis to `0`. When the CPU asks for the "next" row of the vector, a stride of `0` means the memory pointer doesn't move, mathematically repeating the vector infinitely with zero RAM cost.

```cpp
public Tensor broadcast_axis(Tensor orig, int axis_to_broadcast, int new_size) {
    Tensor b = orig.create_view();
    b.shape[axis_to_broadcast] = new_size;
    b.strides[axis_to_broadcast] = 0; // The magic of broadcasting
    return b;
}
```

### Tensor Contraction

A generalization of the vector dot product and matrix multiplication to $N$ dimensions. Often expressed using Einstein Summation Notation (`einsum("ik,kj->ij", A, B)`).

```cpp
public Tensor contract_2d(Tensor A, Tensor B) {
    if (A.shape[1] != B.shape[0]) return new Tensor(0, [0]);
    int[] c_shape = [A.shape[0], B.shape[1]];
    Tensor C = new Tensor(2, c_shape);
    
    for (int i = 0; i < A.shape[0]; i = i + 1) {
        for (int j = 0; j < B.shape[1]; j = j + 1) {
            float sum = 0.0;
            for (int k = 0; k < A.shape[1]; k = k + 1) {
                sum = sum + (A.get([i, k]) * B.get([k, j]));
            }
            C.set([i, j], sum);
        }
    }
    return C;
}
```

### Batch Operations

In Machine Learning, we almost never process one item at a time. We process in **Batches** to leverage GPU parallelism. Batch Matrix Multiplication (BMM) is a critical operation (`(B, M, K) * (B, K, N) -> (B, M, N)`).

```cpp
public Tensor batch_matrix_multiply(Tensor A, Tensor B) {
    int batches = A.shape[0];
    int[] c_shape = [batches, A.shape[1], B.shape[2]];
    Tensor C = new Tensor(3, c_shape);
    
    for (int b = 0; b < batches; b = b + 1) {
        for (int i = 0; i < A.shape[1]; i = i + 1) {
            for (int j = 0; j < B.shape[2]; j = j + 1) {
                float sum = 0.0;
                for (int k = 0; k < A.shape[2]; k = k + 1) {
                    sum = sum + (A.get([b, i, k]) * B.get([b, k, j]));
                }
                C.set([b, i, j], sum);
            }
        }
    }
    return C;
}
```
