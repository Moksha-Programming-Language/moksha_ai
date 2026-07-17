# 3. SIMD (Single Instruction, Multiple Data)

In Artificial Intelligence and high-performance computing, processing large blocks of data sequentially (one scalar at a time) is a massive bottleneck. To achieve maximum hardware utilization for neural networks, image processing, and physics simulations, Moksha leverages **SIMD (Single Instruction, Multiple Data)** architectures.

SIMD allows the CPU to apply the exact same operation to multiple data points simultaneously within a single clock cycle.

---

## 3.1 SIMD Architecture & Data Parallelism

Standard scalar execution follows the **SISD** (Single Instruction, Single Data) model, where one operation processes one element. **SIMD** leverages **Data Parallelism**—the execution of the same instruction across an entire array of data simultaneously.

For example, when adding two vectors, instead of executing 8 separate addition instructions, an advanced SIMD unit can load 8 floats into a wide register and perform the addition in exactly one operation.

$$C_{0..7} = A_{0..7} + B_{0..7}$$

_Note: The Moksha compiler (powered by the LLVM backend) will attempt to auto-vectorize standard `for` loops if the memory is proven to be contiguous and non-overlapping._

![Parallel Execution](assets/parallel_computing.webp)

```cpp
int len = 1024;
float[] a = []; resize(a, len);
float[] b = []; resize(b, len);
float[] result = []; resize(result, len);

// Initialize arrays
for (int i = 0; i < len; i = i + 1) {
    a[i] = 1.0;
    b[i] = 2.0;
}

// This loop is perfectly contiguous and non-overlapping.
// The LLVM backend will auto-vectorize this into SIMD operations.
for (int i = 0; i < len; i = i + 1) {
    result[i] = a[i] + b[i];
}

println(`Auto-vectorization eligible loop complete. Result[0]: ${result[0]}`);
```

---

## 3.2 x86 Architectures: SSE, AVX, and AVX-512

Modern x86 processors implement SIMD through progressively wider register sets.

- **SSE (Streaming SIMD Extensions):** Introduced 128-bit registers (`xmm`). Can process 4 `f32` (32-bit floats) or 2 `f64` (64-bit floats) simultaneously.
- **SSE2 / SSE4:** Iterative improvements over SSE, adding dedicated integer SIMD operations, double-precision math, and specialized string/text processing instructions.
- **AVX / AVX2 (Advanced Vector Extensions):** Doubled the register width to 256-bit (`ymm`). Can process 8 `f32` or 4 `f64` simultaneously. AVX2 introduced **Fused Multiply-Add (FMA)**, a critical operation for AI dot-products that computes `(A * B) + C` in a single hardware step with higher numerical precision.

```cpp
// Explicit FFI to LLVM AVX2 FMA intrinsics (Computes: a * b + c)
extern "llvm.x86.fma.vfmadd.ps.256" float[8] _mm256_fmadd_ps(float[8] a, float[8] b, float[8] c);

float[8] vecA = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
float[8] vecB = [2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0];
float[8] vecC = [10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0];
float[8] vecRes = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];

unsafe {
    // The compiler natively maps these arrays into 256-bit hardware registers
    vecRes = _mm256_fmadd_ps(vecA, vecB, vecC);
}

println(`FMA Result[0] (1.0 * 2.0 + 10.0) : ${vecRes[0]}`);
println(`FMA Result[7] (8.0 * 2.0 + 10.0) : ${vecRes[7]}`);
```

- **AVX-512 Basics:** Expands to massive 512-bit registers (`zmm`), allowing 16 `f32` operations per clock cycle. AVX-512 also introduces dedicated mask registers for advanced conditional vector math without branching.

---

## 3.3 ARM NEON

For developers targeting Apple Silicon (M1/M2/M3) or edge AI devices (Raspberry Pi, mobile phones), Moksha compiles vector operations down to **ARM NEON**.

- **NEON Architecture:** Features 32 128-bit registers (capable of processing 4 `f32` simultaneously).
- While not as wide as AVX-512, NEON is heavily optimized for low power consumption and sustained instruction pipeline throughput, making it the industry standard for edge-deployed neural networks.

---

## 3.4 Hardware Execution: Registers & Pipelines

### Register Operations

SIMD programming requires loading data from main memory into specialized hardware vector registers (`xmm`, `ymm`, `zmm`). Once the calculation is performed on the registers, the data must be stored back into RAM.

### Instruction Pipelines

CPUs execute instructions in stages (Fetch, Decode, Execute, Write-back). This is the **Instruction Pipeline**.
SIMD instructions typically have higher _latency_ (they take more cycles to complete from start to finish) but incredible _throughput_ (a new SIMD instruction can enter the pipeline every clock cycle).

Writing efficient Moksha loops ensures the CPU pipeline remains fully saturated with SIMD math, avoiding pipeline stalls caused by branching (like `if` statements).

---

## 3.5 Memory Alignment & Cache Locality

To utilize SIMD effectively, data must be fetched from the CPU cache as quickly as possible.

### Memory Alignment

SIMD hardware operates fastest (and sometimes exclusively) when data is **aligned** to memory boundaries matching the register width (e.g., 16-byte alignment for SSE, 32-byte for AVX).

Moksha provides the `align` keyword to enforce struct padding for safe, zero-penalty SIMD loads.

```cpp
// Aligning to 32 bytes ensures ideal cache-line loading for AVX-256
align(32) struct AVXBlock {
    float[8] data;
}

// Explicitly zero-initialize the structs on the stack to satisfy the analyzer
AVXBlock block1 = new AVXBlock();
AVXBlock block2 = new AVXBlock();

for (int i = 0; i < 8; i = i + 1) {
    block1.data[i] = 1.5;
    block2.data[i] = 2.5;
}

println("Memory aligned blocks initialized.");
println(`block1.data[0] = ${block1.data[0]}`);
```

### Cache Locality & Tiling

CPUs fetch memory in chunks called **Cache Lines** (typically 64 bytes).

- **Struct of Arrays (SoA):** Storing all X coordinates together, then all Y coordinates together. This maximizes cache locality for SIMD.
- **Array of Structs (AoS):** The traditional OOP approach (an array of `Vec3` objects). This is inefficient for SIMD because loading a register pulls in interleaved, heterogeneous data.

![AoS vs SoA](assets/aos_soa.webp)

```cpp
// 1. Array of Structs (AoS) - Bad for SIMD Cache Locality
struct ParticleAoS {
    float x; float y; float z;
}
ParticleAoS[100] aos_particles;

// 2. Struct of Arrays (SoA) - Ideal for SIMD
// 'x' values are stored sequentially and can be bulk-loaded into AVX registers.
struct ParticleSoA {
    float[100] x; float[100] y; float[100] z;
}
ParticleSoA soa_particles = new ParticleSoA();

for(int i = 0; i < 100; i = i + 1) {
    aos_particles[i].x = 1.0;
    soa_particles.x[i] = 1.0;
}

// AoS Processing: Cache line is polluted with unused Y/Z fields
float sum_aos = 0.0;
for(int i = 0; i < 100; i = i + 1) {
    sum_aos = sum_aos + aos_particles[i].x;
}

// SoA Processing: Perfectly contiguous loads utilizing maximum memory bandwidth
float sum_soa = 0.0;
for(int i = 0; i < 100; i = i + 1) {
    sum_soa = sum_soa + soa_particles.x[i];
}
println(`AoS Sum: ${sum_aos}, SoA Sum: ${sum_soa}`);
```

Matrix multiplication relies heavily on locality. By "tiling" matrices into blocks that fit within CPU caches (e.g., 8x8 AVX blocks), algorithms can prevent cache eviction during intense processing.

```cpp
align(32) struct MatrixTile8x8 {
    // 8 rows of 8 floats = 64 floats total.
    // Each row fits perfectly into a single 256-bit AVX register.
    float[8] row0; float[8] row1; float[8] row2; float[8] row3;
    float[8] row4; float[8] row5; float[8] row6; float[8] row7;
}

extern "llvm.x86.fma.vfmadd.ps.256" float[8] _mm256_fmadd_ps(float[8] a, float[8] b, float[8] c);

MatrixTile8x8 tileA = new MatrixTile8x8();
MatrixTile8x8 tileB_transposed = new MatrixTile8x8(); // Transposed to read sequentially
MatrixTile8x8 tileC = new MatrixTile8x8();            // Accumulator tile

for (int i = 0; i < 8; i = i + 1) {
    tileA.row0[i] = 2.0;
    tileB_transposed.row0[i] = 3.0;
    tileC.row0[i] = 0.0;
}

unsafe {
    // Element-wise FMA of A's row0 and B's col0
    float[8] fma_accum = _mm256_fmadd_ps(tileA.row0, tileB_transposed.row0, tileC.row0);

    float final_dot = 0.0;
    for(int i = 0; i < 8; i = i + 1) {
        final_dot = final_dot + fma_accum[i];
    }
    println(`Tile processing complete. C[0][0] Dot Product: ${final_dot}`);
}
```

---

## 3.6 Gather/Scatter Operations

Standard SIMD relies on sequential memory. When data is not contiguous, it must be manipulated:

- **Gather:** Loading sparse or scattered memory addresses into a single dense SIMD register.
- **Scatter:** Writing a dense SIMD register out to sparse memory addresses.

_Warning: Gather/Scatter instructions are notoriously slow compared to contiguous loads. In AI, optimizing data layouts (like SoA) to avoid Gather/Scatter is critical._

![Gather/Scatter](assets/gather_scatter.png)

```cpp
// Large pool of sparse data
float[10] memory_pool = [0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0];
int[4] indices = [1, 4, 7, 9]; // Non-contiguous indices

// 1. GATHER: Loading sparse memory into a dense working set
float[4] dense_working_set;
for (int i = 0; i < 4; i = i + 1) {
    dense_working_set[i] = memory_pool[indices[i]];
}

// 2. COMPUTE: Perform dense computation (e.g., vectorized SIMD add)
for (int i = 0; i < 4; i = i + 1) {
    dense_working_set[i] = dense_working_set[i] + 5.0;
}

// 3. SCATTER: Writing dense registers back out to sparse memory addresses
for (int i = 0; i < 4; i = i + 1) {
    memory_pool[indices[i]] = dense_working_set[i];
}
println(`Scattered Data updated: pool[1]=${memory_pool[1]}, pool[4]=${memory_pool[4]}`);
```

---

## 3.7 SIMD Intrinsic Programming

For absolute control over the CPU, advanced developers can bypass LLVM's auto-vectorizer and write **SIMD Intrinsics** directly. Intrinsics are functions mapped 1-to-1 with physical assembly instructions. Moksha's FFI safely links raw float arrays into MLIR Vector hardware representations behind the scenes.

```cpp
extern "llvm.x86.avx.loadu.ps.256" float[8] _mm256_loadu_ps(*float ptr);
extern "llvm.x86.avx.add.ps.256" float[8] _mm256_add_ps(float[8] a, float[8] b);
extern "llvm.x86.avx.storeu.ps.256" void _mm256_storeu_ps(*float ptr, float[8] val);

unsafe {
    float[8] vecA = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    float[8] vecB = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0];
    float[8] vecOut = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];

    // 1. Load 8 floats simultaneously (256 bits) into hardware registers
    float[8] regA = _mm256_loadu_ps(&vecA[0]);
    float[8] regB = _mm256_loadu_ps(&vecB[0]);

    // 2. Perform a single hardware addition on all 8 lanes
    float[8] regRes = _mm256_add_ps(regA, regB);

    // 3. Store the 8 floats back to memory
    _mm256_storeu_ps(&vecOut[0], regRes);

    println(`SIMD Intrinsic Add Result[0]: ${vecOut[0]}`);
}
```

### Contrast: Scalar vs SIMD

To visualize the computational gap, consider this script comparing the traditional loop versus direct hardware control:

```cpp
extern "llvm.x86.avx.loadu.ps.256" float[8] _mm256_loadu_ps(*float ptr);
extern "llvm.x86.avx.add.ps.256" float[8] _mm256_add_ps(float[8] a, float[8] b);
extern "llvm.x86.avx.storeu.ps.256" void _mm256_storeu_ps(*float ptr, float[8] val);

unsafe {
    float[8] a = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
    float[8] b = [2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0];

    // --- 1. Scalar Addition (SISD) ---
    // Requires 8 separate addition instructions and looping overhead
    float[8] scalar_res = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    for (int i = 0; i < 8; i = i + 1) {
        scalar_res[i] = a[i] + b[i];
    }

    // --- 2. SIMD Addition ---
    // Requires exactly 1 hardware addition instruction
    float[8] simd_res = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    float[8] rA = _mm256_loadu_ps(&a[0]);
    float[8] rB = _mm256_loadu_ps(&b[0]);
    _mm256_storeu_ps(&simd_res[0], _mm256_add_ps(rA, rB));
}
```

---

## 3.8 Advanced SIMD Patterns: Dot Products & Reductions

Algorithms like Dot Products evaluate multiple items simultaneously but require reducing the generated SIMD vector back into a single scalar value. This is known as **Horizontal Reduction**.

Because moving data horizontally across an ALUs' lanes is slow, it is universally preferred to accumulate data _vertically_ in a wide register during the loop, performing the horizontal sum only once at the end.

```cpp
extern "llvm.x86.avx.add.ps.256" float[8] _mm256_add_ps(float[8] a, float[8] b);

int LEN = 32;
float[] big_data = []; resize(big_data, LEN);

for(int i = 0; i < LEN; i = i + 1) {
    big_data[i] = 1.0;
}

// 1. Accumulate vertically into a single wide register
float[8] accumulator = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];

unsafe {
    // Step by 8 since we process 8 floats per loop!
    for(int i = 0; i < LEN; i = i + 8) {
        float[8] block;
        for(int j = 0; j < 8; j = j + 1) {
            block[j] = big_data[i + j];
        }
        accumulator = _mm256_add_ps(accumulator, block);
    }
}

// 2. Horizontal Reduction
// Now we have a single 8-float register containing partial sums.
// We must reduce it to a final scalar.
float final_sum = 0.0;
for(int i = 0; i < 8; i = i + 1) {
    final_sum = final_sum + accumulator[i];
}

println(`Reduction sum over ${LEN} elements: ${final_sum}`);
```

Applying this strategy to the Dot Product utilizes both `mul` and `add` intrinsics to map matrix calculations perfectly down to the hardware level.

```cpp
extern "llvm.x86.avx.loadu.ps.256" float[8] _mm256_loadu_ps(*float ptr);
extern "llvm.x86.avx.mul.ps.256" float[8] _mm256_mul_ps(float[8] a, float[8] b);
extern "llvm.x86.avx.storeu.ps.256" void _mm256_storeu_ps(*float ptr, float[8] val);

float[8] a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
float[8] b = [2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];

float[8] temp = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];

unsafe {
    // 1. SIMD Vector Multiplication (Parallel math)
    float[8] rA = _mm256_loadu_ps(&a[0]);
    float[8] rB = _mm256_loadu_ps(&b[0]);
    float[8] rMul = _mm256_mul_ps(rA, rB);

    _mm256_storeu_ps(&temp[0], rMul);
}

// 2. Horizontal sum reduction
float dot_result = 0.0;
for (int i = 0; i < 8; i = i + 1) {
    dot_result = dot_result + temp[i];
}

println(`SIMD Dot Product Result: ${dot_result}`);
```

---

## Architecture Throughput Summary

| Instruction Set   | Register Size | `f32` per Cycle | `f64` per cycle | AI / Deep Learning Impact        |
| ----------------- | ------------- | --------------- | --------------- | -------------------------------- |
| **Scalar (SISD)** | 32 / 64-bit   | 1               | 1               | Baseline operations              |
| **SSE / NEON**    | 128-bit       | 4               | 2               | Mobile & Edge inference          |
| **AVX / AVX2**    | 256-bit       | 8               | 4               | Standard Desktop CPU inference   |
| **AVX-512**       | 512-bit       | 16              | 8               | High-End Server / Cloud training |

![Simd Register Width](assets/simd_register_width.png)
