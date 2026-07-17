# 19. GPU Backend

In previous chapters, we built the mathematical foundations of Deep Learning using CPU-bound loops. While modern CPUs are incredibly fast at sequential logic, training a deep neural network requires billions of independent floating-point operations (like matrix multiplication).

A CPU might have 16 to 64 powerful cores. A modern GPU has **thousands** of specialized, lightweight cores. To make our Deep Learning engine viable for real-world tasks, we must bridge the gap between our high-level Tensor operations and the low-level hardware of a Graphics Processing Unit.

*Note: Because Moksha currently compiles to standard CPU LLVM IR, the examples in this chapter use Moksha's native `async/await`, `spawn`, and `Channel` concurrency primitives to perfectly simulate the asynchronous parallel execution of a hardware GPU scheduler.*

---

## 19.1 GPU Programming APIs

To instruct the GPU to perform mathematics instead of rendering pixels, we use Compute APIs.

* **CUDA (Compute Unified Device Architecture):** Nvidia's proprietary API. It is the absolute industry standard for Deep Learning due to its mature ecosystem (cuBLAS, cuDNN) and direct hardware access.
* **Vulkan Compute / SPIR-V:** A modern, low-overhead, cross-platform graphics and compute API. Because it runs on Nvidia, AMD, Intel, and mobile chips, it is heavily utilized by modern compiler infrastructures (like MLIR) to generate portable GPU code.
* **OpenCL:** An older, open standard for cross-platform parallel programming. While still used, much of the industry has migrated toward Vulkan for high-performance portability.

---

## 19.2 GPU Architecture & Execution Model

You cannot write a simple sequential `for` loop for a GPU. You must write a **Kernel**—a single function that will be executed simultaneously by thousands of threads.

### The Execution Grid & Thread Blocks

A GPU is divided into **Streaming Multiprocessors (SMs)**. When you launch a Kernel, you define an execution Grid:

1. **Threads:** The smallest unit of execution.
2. **Thread Blocks:** Threads are grouped into Blocks. All threads in a Block run on the *same* SM.
3. **Grid:** Blocks are grouped into a Grid, representing the entire computation.

We can simulate the concurrent dispatching of blocks using Moksha's `spawn` and `Channel` primitives:

```cpp
async void block_kernel(int blockIdx, int blockDim, Channel<int> sync_ch) {
    // In a real GPU, threads run in parallel. We simulate them in a loop here,
    // but the block itself runs asynchronously alongside other blocks!
    for (int threadIdx = 0; threadIdx < blockDim; threadIdx = threadIdx + 1) {
        int global_tid = (blockIdx * blockDim) + threadIdx;
        println("Block: " + string(blockIdx) + ", Thread: " + string(threadIdx) + " -> Global ID: " + string(global_tid));
    }
    await sync_ch.send(1); // Signal block completion
}

async void principal() {
    int blockDim = 4; // 4 threads per block
    int gridDim = 2;  // 2 blocks in the grid

    println("Simulating Concurrent GPU Grid Launch <<<2, 4>>>:");
    shared Channel<int> sync = new Channel<int>(2);

    // Spawn GPU Blocks to run concurrently
    spawn(async () => { await block_kernel(0, blockDim, sync); });
    spawn(async () => { await block_kernel(1, blockDim, sync); });

    // Wait for all blocks to finish (simulating DeviceSynchronize)
    await sync.recv();
    await sync.recv();
    println("GPU Execution Complete.");
}

await principal();
```

To process $N$ elements, we must carefully calculate how many blocks to launch to ensure full coverage without exceeding memory bounds:

```cpp
public int calculate_grid_size(int N, int block_size) {
    // Integer division ceiling trick: (N + block_size - 1) / block_size
    return (N + block_size - 1) / block_size;
}

void main() {
    int N = 1000; // We have 1000 items to process
    int block_size = 256; // Standard CUDA block size

    int grid_size = calculate_grid_size(N, block_size);
    int total_threads_launched = grid_size * block_size;

    println(`To process ${N} items with block size ${block_size}:`);
    println(`We must launch ${grid_size} blocks.`);
    println(`Total threads spawned: ${total_threads_launched}`);
    println(`Notice ${total_threads_launched - N} threads will be idle (Boundary check needed!)`);
}
```

### Warps / Wavefronts & Branch Divergence

The GPU hardware does not execute threads completely independently. It bundles threads into groups of 32 (CUDA **Warps**) executing in lockstep.

If you have an `if/else` statement in your kernel, and the warp diverges, the GPU must execute both branches sequentially, drastically reducing performance.

```cpp
async void principal() {
    println("--- Simulating Warp Divergence ---");
    int WARP_SIZE = 32;
    int active_true_branch = 0;
    int active_false_branch = 0;

    for (int thread_idx = 0; thread_idx < WARP_SIZE; thread_idx = thread_idx + 1) {
        if (thread_idx % 2 == 0) {
            active_true_branch = active_true_branch + 1;
            await yield(); // Simulating compute time
        } else {
            active_false_branch = active_false_branch + 1;
            await yield(); // Simulating compute time
        }
    }

    println("Threads executing IF branch: " + string(active_true_branch) + "/32");
    println("Threads executing ELSE branch: " + string(active_false_branch) + "/32");
    println("Because GPUs execute in lockstep, the hardware must execute BOTH branches sequentially.");
    println("This warp runs at exactly 50% efficiency!");
}

await principal();
```

---

## 19.3 GPU Memory Hierarchy

Moving data is much slower than computing it. Writing fast GPU code is entirely an exercise in memory management.

1. **Global Memory (VRAM):** The main memory of the GPU (e.g., 24GB). It is accessible by all threads but is very slow (high latency).
2. **Shared Memory (Local Memory):** A tiny (e.g., 64KB), ultra-fast cache shared *only* by threads within the same Block.
3. **Registers:** The absolute fastest memory, private to a single thread.

### Global vs Register Memory

```cpp
// Global memory is slow and susceptible to data races across blocks
async void test_global_memory_contention() {
    println("--- Global Memory vs Shared Registers ---");

    int global_counter = 0;
    *mut int p_global = &global_counter;

    // Simulate 10 hardware threads slamming global memory
    for (int i = 0; i < 10; i = i + 1) {
        new thread(() => {
            // SLOW: Hitting global VRAM
            atomic_add(p_global, 1);
        });
    }

    // Give the OS threads time to complete the atomic additions
    await sleep(50);

    println("Final Global Counter: " + string(global_counter) + " (Expected 10)");
    println("Global memory requires atomics or locks, reducing throughput.");
}

await test_global_memory_contention();
```

To maximize speed, threads should load data from Global memory into Registers, compute the result locally, and write back to Global memory only once.

```cpp
void main() {
    println("--- Register Usage Demo ---");

    int global_out = 0;

    // Thread execution
    new thread(() => {
        // 'sum' represents a hardware Thread Register (fastest memory possible)
        // It avoids the cache hierarchy entirely.
        int sum = 0;

        for (int i = 0; i < 50; i = i + 1) {
            sum = sum + 1; // Instant register math
        }

        // Write to global memory only ONCE at the very end
        global_out = sum;
        println("Final output written from register to global memory: " + string(global_out));
    });
}
```

### The Shared Memory Tiling Strategy

To compute Matrix $C = A \times B$, a naive kernel loads a row of $A$ and a column of $B$ from Global Memory for every single element. Instead, we use **Tiling** to load small chunks into Shared Memory, vastly reducing bandwidth requirements.

```cpp
void main() {
    println("--- Concept of Shared Memory Tiling ---");
    long MATRIX_SIZE = 1024;
    long TILE_SIZE = 16;

    long total_elements = MATRIX_SIZE * MATRIX_SIZE; // 1,048,576

    // Naive Matmul Global Memory Reads: N^3 reads from A, N^3 from B
    float naive_reads = cast<float>(MATRIX_SIZE * MATRIX_SIZE * MATRIX_SIZE * 2);

    // Tiled Matmul Global Memory Reads: (N^3 / TILE_SIZE) * 2
    float tiled_reads = naive_reads / cast<float>(TILE_SIZE);

    println("Matrix Size: 1024x1024");
    println("Naive Global Reads: " + string(cast<long>(naive_reads)));
    println("Tiled Global Reads: " + string(cast<long>(tiled_reads)));
    println("Bandwidth saved: Factor of 16x via fast Shared Memory cache!");
}
```

---

## 19.4 Writing Tensor Kernels

A **Tensor Kernel** is the translation of our Tensor operations into the GPU Grid model.

### 1D Grid: Vector Addition

```cpp
// The Device Kernel for a single Block
async void vector_add_block(float[] A, float[] B, float[] C, int N, int block_size, int blockIdx, Channel<int> sync) {
    for (int t = 0; t < block_size; t = t + 1) {
        int tid = (blockIdx * block_size) + t;
        // Boundary check to prevent segfaults if N isn't a multiple of BlockSize
        if (tid < N) {
            C[tid] = A[tid] + B[tid];
        }
    }
    await sync.send(1);
}

int N = 5;
float[] A = []; resize(A, N); A[0]=1.0; A[1]=2.0; A[2]=3.0; A[3]=4.0; A[4]=5.0;
float[] B = []; resize(B, N); B[0]=1.0; B[1]=1.0; B[2]=1.0; B[3]=1.0; B[4]=1.0;
float[] C = []; resize(C, N);

int block_size = 2; // N is not perfectly divisible by 2!
int grid_size = (N + block_size - 1) / block_size; // = 3 blocks

shared Channel<int> sync = new Channel<int>(grid_size);

// Simulated GPU Scheduler Launch: Spawn concurrent blocks
for (int b = 0; b < grid_size; b = b + 1) {
    spawn(async () => { await vector_add_block(A, B, C, N, block_size, b, sync); });
}

// Wait for all blocks (Device Synchronize)
for (int b = 0; b < grid_size; b = b + 1) {
    await sync.recv();
}

println("GPU Vector Add Result: [" + C[0] + ", " + C[1] + ", " + C[2] + ", " + C[3] + ", " + C[4] + "]");
```

### 2D Grid: Matrix Multiplication

```cpp
async void matmul_row_block(float[] A, float[] B, float[] C, int N, int row, Channel<int> sync) {
    if (row < N) {
        for (int col = 0; col < N; col = col + 1) {
            float sum = 0.0; // Private thread register
            for (int k = 0; k < N; k = k + 1) {
                sum = sum + (A[(row * N) + k] * B[(k * N) + col]);
            }
            C[(row * N) + col] = sum;
        }
    }
    await sync.send(1);
}

int N = 2;
float[] A = []; resize(A, 4); A[0]=1.0; A[1]=2.0; A[2]=3.0; A[3]=4.0;
float[] B = []; resize(B, 4); B[0]=2.0; B[1]=0.0; B[2]=0.0; B[3]=2.0; // Identity * 2
float[] C = []; resize(C, 4);

shared Channel<int> sync = new Channel<int>(N);

// Simulated 2D Grid Launch: One async block per row
for(int row = 0; row < N; row = row + 1) {
    spawn(async () => { await matmul_row_block(A, B, C, N, row, sync); });
}

for(int row = 0; row < N; row = row + 1) { await sync.recv(); }

println("MatMul Result: [" + C[0] + ", " + C[1] + ", " + C[2] + ", " + C[3] + "]");
```

### Activation Kernels

```cpp
async void relu_block(float[] Z, float[] A, int N, int blockIdx, Channel<int> sync) {
    int tid = blockIdx; // Using 1 thread per block for demo
    if (tid < N) {
        float val = Z[tid]; // Read global to register
        if (val > 0.0) A[tid] = val;
        else A[tid] = 0.0;
    }
    await sync.send(1);
}

int N = 3;
float[] Z = []; resize(Z, N); Z[0] = -1.5; Z[1] = 0.0; Z[2] = 2.5;
float[] A = []; resize(A, N);

shared Channel<int> sync = new Channel<int>(N);

for(int b = 0; b < N; b = b + 1) {
    spawn(async () => { await relu_block(Z, A, N, b, sync); });
}

for(int b = 0; b < N; b = b + 1) { await sync.recv(); }

println("Parallel ReLU Output: [" + A[0] + ", " + A[1] + ", " + A[2] + "]");
```

---

## 19.5 Kernel Fusion

If executed naively, sequential operations like `Add()` followed by `ReLU()` force the GPU to write intermediate values to Global Memory only to immediately read them back. **Kernel Fusion** mathematically combines these steps into a single generated Kernel.

```cpp
void fused_add_relu_kernel(float[] X, float[] Y, float[] Out, int N, int tid) {
    if (tid < N) {
        // 1 Global Read for X, 1 for Y
        float sum = X[tid] + Y[tid]; // Register memory

        // Fused Activation (No intermediate global writes!)
        if (sum > 0.0) Out[tid] = sum;
        else Out[tid] = 0.0;
        // 1 Global Write
    }
}

void main() {
    println("--- Kernel Fusion Performance ---");
    println("Unfused: Add() -> Write to VRAM -> Read from VRAM -> ReLU() -> Write to VRAM");
    println("Fused:   Add() -> Register Math -> ReLU() -> Write to VRAM");

    int N = 3;
    float[] X = []; resize(X, N); X[0] = 1.0; X[1] = -5.0; X[2] = 2.0;
    float[] Y = []; resize(Y, N); Y[0] = 1.0; Y[1] = 2.0;  Y[2] = -3.0;
    float[] Out = []; resize(Out, N);

    for(int t = 0; t < N; t = t + 1) {
        fused_add_relu_kernel(X, Y, Out, N, t);
    }

    println("Fused Result: [" + Out[0] + ", " + Out[1] + ", " + Out[2] + "]");
}
```

---

## 19.6 Memory Management & Asynchronous Execution

### GPU Memory Allocators (Arenas)

Allocating memory on the GPU requires communicating with the OS driver, which forces the GPU to synchronize with the CPU. Modern frameworks pre-allocate a massive pool of VRAM at startup and hand out pointers dynamically to completely bypass this overhead.

```cpp
// Simulates a Thread-Safe Caching Allocator
public ref class GPUAllocator {
    public float[] vram_pool;
    public lock int offset;

    constructor(int pool_sze) {
        this.vram_pool = []; resize(this.vram_pool, pool_sze);
        this.offset = 0;
    }

    // Returns an offset index without touching the OS driver, thread-safe!
    public int allocate_tensor(int sze) {
        int ptr = 0;
        *lock int p = &this.offset;
        lock(p) {
            ptr = *p;
            *p = *p + sze;
        }
        return ptr;
    }

    public void free_all() {
        *lock int p = &this.offset;
        lock(p) { *p = 0; } // O(1) instantaneous free
    }
}

void main() {
    GPUAllocator allocator = new GPUAllocator(1000);

    int tensor_a_ptr = allocator.allocate_tensor(100);
    int tensor_b_ptr = allocator.allocate_tensor(250);

    println("Allocated Tensor A at offset: " + string(tensor_a_ptr));
    println("Allocated Tensor B at offset: " + string(tensor_b_ptr));

    allocator.free_all();

    int current_offset = 0;
    *lock int p = &allocator.offset;

    lock(p) {
        current_offset = *p; // Safely read the value while holding the mutex
    }
    println("Memory pool reset. Next allocation offset: " + string(current_offset));
}
```

### Asynchronous Execution & Stream Processing

The CPU and GPU operate asynchronously. Advanced engines overlap compute and memory transfers by placing them in different **Streams**.

```cpp
async void run_stream_1() {
    println("[Stream 1] Executing: Copy Data H2D (Host to Device)");
    await yield(); // Hardware scheduler interleaves
    println("[Stream 1] Executing: Compute Kernel MatMul (Layer N+1)");
}

async void run_stream_2() {
    println("[Stream 2] Executing: Compute Kernel MatMul (Layer N)");
    await yield(); // Hardware scheduler interleaves
    println("[Stream 2] Executing: Copy Gradients D2H (Device to Host)");
}

async void principal() {
    println("--- GPU Asynchronous Stream Execution ---");

    // In CUDA, Stream 1 and 2 run perfectly in parallel, overlapping compute and memory!
    promise<void> s1 = spawn(run_stream_1());
    promise<void> s2 = spawn(run_stream_2());

    println("Main CPU thread immediately returns to its event loop here!");

    // Wait for the async streams to finish
    await join(s1, s2);
    println("All GPU Streams Synchronized.");
}

await principal();
```

---

## 19.7 Multi-GPU Concepts

When models exceed the capacity of a single GPU, we must scale out.

### Data Parallelism

The batch of data is split across multiple GPUs, which compute gradients locally before averaging them.

```cpp
async void process_microbatch(int gpu_id, int start, int end, Channel<int> sync) {
    println("GPU " + string(gpu_id) + " computing gradients for images " + string(start) + " to " + string(end) + "...");
    await sleep(20); // Simulate compute
    await sync.send(1);
}

async void principal() {
    int BATCH_SIZE = 1024;
    int NUM_GPUS = 4;
    int micro_batch = BATCH_SIZE / NUM_GPUS;

    println("--- Data Parallelism ---");
    println("Global Batch Size: " + string(BATCH_SIZE));

    shared Channel<int> sync = new Channel<int>(NUM_GPUS);

    for (int g = 0; g < NUM_GPUS; g = g + 1) {
        int start_idx = g * micro_batch;
        int end_idx = start_idx + micro_batch - 1;
        spawn(async () => { await process_microbatch(g, start_idx, end_idx, sync); });
    }

    for (int g = 0; g < NUM_GPUS; g = g + 1) { await sync.recv(); }

    println("\nEnd of step: All 4 GPUs sum and average their gradients.");
}

await principal();
```

### Model Parallelism

If a matrix is too large to fit in VRAM, the matrix itself is split across multiple GPUs.

```cpp
async void compute_slice(string gpu_name, string slice_name) {
    println(gpu_name + " computes Y_" + slice_name + " = X * W_" + slice_name);
}

async void principal() {
    println("--- Tensor / Model Parallelism ---");

    // LLM weight matrix W of shape [4096, 4096]. Too large for 1 GPU.
    int W_rows = 4096; int W_cols = 4096; int NUM_GPUS = 2;
    int split_cols = W_cols / NUM_GPUS;

    println("Original Weight Matrix: 4096x4096");
    println("GPU 0 holds W_left slice: 4096x2048");
    println("GPU 1 holds W_right slice: 4096x2048");
    println("\nTo compute Y = X * W in parallel:");

    promise<void> g0 = spawn(compute_slice("GPU 0", "left"));
    promise<void> g1 = spawn(compute_slice("GPU 1", "right"));

    await join(g0, g1);

    println("Finally, concatenate [Y_left, Y_right] across GPUs via NVLink.");
}

await principal();
```

### Ring All-Reduce

Frameworks like NCCL use a Ring All-Reduce algorithm, forming a logical ring to distribute bandwidth perfectly across the PCIe/NVLink network.

```cpp
// GPU Node in the Ring
async void run_gpu_node(int id, Channel<float> recv_ch, Channel<float> send_ch, Channel<int> done_ch) {
    // 1. Scatter-Reduce Phase
    await send_ch.send(10.0);
    float incoming_reduce = await recv_ch.recv();
    println("GPU " + string(id) + " reduced incoming chunk.");

    await yield(); // Hardware sync

    // 2. All-Gather Phase
    await send_ch.send(incoming_reduce);
    float final_gather = await recv_ch.recv();
    println("GPU " + string(id) + " gathered final gradient.");

    await done_ch.send(1);
}

async void principal() {
    println("--- Ring All-Reduce Gradient Synchronization ---");
    println("Used by NCCL to efficiently sync gradients across many GPUs.\n");
    println("Topology: GPU0 -> GPU1 -> GPU2 -> GPU3 -> GPU0 (Ring)\n");

    // Channels act as PCIe/NVLink buses between GPUs
    shared Channel<float> link_0_1 = new Channel<float>(1);
    shared Channel<float> link_1_2 = new Channel<float>(1);
    shared Channel<float> link_2_3 = new Channel<float>(1);
    shared Channel<float> link_3_0 = new Channel<float>(1);

    shared Channel<int> done = new Channel<int>(4);

    spawn(async () => { await run_gpu_node(0, link_3_0, link_0_1, done); });
    spawn(async () => { await run_gpu_node(1, link_0_1, link_1_2, done); });
    spawn(async () => { await run_gpu_node(2, link_1_2, link_2_3, done); });
    spawn(async () => { await run_gpu_node(3, link_2_3, link_3_0, done); });

    for(int i = 0; i < 4; i = i + 1) { await done.recv(); }

    println("\nResult: Every GPU now has the exact same averaged gradient.");
    println("Bandwidth is perfectly distributed. No single GPU becomes a bottleneck!");
}

await principal();
```
