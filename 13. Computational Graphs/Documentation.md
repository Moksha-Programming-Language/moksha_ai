# 13. Computational Graphs

To train complex Artificial Intelligence models, we must track thousands of mathematical operations, pass data between them, and eventually calculate gradients using the Chain Rule. Doing this manually for modern Neural Networks is impossible.

The solution is the **Computational Graph**. A computational graph is a data structure that represents a mathematical equation as a network of nodes and edges. It is the core engine behind Automatic Differentiation (Autograd) and the execution backends of PyTorch, TensorFlow, and JAX.

---

## 13.1 Graph Engine Setup

Before diving into theory, here is the foundational `CompGraph` class in Moksha that we will use to build, traverse, and execute our graphs. It uses parallel arrays to track nodes, their operations, and their input dependencies.

```cpp
// Op Codes: 0=Input, 1=Const, 2=Add, 3=Sub, 4=Mul, 5=Div, 6=ReLU, 7=Identity, 8=AddReLU

public ref class CompGraph {
    public int[] op_types;
    public float[] values;
    public int[] in1;
    public int[] in2;
    public int size;

    constructor(int max_nodes) {
        this.op_types = []; resize(this.op_types, max_nodes);
        this.values = []; resize(this.values, max_nodes);
        this.in1 = []; resize(this.in1, max_nodes);
        this.in2 = []; resize(this.in2, max_nodes);
        this.size = 0;
    }

    public int add_input(float val) {
        int id = this.size;
        this.op_types[id] = 0; this.values[id] = val;
        this.in1[id] = -1; this.in2[id] = -1;
        this.size = this.size + 1;
        return id;
    }

    public int add_const(float val) {
        int id = this.size;
        this.op_types[id] = 1; this.values[id] = val;
        this.in1[id] = -1; this.in2[id] = -1;
        this.size = this.size + 1;
        return id;
    }

    public int add_op(int op, int i1, int i2) {
        int id = this.size;
        this.op_types[id] = op; this.values[id] = 0.0;
        this.in1[id] = i1; this.in2[id] = i2;
        this.size = this.size + 1;
        return id;
    }
}
```

---

## 13.2 Graph Theory Fundamentals

### Directed Acyclic Graphs (DAGs)

A computational graph is strictly a **Directed Acyclic Graph (DAG)**. Data flows in one direction, and there are no cyclic loops. This structure allows us to easily share sub-expressions without recomputing them.

```cpp
void main() {
    CompGraph g = new CompGraph(100);
    
    // f(x, y) = (x + y) * (x + y)
    int x = g.add_input(2.0);
    int y = g.add_input(3.0);
    
    int a = g.add_op(2, x, y); // Add
    int out = g.add_op(4, a, a); // Mul uses 'a' twice (shared subexpression)
}
```

### Dependency Graphs & Traversal

Before a node can compute its output, all of its input dependencies must have finished their computations. To execute or differentiate a graph, the computer must traverse it using **Depth-First Search (DFS)** or **Breadth-First Search (BFS)**.

```cpp
import { Vector } from "../../02. Vectors/code_examples/Vector"

// Tracing dependencies backwards (DFS)
void trace_dependencies(CompGraph g, int node_id, Vector visited) {
    if (node_id == -1 || visited.data[node_id] == 1.0) return;
    
    visited.data[node_id] = 1.0;
    println(`Node ${node_id} is a dependency.`);
    
    trace_dependencies(g, g.in1[node_id], visited);
    trace_dependencies(g, g.in2[node_id], visited);
}
```

### Topological Sorting

How does the computer know which mathematical operation to perform first? It uses **Topological Sorting** (like Kahn's Algorithm). This creates a linear execution order guaranteeing that when a node is evaluated, its inputs are already available.

```cpp
public int topo_sort(CompGraph g, Vector sorted_out) {
    Vector in_degree = new Vector(g.size); // Number of inputs this node needs
    for (int i = 0; i < g.size; i = i + 1) {
        if (g.in1[i] != -1) in_degree.data[i] = in_degree.data[i] + 1.0;
        if (g.in2[i] != -1) in_degree.data[i] = in_degree.data[i] + 1.0;
    }

    Vector queue = new Vector(g.size);
    int head = 0; int tail = 0;
    
    for (int i = 0; i < g.size; i = i + 1) {
        if (in_degree.data[i] == 0.0) {
            queue.data[tail] = cast<float>(i); tail = tail + 1;
        }
    }

    int sorted_count = 0;
    while (head < tail) {
        int u = cast<int>(queue.data[head]); head = head + 1;
        sorted_out.data[sorted_count] = cast<float>(u);
        sorted_count = sorted_count + 1;
        
        for (int v = 0; v < g.size; v = v + 1) {
            if (g.in1[v] == u || g.in2[v] == u) {
                in_degree.data[v] = in_degree.data[v] - 1.0;
                if (in_degree.data[v] == 0.0) {
                    queue.data[tail] = cast<float>(v); tail = tail + 1;
                }
            }
        }
    }
    return sorted_count;
}
```

---

## 13.3 Execution Models

### Forward Graph Execution

This is the process of computing the final output of the model. The engine takes the topological sort, feeds the input data into the root nodes, and sequentially executes every operation.

```cpp
public void execute_graph(CompGraph g, Vector topo_sorted_nodes, int valid_nodes) {
    for (int idx = 0; idx < valid_nodes; idx = idx + 1) {
        int i = cast<int>(topo_sorted_nodes.data[idx]);
        int op = g.op_types[i];
        
        if (op == 0 || op == 1) continue; // Input / Const
        else if (op == 2) g.values[i] = g.values[g.in1[i]] + g.values[g.in2[i]];
        else if (op == 3) g.values[i] = g.values[g.in1[i]] - g.values[g.in2[i]];
        else if (op == 4) g.values[i] = g.values[g.in1[i]] * g.values[g.in2[i]];
        else if (op == 5) g.values[i] = g.values[g.in1[i]] / g.values[g.in2[i]];
        else if (op == 6) { 
            float v = g.values[g.in1[i]]; 
            g.values[i] = (v > 0.0) ? v : 0.0; // ReLU
        }
        else if (op == 7) g.values[i] = g.values[g.in1[i]]; // Identity
    }
}
```

### Static vs. Dynamic Graphs vs. Lazy Evaluation

* **Static Graphs:** Built once, executed many times with different data (e.g., ONNX, JAX). Excellent for massive compiler optimizations.
* **Dynamic Graphs:** Operations execute eagerly the exact moment they are declared (e.g., PyTorch). Best for debugging and control flow.
* **Lazy Evaluation:** Operations are recorded but computation is deferred until explicitly requested.

```cpp
// Example: Lazy Evaluation Engine
public float lazy_evaluate(CompGraph g, int u, Vector dirty) {
    if (dirty.data[u] == 0.0) return g.values[u]; // Cached!
    
    if (g.op_types[u] == 0 || g.op_types[u] == 1) {
        dirty.data[u] = 0.0; return g.values[u];
    }
    
    float val1 = 0.0; float val2 = 0.0;
    if (g.in1[u] != -1) val1 = lazy_evaluate(g, g.in1[u], dirty);
    if (g.in2[u] != -1) val2 = lazy_evaluate(g, g.in2[u], dirty);
    
    if (g.op_types[u] == 2) g.values[u] = val1 + val2;
    if (g.op_types[u] == 4) g.values[u] = val1 * val2;
    
    dirty.data[u] = 0.0; // Mark clean
    return g.values[u];
}
```

---

## 13.4 Graph Optimization

Compilers mathematically optimize your graph before executing it to save memory and compute cycles.

### Constant Folding & Algebraic Simplification

* **Constant Folding:** Replaces static calculations (like $A = 2 \times 5$) with a constant tensor at compile time.
* **Algebraic Simplification:** Replaces mathematically redundant operations (like $X \times 1$) with identity pointers.

```cpp
public void optimize_constant_folding(CompGraph g) {
    for (int i = 0; i < g.size; i = i + 1) {
        int op = g.op_types[i];
        if (op >= 2 && op <= 5) {
            int i1 = g.in1[i]; int i2 = g.in2[i];
            if (g.op_types[i1] == 1 && g.op_types[i2] == 1) {
                // Both inputs are constants! Convert operation to a Const node.
                float v1 = g.values[i1]; float v2 = g.values[i2];
                if (op == 2) g.values[i] = v1 + v2;
                else if (op == 4) g.values[i] = v1 * v2;
                
                g.op_types[i] = 1; // Now a Const
                g.in1[i] = -1; g.in2[i] = -1;
            }
        }
    }
}
```

### Operator Fusion

If the graph has a `MatMul` or `Add` immediately followed by an activation like `ReLU`, the compiler "fuses" them into a single kernel (`AddReLU`) to prevent unnecessary memory read/writes.

```cpp
public void optimize_fusion(CompGraph g) {
    for (int i = 0; i < g.size; i = i + 1) {
        if (g.op_types[i] == 6) { // ReLU
            int src = g.in1[i];
            if (src != -1 && g.op_types[src] == 2) { // src is Add
                g.op_types[src] = 8; // Fuse: Change Add to AddReLU
                g.op_types[i] = 7;   // Simplify: Change ReLU to Identity(src)
                g.in1[i] = src;
            }
        }
    }
}
```

### Dead Code Elimination (Graph Pruning)

The compiler traces backward from the target output. Any operation node that does not have a path leading to the output is **pruned** (deleted) from the graph entirely.

```cpp
// Disables any node that is not an ancestor of the target_output
public void eliminate_dead_code(CompGraph g, int target_output) {
    Vector marked = new Vector(g.size);
    mark_reachable(g, target_output, marked); // Helper: standard DFS
    
    int pruned = 0;
    for (int i = 0; i < g.size; i = i + 1) {
        if (marked.data[i] == 0.0) {
            g.op_types[i] = -1; // Disable node
            pruned = pruned + 1;
        }
    }
    println(`DCE completed. Pruned ${pruned} dead nodes.`);
}
```
