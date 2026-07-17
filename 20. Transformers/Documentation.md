# 20. Transformers

In previous chapters, we built the foundation for sequential data using RNNs and LSTMs. However, recurrent architectures suffer from a fundamental flaw: they process tokens one by one, creating an inescapable computational bottleneck and struggling to retain long-term context.

The Transformer, introduced in the 2017 paper *"Attention Is All You Need,"* revolutionized Deep Learning by discarding recurrence entirely. By leveraging the **Self-Attention mechanism**, Transformers process entire sequences in parallel, mapping global dependencies instantly. This architecture is the engine behind all modern Large Language Models (LLMs) like GPT, LLaMA, and BERT.

---

# 20.1 Embeddings & Positional Information

Because Transformers do not process data sequentially, they have no inherent concept of order. The sequence "The dog chased the cat" looks mathematically identical to "The cat chased the dog" unless we explicitly inject positional data.

## Token Embeddings

Before reaching the Transformer, text is tokenized into integer IDs. The **Embedding Layer** acts as a massive lookup table, converting each integer ID into a dense, high-dimensional floating-point vector (e.g., (d_{model}=4096)). This vector represents the semantic "meaning" of the token.

```cpp
void main() {
    println("--- Token Embedding Lookup ---");
    int VOCAB_SIZE = 4;
    int EMBED_DIM = 3;

    // Embedding Matrix (Vocab x Dim)
    float[] W_e = [
        0.1,  0.2,  0.3,   // Token 0 [PAD]
        -0.5, 0.9,  0.1,   // Token 1 "The"
        0.8,  -0.2, 0.4,   // Token 2 "Cat"
        0.0,  1.0,  -1.0   // Token 3 "Sat"
    ];

    int[] sequence = [1, 2]; // "The Cat"
    int seq_len = 2;

    float[] output = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]; // seq_len * EMBED_DIM

    for (int i = 0; i < seq_len; i = i + 1) {
        int token_id = sequence[i];
        for (int d = 0; d < EMBED_DIM; d = d + 1) {
            output[(i * EMBED_DIM) + d] = W_e[(token_id * EMBED_DIM) + d];
        }
    }

    println("Embedded 'The': [" + string(output[0]) + ", " + string(output[1]) + ", " + string(output[2]) + "]");
    println("Embedded 'Cat': [" + string(output[3]) + ", " + string(output[4]) + ", " + string(output[5]) + "]");
}
```

## Positional Encoding (Absolute)

To give the model a sense of order, the original Transformer adds a fixed, position-dependent vector to every token embedding before it enters the network.

* It uses interlocking sine and cosine functions of varying frequencies.
* **Result:** The vector for "cat" at position 3 is mathematically distinct from "cat" at position 10.

```cpp
void main() {
    println("--- Absolute Sin/Cos Positional Encoding ---");
    int SEQ_LEN = 4;
    int D_MODEL = 4;

    float[] pos_enc = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];

    for (int pos = 0; pos < SEQ_LEN; pos = pos + 1) {
        for (int i = 0; i < D_MODEL; i = i + 2) {
            // frequency = 1 / (10000 ^ (2i / d_model))
            float exponent = cast<float>(2 * i) / cast<float>(D_MODEL);
            float freq = 1.0 / (10000.0 ** exponent);
            float angle = cast<float>(pos) * freq;

            pos_enc[(pos * D_MODEL) + i] = sin(angle);
            pos_enc[(pos * D_MODEL) + i + 1] = cos(angle);
        }
    }

    println("Pos 0 Encoding: [" + string(pos_enc[0]) + ", " + string(pos_enc[1]) + "]");
    println("Pos 1 Encoding: [" + string(pos_enc[4]) + ", " + string(pos_enc[5]) + "]");
}
```

## Rotary Positional Embeddings (RoPE)

Modern LLMs (like LLaMA and Mistral) abandon absolute positional encoding in favor of **RoPE**.

Instead of adding a static vector, RoPE *rotates* the token's Query and Key vectors in 2D space based on their position in the sequence.

* **Advantage:** RoPE natively encodes *relative* distance.

```cpp
// RoPE rotates adjacent pairs of features in the Q and K vectors
void apply_rope(float[] vec, int seq_pos, int dim) {
    for (int i = 0; i < dim; i = i + 2) {
        float freq = 1.0 / 10000.0 ** (cast<float>(i) / cast<float>(dim));
        float theta = cast<float>(seq_pos) * freq;

        float cos_t = cos(theta);
        float sin_t = sin(theta);

        float v0 = vec[i];
        float v1 = vec[i+1];

        // 2D Rotation matrix
        vec[i]   = (v0 * cos_t) - (v1 * sin_t);
        vec[i+1] = (v0 * sin_t) + (v1 * cos_t);
    }
}

void main() {
    println("--- Rotary Positional Embedding (RoPE) ---");
    float[] q_vector = [1.0, 0.5, -1.0, 2.0];

    println("Original Q: [" + string(q_vector[0]) + ", " + string(q_vector[1]) + "]");
    apply_rope(q_vector, 2, 4); // Apply rotation for Sequence Position 2
    println("Rotated Q (Pos 2): [" + string(q_vector[0]) + ", " + string(q_vector[1]) + "]");
}
```

---

# 20.2 The Attention Mechanism

The core of the Transformer is **Self-Attention**.

## Query, Key, and Value Matrices (Q, K, V)

For every token, the model computes Query, Key and Value vectors.

1. Query (Q)
2. Key (K)
3. Value (V)

```cpp
void main() {
    println("--- Q, K, V Projection ---");
    // Single token embedding: shape [1, 2]
    float[] X = [1.0, 2.0];

    // Weight matrices for Q, K, V projections: shape [2, 2]
    float[] W_q = [0.5, 0.1, -0.2, 0.8];
    float[] W_k = [0.1, 0.0,  0.5, 1.0];
    float[] W_v = [1.0, -1.0, 0.0, 1.0];

    float[] Q = [0.0, 0.0];
    float[] K = [0.0, 0.0];
    float[] V = [0.0, 0.0];

    // X * W
    for(int col = 0; col < 2; col = col + 1) {
        Q[col] = (X[0] * W_q[(0 * 2) + col]) + (X[1] * W_q[(1 * 2) + col]);
        K[col] = (X[0] * W_k[(0 * 2) + col]) + (X[1] * W_k[(1 * 2) + col]);
        V[col] = (X[0] * W_v[(0 * 2) + col]) + (X[1] * W_v[(1 * 2) + col]);
    }

    println("Q Vector: [" + string(Q[0]) + ", " + string(Q[1]) + "]");
    println("K Vector: [" + string(K[0]) + ", " + string(K[1]) + "]");
}
```

---

## The Attention Formula

[
Attention(Q,K,V)=Softmax\left(\frac{QK^T}{\sqrt{d_k}}\right)V
]

1. Compute (QK^T)
2. Scale
3. Softmax
4. Multiply by V

```cpp
void main() {
    println("--- Scaled Dot-Product Attention ---");
    int SEQ = 2; int DIM = 2;

    float[] Q = [1.0, 0.0,   0.0, 1.0]; // Token 1, Token 2
    float[] K = [1.0, 0.5,   0.0, 1.0];
    float[] V = [10.0, 20.0, 30.0, 40.0];

    float[] scores = [0.0, 0.0, 0.0, 0.0];
    float scale = 1.0 / sqrt(cast<float>(DIM));

    // 1. Q * K^T (Raw Logits)
    for (int i = 0; i < SEQ; i = i + 1) {
        for (int j = 0; j < SEQ; j = j + 1) {
            float dot = 0.0;
            for (int d = 0; d < DIM; d = d + 1) {
                dot = dot + (Q[(i*DIM)+d] * K[(j*DIM)+d]);
            }
            scores[(i*SEQ)+j] = dot * scale;
        }
    }

    // 2. Softmax (Row-wise)
    for (int i = 0; i < SEQ; i = i + 1) {
        float max_val = scores[(i*SEQ)];
        float sum_exp = 0.0;
        for(int j = 0; j < SEQ; j = j + 1) {
            scores[(i*SEQ)+j] = exp(scores[(i*SEQ)+j] - max_val);
            sum_exp = sum_exp + scores[(i*SEQ)+j];
        }
        for(int j = 0; j < SEQ; j = j + 1) {
            scores[(i*SEQ)+j] = scores[(i*SEQ)+j] / sum_exp;
        }
    }

    // 3. Multiply by V
    float[] output = [0.0, 0.0, 0.0, 0.0];
    for (int i = 0; i < SEQ; i = i + 1) {
        for (int d = 0; d < DIM; d = d + 1) {
            float acc = 0.0;
            for (int j = 0; j < SEQ; j = j + 1) {
                acc = acc + (scores[(i*SEQ)+j] * V[(j*DIM)+d]);
            }
            output[(i*DIM)+d] = acc;
        }
    }

    println("Attention Output T1: [" + string(output[0]) + ", " + string(output[1]) + "]");
}
```

---

## Multi-Head Attention

Multiple attention heads learn different relationships simultaneously.

```cpp
void main() {
    println("--- Multi-Head Attention Routing ---");
    int D_MODEL = 8;
    int HEADS = 2;
    int HEAD_DIM = D_MODEL / HEADS; // 4

    // A single token's Query vector [1x8]
    float[] Q = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];

    // Conceptually, we split the 8-dim vector into two 4-dim vectors
    float[] Head_1_Q = [0.0, 0.0, 0.0, 0.0];
    float[] Head_2_Q = [0.0, 0.0, 0.0, 0.0];

    for (int h = 0; h < HEADS; h = h + 1) {
        for (int d = 0; d < HEAD_DIM; d = d + 1) {
            if (h == 0) Head_1_Q[d] = Q[(h * HEAD_DIM) + d];
            else Head_2_Q[d] = Q[(h * HEAD_DIM) + d];
        }
    }

    println("Head 1 processes semantics: [" + string(Head_1_Q[0]) + ", " + string(Head_1_Q[1]) + "...]");
    println("Head 2 processes grammar:   [" + string(Head_2_Q[0]) + ", " + string(Head_2_Q[1]) + "...]");
    println("After independent attention, they are concatenated back to size " + string(D_MODEL));
}
```

---

## Attention Masking

Masks prevent attention to unwanted positions.

* Padding Mask
* Causal Mask

```cpp
void main() {
    println("--- Padding Mask ---");
    int SEQ = 3;

    // Token IDs: [15, 99, 0]. 0 is the [PAD] token.
    int[] padding_mask = [1, 1, 0];

    // Raw Q*K logits
    float[] logits = [
        2.5,  0.1,  5.0,  // T1 attending to T1, T2, T3(pad)
        1.1,  3.2,  4.5,
        0.0,  0.0,  0.0
    ];

    // Apply Mask (Add -1e9 to padded columns)
    for (int i = 0; i < SEQ; i = i + 1) {
        for (int j = 0; j < SEQ; j = j + 1) {
            if (padding_mask[j] == 0) {
                logits[(i*SEQ)+j] = -1000000000.0; // -Infinity
            }
        }
    }

    println("Masked Logits Row 1:");
    println("[" + string(logits[0]) + ", " + string(logits[1]) + ", " + string(logits[2]) + "]");
    println("Softmax will now assign 0.0 probability to the padded token!");
}
```

---

# 20.3 The Transformer Block

A Transformer is built by stacking identical Transformer Blocks.

## Residual Connections

Residual (skip) connections help gradients flow through very deep models.

[
Output = x + Sublayer(x)
]

---

## Layer Normalization

Modern models use **Pre-LN** and often **RMSNorm**.

```cpp
void main() {
    println("--- Causal (Lower Triangular) Mask ---");
    int SEQ = 3;

    float[] logits = [
        1.0, 1.0, 1.0,
        1.0, 1.0, 1.0,
        1.0, 1.0, 1.0
    ];

    // Token 'i' can only look at token 'j' if j <= i
    for (int i = 0; i < SEQ; i = i + 1) {
        for (int j = 0; j < SEQ; j = j + 1) {
            if (j > i) {
                logits[(i*SEQ)+j] = -1000000000.0;
            }
        }
    }

    println("T1 sees: [" + string(logits[0]) + ", " + string(logits[1]) + ", " + string(logits[2]) + "]");
    println("T2 sees: [" + string(logits[3]) + ", " + string(logits[4]) + ", " + string(logits[5]) + "]");
    println("T3 sees: [" + string(logits[6]) + ", " + string(logits[7]) + ", " + string(logits[8]) + "]");
}
```

---

## Feed-Forward Networks (FFN)

The FFN processes every token independently after attention.

Typically:

* Linear
* Activation (GeLU / SwiGLU)
* Linear

```cpp
void main() {
    println("--- Residual (Skip) Connection ---");

    float[] input_x = [1.5, -0.5, 2.0];
    float[] attention_out = [0.1, 0.2, -0.1]; // Output from Self-Attention

    float[] final_out = [0.0, 0.0, 0.0];

    // Output = X + Sublayer(X)
    for (int i = 0; i < 3; i = i + 1) {
        final_out[i] = input_x[i] + attention_out[i];
    }

    println("Input:    [" + string(input_x[0]) + ", " + string(input_x[1]) + "]");
    println("Residual: [" + string(final_out[0]) + ", " + string(final_out[1]) + "]");
    println("This creates gradient highways for deep networks.");
}
```

---

### Complete Transformer Block

A modern Pre-LN Transformer Block executes:

1. RMSNorm
2. Multi-Head Attention
3. Residual Add
4. RMSNorm
5. Feed Forward
6. Residual Add

```cpp
void main() {
    println("--- LayerNorm vs RMSNorm ---");
    float[] x = [3.0, 1.0, 2.0, 4.0];
    int DIM = 4;
    float EPS = 0.00001;

    // LayerNorm requires Mean
    float mean = 0.0;
    for(int i=0; i<DIM; i=i+1) mean = mean + x[i];
    mean = mean / cast<float>(DIM); // 2.5

    // RMSNorm does NOT center the mean, it only calculates the root mean square
    float sum_sq = 0.0;
    for(int i=0; i<DIM; i=i+1) sum_sq = sum_sq + (x[i] * x[i]);
    float rms = sqrt((sum_sq / cast<float>(DIM)) + EPS);

    float[] rms_out = [0.0, 0.0, 0.0, 0.0];
    for(int i=0; i<DIM; i=i+1) {
        rms_out[i] = x[i] / rms; // Scaled by learnable gamma in reality
    }

    println("RMSNorm avoids mean calculation, executing much faster in LLMs!");
    println("Output: [" + string(rms_out[0]) + ", " + string(rms_out[1]) + "]");
}
```

---

# 20.4 Macro Architectures

Depending on masking and data flow, Transformers come in three variants.

## Encoder-Only (BERT)

Bidirectional attention.

## Decoder-Only (GPT / LLaMA)

Causal attention.

## Encoder-Decoder (T5 / BART)

Encoder outputs are consumed through Cross-Attention.

```cpp
void main() {
    println("--- Transformer Feed-Forward Network ---");
    int D_MODEL = 2;
    int D_FF = 4; // Expanded hidden dimension

    float[] X = [1.0, -1.0];

    // W1: Projects up (2 -> 4)
    float[] W1 = [1.0, 0.5, -1.0, 2.0,  0.0, 1.0, -2.0, -1.0];
    // W2: Projects down (4 -> 2)
    float[] W2 = [1.0, 0.0,  -1.0, 1.0,  0.5, 0.5,  1.0, -1.0];

    float[] hidden = [0.0, 0.0, 0.0, 0.0];

    // 1. Up-projection & Activation (ReLU)
    for (int h = 0; h < D_FF; h = h + 1) {
        float sum = 0.0;
        for (int d = 0; d < D_MODEL; d = d + 1) {
            sum = sum + (X[d] * W1[(d * D_FF) + h]);
        }
        if (sum > 0.0) hidden[h] = sum; // ReLU
        else hidden[h] = 0.0;
    }

    // 2. Down-projection
    float[] ot = [0.0, 0.0];
    for (int d = 0; d < D_MODEL; d = d + 1) {
        float sum = 0.0;
        for (int h = 0; h < D_FF; h = h + 1) {
            sum = sum + (hidden[h] * W2[(h * D_MODEL) + d]);
        }
        ot[d] = sum;
    }

    println("FFN otput: [" + string(ot[0]) + ", " + string(ot[1]) + "]");
}
```

---

# 20.5 LLM Execution & Optimization

Large language models require specialized inference techniques.

## LLM Inference Basics

### Prefill Phase

Processes the entire prompt.

### Decode Phase

Generates one token at a time.

```cpp
void main() {
    println("--- Complete Transformer Block (Pre-LN) ---");

    // Input Embedding
    float[] x = [1.0, 2.0, 3.0, 4.0];

    println("Input:");
    println("[" + string(x[0]) + ", " + string(x[1]) + ", " +
                 string(x[2]) + ", " + string(x[3]) + "]");

    // Pre-LayerNorm + Attention

    println("\n1. x_norm = RMSNorm(x)");
    println("2. att_out = MultiHeadAttention(x_norm)");

    float[] att_out = [0.1, -0.1, 0.2, 0.0];

    println("Attention Output:");
    println("[" + string(att_out[0]) + ", " + string(att_out[1]) + ", " +
                 string(att_out[2]) + ", " + string(att_out[3]) + "]");

    // Residual Connection
    for (int i = 0; i < 4; i = i + 1) {
        x[i] = x[i] + att_out[i];
    }

    println("\n3. Residual Connection");
    println("x = x + att_out");

    println("After Attention:");
    println("[" + string(x[0]) + ", " + string(x[1]) + ", " +
                 string(x[2]) + ", " + string(x[3]) + "]");

    // Pre-LayerNorm + Feed Forward

    println("\n4. x_norm = RMSNorm(x)");
    println("5. ffn_out = FeedForward(x_norm)");

    float[] ffn_out = [0.5, 0.5, -0.5, -0.5];

    println("FFN Output:");
    println("[" + string(ffn_out[0]) + ", " + string(ffn_out[1]) + ", " +
                 string(ffn_out[2]) + ", " + string(ffn_out[3]) + "]");

    // Residual Connection
    for (int i = 0; i < 4; i = i + 1) {
        x[i] = x[i] + ffn_out[i];
    }

    println("\n6. Residual Connection");
    println("Output = x + ffn_out");

    println("Final Transformer Block Output:");
    println("[" + string(x[0]) + ", " + string(x[1]) + ", " +
                 string(x[2]) + ", " + string(x[3]) + "]");
}
```

---

## KV Cache

Stores Keys and Values from previous tokens.

Instead of recomputing every attention score, only the newest token's Q/K/V is computed.

```cpp
void main() {
    println("--- LLM KV Cache (Decode Phase) ---");

    int MAX_SEQ = 100;
    int DIM = 4;

    // Pre-allocated VRAM for past keys and values
    float[] k_cache = []; resize(k_cache, MAX_SEQ * DIM);
    float[] v_cache = []; resize(v_cache, MAX_SEQ * DIM);

    int current_step = 10; // We are generating the 11th token

    // The new token generates exactly 1 Query, 1 Key, 1 Value
    float[] new_k = [1.1, 2.2, 3.3, 4.4];
    float[] new_v = [0.1, 0.2, 0.3, 0.4];

    // Append to cache
    for(int d=0; d<DIM; d=d+1) {
        k_cache[(current_step * DIM) + d] = new_k[d];
        v_cache[(current_step * DIM) + d] = new_v[d];
    }

    println("Token 11 generated.");
    println("Attention is performed using 1 Query against " + string(current_step + 1) + " cached Keys!");
    println("This prevents O(N^2) recomputation during decoding.");
}
```

---

## Mixture of Experts (MoE)

Multiple expert FFNs exist.

A router selects only a few experts for each token.

```cpp
void main() {
    println("--- Mixture of Experts (MoE) Routing ---");
    int NUM_EXPERTS = 4;
    int TOP_K = 2; // Route to top 2 experts

    // Output of the gating network (softmax probabilities) for a single token
    float[] gate_probs = [0.1, 0.6, 0.05, 0.25];

    // Find Top-2 Experts
    int best_e1 = -1; float best_p1 = -1.0;
    int best_e2 = -1; float best_p2 = -1.0;

    for (int i = 0; i < NUM_EXPERTS; i = i + 1) {
        if (gate_probs[i] > best_p1) {
            best_e2 = best_e1; best_p2 = best_p1;
            best_e1 = i;       best_p1 = gate_probs[i];
        } else if (gate_probs[i] > best_p2) {
            best_e2 = i;       best_p2 = gate_probs[i];
        }
    }

    println("Token routed to Expert " + string(best_e1) + " (w=" + string(best_p1) + ")");
    println("Token routed to Expert " + string(best_e2) + " (w=" + string(best_p2) + ")");
    println("The other 2 experts are skipped, saving massive compute!");
}
```

---

## Transformer Optimization Techniques

### FlashAttention

Attention computation is tiled into GPU SRAM to avoid storing the full attention matrix.

### Quantization (GGUF / AWQ)

Weights are converted from FP32 into lower precision (INT8/INT4) to reduce memory bandwidth and VRAM usage.

```cpp
void main() {
    println("FlashAttention & Quantization Demo");

    // FlashAttention (Conceptual Demonstration)

    println("--- FlashAttention ---");

    int sequence_length = 4096;

    // Standard attention stores an N x N matrix
    int standard_elements = sequence_length * sequence_length;

    // FlashAttention only processes small tiles
    int tile_size = 128;
    int tile_elements = tile_size * tile_size;

    println("Standard Attention:");
    println("Stores full attention matrix in GPU memory.");
    println("Matrix Elements: " + string(standard_elements));

    println();

    println("FlashAttention:");
    println("Processes one tile at a time using fast Shared Memory (SRAM).");
    println("Tile Size: " + string(tile_size) + " x " + string(tile_size));
    println("Tile Elements: " + string(tile_elements));

    println();
    println("Pipeline:");
    println("1. Load Q/K/V tile into Shared Memory");
    println("2. Compute attention inside the tile");
    println("3. Update running softmax statistics");
    println("4. Write only the final output");
    println("5. Never materialize the full N x N matrix");

    // INT8 Quantization Demonstration

    println("--- INT8 Quantization ---");

    float weight = 3.14159;

    float abs_max = 5.0;

    // Symmetric INT8 Quantization
    float scale = 127.0 / abs_max;

    int quantized = cast<int>(weight * scale);

    float restored = cast<float>(quantized) / scale;

    println("Original Weight      : " + string(weight));
    println("Scale Factor         : " + string(scale));
    println("INT8 Value           : " + string(quantized));
    println("Dequantized Weight   : " + string(restored));

    float error = abs(weight - restored);

    println("Approximation Error  : " + string(error));

    println();
    println("Benefits:");
    println("- 4x smaller than FP32");
    println("- Lower VRAM usage");
    println("- Higher memory bandwidth");
    println("- Faster LLM inference");
}
```
