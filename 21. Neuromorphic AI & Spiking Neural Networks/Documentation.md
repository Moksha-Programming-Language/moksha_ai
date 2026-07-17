# 21. Neuromorphic AI & Spiking Neural Networks

Traditional Artificial Neural Networks (ANNs) process information continuously using floating-point activations. Every neuron participates in every forward pass regardless of whether it contributes meaningful information. While this dense computation has enabled remarkable breakthroughs, it is computationally expensive and consumes significant energy.
The human brain operates very differently. Biological neurons communicate using **electrical spikes** that occur only when necessary. Computation is sparse, asynchronous, and event-driven, allowing the brain to perform complex reasoning while consuming only about **20 Watts** of power.
**Neuromorphic AI** attempts to bridge neuroscience and computer science by designing neural networks and specialized hardware that mimic biological neural computation. The primary computational model is the **Spiking Neural Network (SNN)**, where information is transmitted through discrete spikes rather than continuous activations.

---

## 21.1 Biological Neurons

The biological neuron is the fundamental computational unit of the nervous system.
A biological neuron consists of several major components:

* **Dendrites:** Receive incoming electrical signals from neighboring neurons.
* **Cell Body (Soma):** Integrates incoming signals over time.
* **Axon:** Carries electrical impulses away from the neuron.
* **Synapse:** Connection between neurons where communication occurs.

Unlike traditional artificial neurons, biological neurons do not continuously output floating-point values. Instead, they accumulate electrical potential until a threshold is reached.

When that threshold is exceeded:

1. The neuron generates an electrical spike (action potential).
2. The spike travels along the axon.
3. Connected neurons receive the signal through synapses.
4. The neuron's membrane potential resets.

This process is naturally asynchronous and event-driven.

```cpp
void main() {
    println("--- Biological Neuron Hodgkin-Huxley Simulation Concept ---");

    // Simulating ion channel states over time steps
    float v_rest = -65.0; // resting potential in mV
    float v_thresh = -50.0;
    float current_v = v_rest;

    // Simulated input current steps
    float[] injection_current = [0.0, 15.0, 20.0, 5.0, 0.0];

    for (int t = 0; t < 5; t = t + 1) {
        float I = injection_current[t];
        // Ion channels open based on current stimulus
        float g_Na = I * 0.5; // Sodium influx channels
        float g_K = 2.0;      // Potassium efflux leakage

        current_v = current_v + (g_Na - g_K);

        println("Time " + string(t) + "ms | Input Current: " + string(I) + " | Membrane Voltage: " + string(current_v) + " mV");

        if (current_v >= v_thresh) {
            println("  -> Action Potential Generated (Spike triggered!)");
            current_v = v_rest; // Refractory reset
        }
    }
}
```

---

## 21.2 Artificial Neurons

Artificial Neural Networks simplify biological neurons into mathematical functions.
A typical artificial neuron computes

$$y=f(Wx+b)$$

where

* $x$ = input vector
* $W$ = weights
* $b$ = bias
* $f$ = activation function

Every neuron performs this computation every forward pass regardless of whether the output is meaningful.

Common activation functions include:

* ReLU
* Sigmoid
* Tanh
* GeLU
* SwiGLU

ANNs excel on GPUs because the computation is highly parallel, but they sacrifice the energy efficiency found in biological systems.

```cpp
void main() {
    println("--- Artificial Rate-Based Neuron (ANN) ---");

    // Continuous activation model (ReLU/Sigmoid style)
    float[] inputs = [0.5, 0.8, 1.2];
    float[] weights = [1.5, -0.4, 0.5];
    float bias = -0.2;

    float net_input = bias;
    for (int i = 0; i < 3; i = i + 1) {
        net_input = net_input + (inputs[i] * weights[i]);
    }

    // Continuous ReLU activation function
    float activation = 0.0;
    if (net_input > 0.0) {
        activation = net_input;
    }

    println("Net Input Value: " + string(net_input));
    println("Continuous Activation Out: " + string(activation) + " (Constant stream value)");
}
```

---

## 21.3 Spiking Neural Networks (SNNs)

Spiking Neural Networks replace continuous activations with discrete spikes. Instead of computing,

```
output = ReLU(x)
```

each neuron maintains an internal membrane voltage. Incoming spikes gradually increase this voltage. When,

$$V_{membrane}\ge V_{threshold}$$

the neuron

* emits one spike
* resets its voltage
* continues integrating future spikes

Information is therefore represented through spike timing rather than floating-point values. This makes computation naturally sparse.

```cpp
void main() {
    println("--- Spiking Neuron Binary Event Model ---");

    // Discrete binary event modeling
    float[] membrane_potentials = [-60.0, -52.0, -48.0, -65.0, -51.0];
    float threshold = -50.0;

    for (int t = 0; t < 5; t = t + 1) {
        float v = membrane_potentials[t];
        int spike = 0;

        if (v >= threshold) {
            spike = 1;
        }

        println("Time Step " + string(t) + " | Voltage: " + string(v) + " mV | Binary Spike Out: " + string(spike));
    }
}
```

---

## 21.4 Leaky Integrate-and-Fire (LIF) Neurons

The most common neuron model in neuromorphic computing is the **Leaky Integrate-and-Fire (LIF)** neuron.

Each timestep:

1. Incoming spikes increase membrane voltage.
2. Membrane voltage naturally leaks over time.
3. If threshold is crossed:

* emit spike
* reset membrane voltage

Mathematically,

$$\tau\frac{dV}{dt}=-(V-V_{rest})+I$$

where

* $V$ = membrane potential
* $I$ = incoming current
* $\tau$ = decay constant

The leak prevents neurons from storing charge forever, closely resembling biological neurons.

```cpp
void main() {
    println("--- Leaky Integrate-and-Fire (LIF) Dynamics ---");

    float v_rest = -65.0;
    float v_thresh = -50.0;
    float v_mem = v_rest;
    float leak_factor = 0.8; // RC time decay constant

    float[] input_current = [5.0, 25.0, 30.0, 2.0, 0.0, 18.0];

    for (int t = 0; t < 6; t = t + 1) {
        // 1. Leakage phase
        v_mem = v_rest + (leak_factor * (v_mem - v_rest));

        // 2. Integration phase
        v_mem = v_mem + input_current[t];

        println("Step " + string(t) + " | Potential: " + string(v_mem) + " mV");

        // 3. Fire & Reset phase
        if (v_mem >= v_thresh) {
            println("   >>> SPIKE DETECTED! Resetting Membrane potential.");
            v_mem = v_rest;
        }
    }
}
```

---

## 21.5 Spike-Timing-Dependent Plasticity (STDP)

Traditional neural networks update weights using backpropagation. Biological brains instead rely heavily on local learning rules. The most important is **Spike-Timing-Dependent Plasticity (STDP)**. The learning rule depends solely on spike timing.

If presynaptic neuron fires before postsynaptic neuron the connection strengthens.
If postsynaptic neuron fires first the connection weakens.

Mathematically,

$$\Delta W= \begin{cases} A_+e^{-\Delta t/\tau_+}, & \Delta t>0\\ -A_-e^{\Delta t/\tau_-}, & \Delta t<0 \end{cases}$$

STDP enables unsupervised learning using only local information.

```cpp
float calculate_stdp_delta(int t_pre, int t_post) {
    int delta_t = t_post - t_pre;
    float alpha_plus = 0.1;
    float alpha_minus = 0.12;
    float tau = 10.0;

    if (delta_t > 0) {
        // Causal window: Long-term Potentiation (LTP)
        return alpha_plus * exp(cast<float>(-delta_t) / tau);
    }
    // Acausal window: Long-term Depression (LTD)
    return -alpha_minus * exp(cast<float>(delta_t) / tau);
}

void main() {
    println("--- Spike-Timing-Dependent Plasticity (STDP) ---");

    float weight = 0.5;

    // Scenario 1: Pre fires 5ms before Post (Causal correlation)
    float delta_w1 = calculate_stdp_delta(10, 15);
    weight = weight + delta_w1;
    println("Scenario 1 (LTP) | Delta W: " + string(delta_w1) + " | New Weight: " + string(weight));

    // Scenario 2: Pre fires 8ms after Post (Acausal anti-correlation)
    float delta_w2 = calculate_stdp_delta(20, 12);
    weight = weight + delta_w2;
    println("Scenario 2 (LTD) | Delta W: " + string(delta_w2) + " | New Weight: " + string(weight));
}
```

---

## 21.6 Surrogate Gradients

The spike function is binary.

```
Spike = 0
Spike = 1
```

Its derivative is zero almost everywhere, making standard backpropagation impossible. To overcome this limitation, SNNs use **Surrogate Gradients**.

During:

* Forward pass → true binary spikes
* Backward pass → smooth differentiable approximation

Common surrogate functions include:

* Sigmoid
* Fast Sigmoid
* ArcTan
* Piecewise Linear

This enables gradient descent while preserving biological spiking behavior.

```cpp
float surrogate_backprop_gradient(float v_mem, float threshold) {
    float delta_v = v_mem - threshold;
    float scale = 0.5;

    // Pseudo-derivative: Fast sigmoid surrogate derivative function
    float absolute_val = delta_v;
    if (absolute_val < 0.0) {
        absolute_val = -absolute_val;
    }

    float denominator = 1.0 + (scale * absolute_val);
    return 1.0 / (denominator * denominator);
}

void main() {
    println("--- Surrogate Gradient Estimation ---");

    float threshold = -50.0;

    // Testing backward pass gradients across continuous proxy windows
    float v_far_below = -65.0;
    float v_near_thresh = -50.2;

    float grad_far = surrogate_backprop_gradient(v_far_below, threshold);
    float grad_near = surrogate_backprop_gradient(v_near_thresh, threshold);

    println("Gradient far from threshold: " + string(grad_far) + " (Stops backprop dead zones)");
    println("Gradient near threshold:     " + string(grad_near) + " (Allows parameter tuning)");
}
```

---

## 21.7 Temporal Coding

In SNNs, information can be represented by **when** neurons spike. This is called **Temporal Coding**.

Examples include:

* First-spike timing
* Spike latency
* Phase coding
* Rank-order coding

Example:

Neuron A spikes at 5 ms. Neuron B spikes at 30 ms.
Even if both spike exactly once, the earlier spike can encode higher confidence or stronger activation.
Temporal coding is extremely information-efficient.

```cpp
void main() {
    println("--- Temporal Coding: Time-to-First-Spike ---");

    // SNN interpretation: Strong inputs trigger instant early spikes
    float[] signal_intensities = [0.9, 0.2, 0.5];
    int max_time_window = 100;

    for (int i = 0; i < 3; i = i + 1) {
        float intensity = signal_intensities[i];

        // Spike latency is inversely proportional to stimulus strength
        int spike_time = cast<int>(cast<float>(max_time_window) * (1.0 - intensity));

        println("Input " + string(i) + " | Strength: " + string(intensity) + " -> Emit Spike at precisely: " + string(spike_time) + " ms");
    }
}
```

---

## 21.8 Rate Coding

An alternative representation is **Rate Coding**. Instead of spike timing, information is encoded by firing frequency.

Example:

Neuron A:

```
20 spikes / second
```

Neuron B:

```
120 spikes / second
```

Higher spike rates represent stronger activations. Rate coding is simpler and more robust but less information-efficient than temporal coding. Many practical SNNs use rate coding.

```cpp
void main() {
    println("--- Rate Coding Verification ---");

    // Intensity corresponds to spike count frequency density over a window
    int[] channel_spikes = [1, 0, 1, 1, 0, 1, 0, 1, 1, 1];
    int window_size = 10;

    int total_spikes = 0;
    for (int t = 0; t < window_size; t = t + 1) {
        total_spikes = total_spikes + channel_spikes[t];
    }

    float firing_rate = cast<float>(total_spikes) / cast<float>(window_size);
    println("Spike count inside window: " + string(total_spikes) + "/" + string(window_size));
    println("Decoded continuous stimulus intensity: " + string(firing_rate * 100.0) + "%");
}
```

---

## 21.9 Event-Driven Computation

Unlike ANNs, SNNs perform computation only when spikes occur. If no neuron spikes, no computation happens. This is known as **Event-Driven Computation**.
Advantages include:

* lower power consumption
* reduced memory traffic
* lower latency
* sparse execution

This makes neuromorphic systems highly efficient for edge AI.

```cpp
void main() {
    println("--- Event-Driven Asynchronous Computation ---");

    // Network remains completely silent until an explicit spike registration occurs
    int[] asynchronous_spike_events = [0, 0, 1, 0, 0, 0, 1, 0];
    int operations_executed = 0;

    for (int t = 0; t < 8; t = t + 1) {
        if (asynchronous_spike_events[t] == 1) {
            println("Time " + string(t) + "ms: Event Received! Dispatching synaptic updates.");
            operations_executed = operations_executed + 1;
        }
        // Zero compute costs for timesteps containing zeros!
    }

    println("Total steps evaluated: 8. Compute passes triggered: " + string(operations_executed));
}
```

---

## 21.10 Sparse Computation

ANNs activate nearly every neuron. SNNs activate only a small fraction.

For example,

```
ANN:
100000 neurons active

SNN:
2500 neurons active
```

Sparse computation dramatically reduces:

* FLOPs
* memory bandwidth
* cache misses
* energy consumption

Modern AI increasingly incorporates sparsity even in Transformer architectures.

```cpp
void main() {
    println("--- Sparsity Metrics Analysis ---");

    // Large matrix representation showing sparse zero states
    int[] synaptic_layer_spikes = [0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0];
    int total_neurons = 16;
    int active_spikes = 0;

    for (int i = 0; i < total_neurons; i = i + 1) {
        if (synaptic_layer_spikes[i] == 1) {
            active_spikes = active_spikes + 1;
        }
    }

    float activity_density = cast<float>(active_spikes) / cast<float>(total_neurons);
    float energy_saved = (1.0 - activity_density) * 100.0;

    println("Active layer nodes: " + string(active_spikes) + " / " + string(total_neurons));
    println("Sparsity savings: Silicon dynamic power consumption reduced by " + string(energy_saved) + "%!");
}
```

---

## 21.11 Neuromorphic Hardware

Traditional CPUs and GPUs were designed for dense floating-point arithmetic. Neuromorphic processors are designed specifically for spikes.
Characteristics include:

* event-driven execution
* distributed memory
* asynchronous communication
* hardware neurons
* hardware synapses

Instead of executing instructions, hardware neurons communicate through spike events. This architecture closely resembles biological brains.

```cpp
void main() {
    println("--- Non-von Neumann Crossbar Architecture Simulation ---");

    // In-memory computing bypasses separate data bus traffic completely
    int[] pre_synaptic_lines = [1, 0, 1];
    float[] crossbar_conductance_synapses = [
        0.8, -0.2,
        0.4,  0.9,
        0.1,  0.5
    ];

    float[] post_synaptic_accumulation = [0.0, 0.0];

    // Inststant physical row accumulation via parallel electrical currents
    for (int col = 0; col < 2; col = col + 1) {
        float current_sum = 0.0;
        for (int row = 0; row < 3; row = row + 1) {
            if (pre_synaptic_lines[row] == 1) {
                current_sum = current_sum + crossbar_conductance_synapses[(row * 2) + col];
            }
        }
        post_synaptic_accumulation[col] = current_sum;
    }

    println("Post-synaptic crossbar line 0 current: " + string(post_synaptic_accumulation[0]));
    println("Post-synaptic crossbar line 1 current: " + string(post_synaptic_accumulation[1]));
}
```

---

## 21.12 Intel Loihi Concepts

Intel Loihi is one of the first commercial neuromorphic research processors.
Major concepts include:

* hardware LIF neurons
* programmable synapses
* on-chip STDP learning
* asynchronous mesh communication
* event routing
* spike scheduling

Unlike GPUs, Loihi performs computation only when spikes occur. This results in dramatically lower energy consumption.

```cpp
// Simulating Asynchronous XY Mesh Routing in an Intel Loihi Network-on-Chip (NoC)
async void route_packet(int src_x, int src_y, int dest_x, int dest_y, int axon_id, Channel<int> router_sync) {
    int curr_x = src_x;
    int curr_y = src_y;

    println("Loihi NoC: Packet dispatched from Core (" + string(src_x) + ", " + string(src_y) + ")");

    // XY Routing Algorithm: Move horizontally first, then vertically
    while (curr_x != dest_x) {
        if (curr_x < dest_x) {
            curr_x = curr_x + 1;
        } else {
            curr_x = curr_x - 1;
        }
        println("  -> Hop to Core (" + string(curr_x) + ", " + string(curr_y) + ")");
        await yield(); // Simulate asynchronous routing network latency
    }

    while (curr_y != dest_y) {
        if (curr_y < dest_y) {
            curr_y = curr_y + 1;
        } else {
            curr_y = curr_y - 1;
        }
        println("  -> Hop to Core (" + string(curr_x) + ", " + string(curr_y) + ")");
        await yield(); // Simulate asynchronous routing network latency
    }

    println("Loihi NoC: Packet successfully delivered to Destination Core (" + string(dest_x) + ", " + string(dest_y) + ") targeting Axon: " + string(axon_id));
    await router_sync.send(1);
}

async void main() {
    println("--- Intel Loihi Mesh Packet Routing Simulation ---");
    shared Channel<int> sync = new Channel<int>(1);

    // Route from core (0,0) to core (2,3) targeting Axon 128
    spawn(async () => { await route_packet(0, 0, 2, 3, 128, sync); });

    await sync.recv();
    println("NoC Sync Complete.");
}
```

---

## 21.13 IBM TrueNorth Concepts

IBM TrueNorth pioneered large-scale neuromorphic hardware.
Key features include:

* over one million hardware neurons
* hundreds of millions of synapses
* event-driven communication
* ultra-low power operation
* distributed memory architecture

TrueNorth demonstrated that biologically inspired computing could scale to extremely large neural systems while consuming only milliwatts of power.

```cpp
// Simulating an IBM TrueNorth Corelet (Scaled down to 4 Axons x 4 Neurons for demonstration)
void simulate_truenorth_corelet(int[] input_axons, int[] crossbar_weights, int[] neuron_potentials, int[] thresholds) {
    int AXONS = 4;
    int NEURONS = 4;

    println("TrueNorth Corelet Evaluation Step:");

    // Crossbar Phase: Parallel connectivity accumulation
    for (int n = 0; n < NEURONS; n = n + 1) {
        int synaptic_input = 0;
        for (int a = 0; a < AXONS; a = a + 1) {
            // If the axon is active (1) and the crossbar switch is closed/connected (1)
            if (input_axons[a] == 1) {
                synaptic_input = synaptic_input + crossbar_weights[(a * NEURONS) + n];
            }
        }

        // Integrate synaptic inputs directly into mapped hardware neuron potentials
        neuron_potentials[n] = neuron_potentials[n] + synaptic_input;
        println("  Neuron " + string(n) + " Integrated Input: " + string(synaptic_input) + " | Potential: " + string(neuron_potentials[n]) + " mV");

        // Deterministic Firing verification
        if (neuron_potentials[n] >= thresholds[n]) {
            println("    >>> Neuron " + string(n) + " Crossed Threshold! Dispatched Hardware Spike Interrupt.");
            neuron_potentials[n] = 0; // Instant hardware reset state
        }
    }
}

void main() {
    println("--- IBM TrueNorth Corelet Constraints Simulation ---");

    int[] active_axons = [1, 0, 1, 1]; // Axons 0, 2, and 3 are spiking

    // 4x4 Binary Crossbar Synaptic Connections (1 = connected, 0 = disconnected)
    int[] crossbar = [
        1, 0, 1, 0,  // Axon 0 connections to Neurons 0, 1, 2, 3
        0, 1, 1, 1,  // Axon 1 connections to Neurons 0, 1, 2, 3
        1, 1, 0, 0,  // Axon 2 connections to Neurons 0, 1, 2, 3
        0, 0, 1, 1   // Axon 3 connections to Neurons 0, 1, 2, 3
    ];

    int[] potentials = [2, 1, 0, 3];
    int[] thresholds = [4, 4, 4, 4];

    simulate_truenorth_corelet(active_axons, crossbar, potentials, thresholds);
}
```

---

## 21.14 Energy-Efficient AI

Modern AI training consumes enormous electrical power. Neuromorphic AI aims to reduce this cost.
Advantages include:

* sparse activation
* event-driven execution
* asynchronous processing
* local memory access
* reduced DRAM bandwidth
* lower cooling requirements

Potential applications include:

* robotics
* drones
* wearable devices
* autonomous vehicles
* IoT sensors
* brain-computer interfaces

Neuromorphic processors can achieve orders-of-magnitude better performance per watt than traditional GPU inference for suitable workloads.

```cpp
// Simulates Event-Driven Sparse SNN Energy Consumption vs Dense ANN Baseline
void evaluate_energy_profiles(int[] incoming_spike_stream, float[] dense_activations, int sze) {
    float ANN_MAC_OP_JOULES = 0.0000000025;   // 2.5 nJ per standard MAC multiply operation
    float SNN_EVENT_OP_JOULES = 0.0000000001; // 0.1 nJ per sparse Accumulate event

    float ann_energy_accumulated = 0.0;
    float snn_energy_accumulated = 0.0;

    int ann_ops_count = 0;
    int snn_ops_count = 0;

    for (int i = 0; i < sze; i = i + 1) {
        // ANN Baseline: Computes dense floating-point operations regardless of data state
        ann_ops_count = ann_ops_count + 1;
        ann_energy_accumulated = ann_energy_accumulated + ANN_MAC_OP_JOULES;

        // SNN Neuromorphic: Spends dynamic energy ONLY when a discrete spike event (1) is registered
        if (incoming_spike_stream[i] == 1) {
            snn_ops_count = snn_ops_count + 1;
            snn_energy_accumulated = snn_energy_accumulated + SNN_EVENT_OP_JOULES;
        }
    }

    println("Simulation Results over " + string(sze) + " feature dimensions:");
    println("  ANN Compute Ops: " + string(ann_ops_count) + " | Energy Expended: " + string(ann_energy_accumulated * 1000000.0) + " uJ");
    println("  SNN Compute Ops: " + string(snn_ops_count) + " | Energy Expended: " + string(snn_energy_accumulated * 1000000.0) + " uJ");

    if (snn_energy_accumulated > 0.0) {
        float efficiency_gain = ann_energy_accumulated / snn_energy_accumulated;
        println("Event-driven neuromorphic execution architecture is " + string(efficiency_gain) + "x more power-efficient here!");
    } else {
        println("No spike events occurred.");
    }
}

void main() {
    println("--- Neuromorphic Event-Driven Energy Efficiency Profile ---");

    int SIZE = 10;
    int[] spike_stream = [0, 0, 1, 0, 0, 0, 0, 1, 0, 0]; // 20% spike activity density
    float[] ann_stream = [0.1, -0.4, 1.2, 0.0, 0.5, 0.9, -0.2, 0.3, 0.0, 0.7];

    evaluate_energy_profiles(spike_stream, ann_stream, SIZE);
}
```

---

## 21.15 SNN Deployment Frameworks

Several software frameworks support Spiking Neural Networks.
Popular frameworks include:

* Brian2
* BindsNET
* Norse
* SpikingJelly
* Lava (Intel)
* Nengo

These frameworks provide:

* neuron models
* spike simulation
* learning algorithms
* hardware deployment
* visualization tools

As neuromorphic hardware matures, these frameworks are becoming the equivalent of PyTorch and TensorFlow for event-driven AI.
