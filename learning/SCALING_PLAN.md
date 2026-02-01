# CTRNN Scaling Plan: From 2 Neurons to Networks

This document outlines the path from understanding single/dual neurons to building and visualizing larger CTRNN networks.

---

## Current Understanding Level

After working through the interactive labs:

1. **Single Neuron**: You understand the CTRNN equation components
   - Leak term (-y): decay toward zero
   - Self-feedback (w·σ(y+θ)): recurrent excitation/inhibition
   - External input (I): sensory or control signals
   - Time constant (τ): temporal dynamics
   - Activation function: nonlinear transformation

2. **Dual Neuron**: You understand inter-neuron coupling
   - Weight matrix structure: w[i,j] = connection from j to i
   - Symmetric vs asymmetric connections
   - How asymmetry creates oscillation
   - Phase portraits and limit cycles

---

## The Scaling Challenge

Moving from 2 to N neurons introduces:

| Neurons | Connections | Parameters (approx) |
|---------|-------------|---------------------|
| 2       | 4           | 10                  |
| 3       | 9           | 15                  |
| 5       | 25          | 35                  |
| 10      | 100         | 130                 |
| 100     | 10,000      | 10,300              |

The **weight matrix** scales as O(N²), which is both the power and the challenge of recurrent networks.

---

## Scaling Strategy

### Level 1: Small Networks (3-5 neurons)

**Goal**: Manually design networks for specific behaviors

**Approach**:
- Extend the dual neuron lab to 3-5 neurons
- Use structured weight matrices (not random)
- Design specific topologies:

```
Example: Central Pattern Generator (CPG) for locomotion

    [N0] ←→ [N1]    Mutual inhibition (alternating)
      ↓       ↓
    [N2]     [N3]    Motor outputs

Weight structure:
- N0 ↔ N1: Strong mutual inhibition (-3 to -5)
- N0 → N2, N1 → N3: Excitatory drive (+2 to +4)
- Self-connections: Moderate self-excitation (+3)
```

**Visualization**:
- Show all connections as a graph
- Color-code by weight (red=inhibit, blue=excite)
- Animate neuron outputs with color intensity

### Level 2: Modular Networks (5-20 neurons)

**Goal**: Combine functional modules

**Approach**:
- Create reusable modules:
  - **Oscillator module**: 2 neurons with asymmetric coupling
  - **Bistable module**: 2 neurons with mutual inhibition
  - **Integrator module**: Single neuron with high τ
  - **Gate module**: Neurons that modulate other connections

```
Example: Sensory-Motor Circuit

Sensors (input)    Processing    Motors (output)
   [S0] ────────→ [P0]──[P1] ────→ [M0]
   [S1] ────────→ [P2]──[P3] ────→ [M1]
                    ↑    ↑
                  Oscillator
                  [O0]──[O1]
```

**Visualization**:
- Group neurons by module
- Show module-level and neuron-level views
- Display module function (oscillating, integrating, etc.)

### Level 3: Evolved Networks (10-100+ neurons)

**Goal**: Let evolution find the connectivity

**Approach**:
- Define fitness function (task performance)
- Evolve both weights and possibly topology
- Use tools like:
  - StochSearch (from this repo's author)
  - NEAT (NeuroEvolution of Augmenting Topologies)
  - CMA-ES (Covariance Matrix Adaptation)

**Visualization**:
- Weight matrix heatmap
- Network graph with spring layout
- Population fitness over generations
- Best individual's behavior

---

## Key Concepts for Scaling

### 1. Weight Matrix Organization

For N neurons, the weight matrix W is N×N:

```
        From
        N0   N1   N2   ...  N(n-1)
     ┌────────────────────────────┐
T N0 │ w00  w01  w02  ...  w0(n-1)│
o N1 │ w10  w11  w12  ...  w1(n-1)│
  N2 │ w20  w21  w22  ...  w2(n-1)│
  ...│ ...  ...  ...  ...  ...    │
     └────────────────────────────┘

W[i,j] = weight of connection FROM neuron j TO neuron i
```

**Key insight**: The DIAGONAL contains self-connections.

### 2. Sparse Connectivity

Not all neurons need to connect to all others:

```python
# Dense: all connections (N² parameters)
weights = np.random.randn(N, N)

# Sparse: only some connections
from scipy.sparse import csr_matrix
weights = csr_matrix((N, N))
weights[0, 1] = 2.0  # Only set specific connections
```

The existing CTRNN library already uses sparse matrices!

### 3. Input/Output Mapping

Designate neuron roles:

```python
class StructuredCTRNN:
    def __init__(self, n_inputs, n_hidden, n_outputs):
        self.total = n_inputs + n_hidden + n_outputs
        self.input_neurons = range(0, n_inputs)
        self.hidden_neurons = range(n_inputs, n_inputs + n_hidden)
        self.output_neurons = range(n_inputs + n_hidden, self.total)

    def step(self, inputs):
        # Clamp input neurons to external inputs
        external = np.zeros(self.total)
        external[self.input_neurons] = inputs

        self.network.euler_step(external)

        # Read from output neurons
        return self.network.outputs[self.output_neurons]
```

### 4. Parameter Ranges

Typical parameter ranges from Beer 1995 and subsequent work:

| Parameter | Typical Range | Notes |
|-----------|---------------|-------|
| τ (tau)   | 0.5 - 10.0    | Higher = slower dynamics |
| w (self)  | 0 - 16        | >4 can create bistability |
| w (cross) | -16 to +16    | Asymmetry creates oscillation |
| θ (bias)  | -16 to +16    | Shifts activation threshold |
| g (gain)  | 1.0           | Often fixed at 1 |

### 5. Stability Considerations

For numerical stability:
- Keep Δt < min(τ)/10
- Watch for exploding states (add bounds if needed)
- Monitor for NaN/Inf in calculations

---

## Visualization Strategies for Large Networks

### A. Matrix View
```
┌─────────────────┐
│ Weight Heatmap  │  Good for: seeing connectivity patterns
│ [color matrix]  │  Scale: up to ~100 neurons
└─────────────────┘
```

### B. Graph View
```
       ○──○
      /│\/│\
     ○─┼──┼─○    Good for: topology understanding
      \│\/│/     Scale: up to ~50 neurons
       ○──○
```

### C. Activity Raster
```
N0  ████░░░░████░░░░
N1  ░░░░████░░░░████   Good for: temporal patterns
N2  ██░░██░░██░░██░░   Scale: any size
N3  ░░██░░██░░██░░██
    ──────────────→ time
```

### D. Dimensionality Reduction
```
    ○ ○
   ○   ○
  ○     ○         Good for: state space visualization
   ○   ○          Technique: PCA, t-SNE on states
    ○ ○           Scale: any size
```

---

## Implementation Roadmap

### Phase 1: Extend Dual Lab to N Neurons ✓
- [x] Single neuron lab
- [x] Dual neuron lab
- [ ] Generic N-neuron lab with:
  - Dynamic neuron count slider
  - Matrix-based weight editor
  - Graph visualization

### Phase 2: Structured Network Builder
- [ ] Module palette (oscillator, integrator, etc.)
- [ ] Drag-and-drop module placement
- [ ] Connection editor
- [ ] Module library save/load

### Phase 3: Evolution Integration
- [ ] Fitness function editor
- [ ] Evolution visualization
- [ ] Parameter sweep tools
- [ ] Best-of-generation replay

### Phase 4: Task Environments
- [ ] Simple agent environments
- [ ] Sensor → CTRNN → Motor loop
- [ ] Multiple agent scenarios
- [ ] Performance metrics

---

## Code Template: N-Neuron CTRNN

Here's a template for scaling beyond 2 neurons:

```python
import numpy as np
from scipy.sparse import csr_matrix

class ScalableCTRNN:
    """
    N-neuron CTRNN with structured I/O and efficient updates.
    """

    def __init__(self, n_neurons, dt=0.01):
        self.N = n_neurons
        self.dt = dt

        # Per-neuron parameters
        self.taus = np.ones(n_neurons)
        self.biases = np.zeros(n_neurons)
        self.gains = np.ones(n_neurons)

        # Weight matrix (sparse for efficiency)
        self.weights = csr_matrix((n_neurons, n_neurons))

        # State
        self.states = np.zeros(n_neurons)
        self.outputs = self.sigmoid(self.gains * (self.states + self.biases))

    def sigmoid(self, x):
        return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))

    def step(self, external_inputs):
        """
        Vectorized Euler step for all neurons simultaneously.
        """
        # Total input = external + recurrent
        recurrent = self.weights.dot(self.outputs)
        total_input = external_inputs + recurrent

        # Update states: dy/dt = (1/τ) * (-y + input)
        dy_dt = (1.0 / self.taus) * (-self.states + total_input)
        self.states += self.dt * dy_dt

        # Update outputs
        self.outputs = self.sigmoid(self.gains * (self.states + self.biases))

        return self.outputs

    def set_weights_from_matrix(self, W):
        """Set weights from dense matrix."""
        self.weights = csr_matrix(W)

    def get_weights_dense(self):
        """Get weights as dense matrix for visualization."""
        return self.weights.toarray()


# Example: 5-neuron CPG
def create_cpg_network():
    net = ScalableCTRNN(n_neurons=5, dt=0.01)

    # Taus: faster for oscillator core, slower for output
    net.taus = np.array([1.0, 1.0, 2.0, 2.0, 2.0])

    # Biases: shifted for oscillation
    net.biases = np.array([-2.5, -2.5, -1.0, -1.0, 0.0])

    # Weight matrix:
    # N0, N1 = oscillator core
    # N2, N3 = left/right motor
    # N4 = modulatory input
    W = np.array([
        # From:  N0    N1    N2    N3    N4
        [       4.0, -1.0,  0.0,  0.0,  1.0],  # To N0
        [       1.0,  4.0,  0.0,  0.0,  1.0],  # To N1
        [       3.0,  0.0,  2.0,  0.0,  0.0],  # To N2
        [       0.0,  3.0,  0.0,  2.0,  0.0],  # To N3
        [       0.0,  0.0,  0.0,  0.0,  0.0],  # To N4 (input only)
    ])
    net.set_weights_from_matrix(W)

    return net
```

---

## Next Steps

1. **Run the interactive labs** to build intuition
2. **Experiment with parameters** to see different behaviors
3. **Try the code template** to build a 5-neuron network
4. **Read Beer 1995** sections on 3-neuron dynamics
5. **Integrate with StochSearch** for evolved networks

---

## Resources

- **This repo**: Basic CTRNN implementation
- **StochSearch**: github.com/madvn/stochsearch (evolution)
- **TFSearch**: github.com/madvn/TFSearch (GPU acceleration)
- **NEAT-Python**: neat-python.readthedocs.io (topology evolution)
- **PyBullet**: pybullet.org (physics simulation for embodied agents)

---

*The path from understanding single neurons to building brain-inspired networks is gradual but rewarding. Each step builds on the previous one.*
