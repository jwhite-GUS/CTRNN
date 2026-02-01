# CTRNN Learning Guide: From Foundations to Bio-Inspired Neural Networks

This guide provides a structured pathway for deeply understanding Continuous-Time Recurrent Neural Networks (CTRNNs), from mathematical foundations through practical applications toward bio-inspired neural network research.

---

## Table of Contents

1. [Understanding This Codebase](#understanding-this-codebase)
2. [Mathematical Foundations](#mathematical-foundations)
3. [Essential Reading](#essential-reading)
4. [Hands-On Learning Projects](#hands-on-learning-projects)
5. [Pathway to Bio-Inspired Networks](#pathway-to-bio-inspired-networks)
6. [Advanced Topics](#advanced-topics)

---

## Understanding This Codebase

### Architecture Overview

```
CTRNN/
├── CTRNN/
│   ├── __init__.py      # Package exports
│   └── ctrnn.py         # Core implementation (~140 lines)
├── demo/
│   └── oscillator.py    # 2-neuron oscillator example
├── tests/
│   └── test_basic.py    # Comprehensive test suite
└── learning/            # Your learning projects (create this)
```

### Core Implementation Breakdown (`CTRNN/ctrnn.py`)

The implementation is elegantly simple. Here's what each part does:

**Line 6-21: Initialization**
```python
def __init__(self, size=2, step_size=0.1):
    self.size = size           # Number of neurons
    self.step_size = step_size # Euler integration Δt
    self.taus = np.ones(size)  # Time constants (τ)
    self.biases = np.ones(size)# Bias terms (θ)
    self.gains = np.ones(size) # Gain terms (g)
    self.weights = csr_matrix(np.random.rand(size, size))  # Weight matrix (w)
    self.states = np.random.rand(size)  # Internal states (y)
    self.outputs = self.sigmoid(self.states)  # Output activations (o)
```

**Lines 106-116: The Core Dynamics (euler_step)**
```python
def euler_step(self, external_inputs):
    total_inputs = external_inputs + self.weights.dot(self.outputs)
    self.states += self.step_size * (1/self.taus) * (total_inputs - self.states)
    self.outputs = self.sigmoid(self.gains * (self.states + self.biases))
```

This implements the CTRNN differential equation using forward Euler integration.

---

## Mathematical Foundations

### The CTRNN Equation

CTRNNs are defined by a system of coupled differential equations:

```
τᵢ · dyᵢ/dt = -yᵢ + Σⱼ wᵢⱼ · σ(gⱼ(yⱼ + θⱼ)) + Iᵢ
```

Where:
- **yᵢ**: Internal state of neuron i (membrane potential analog)
- **τᵢ**: Time constant (controls temporal dynamics - like membrane capacitance)
- **wᵢⱼ**: Synaptic weight from neuron j to neuron i
- **σ()**: Sigmoid activation function: σ(x) = 1/(1 + e⁻ˣ)
- **gⱼ**: Gain (controls steepness of activation)
- **θⱼ**: Bias (controls activation threshold)
- **Iᵢ**: External input to neuron i

### Understanding Each Parameter

| Parameter | Biological Analog | Effect |
|-----------|------------------|--------|
| **τ (tau)** | Membrane time constant | Higher τ = slower dynamics, more temporal integration |
| **w (weights)** | Synaptic strength | Positive = excitatory, Negative = inhibitory |
| **θ (bias)** | Resting potential offset | Shifts activation threshold |
| **g (gain)** | Neuronal excitability | Higher g = sharper activation transitions |
| **y (state)** | Membrane potential | Internal neuron state |
| **o (output)** | Firing rate | Bounded [0,1] output via sigmoid |

### Discrete Integration (Euler Method)

The continuous equation is approximated discretely:

```
yᵢ(t + Δt) = yᵢ(t) + Δt · (1/τᵢ) · (inputᵢ(t) - yᵢ(t))
```

Where `Δt` is `step_size`. Smaller step sizes = more accurate but slower.

**Stability Note**: For stable integration, generally `Δt < min(τᵢ)`.

---

## Essential Reading

### Primary Source (Start Here)

1. **Beer, R.D. (1995). "On the dynamics of small continuous-time recurrent neural networks." Adaptive Behavior, 3(4):469-509.**
   - This is THE foundational paper
   - Analyzes dynamics of 1, 2, and 3 neuron CTRNNs
   - Shows how parameters create different behaviors (fixed points, oscillations, chaos)
   - [Link](https://doi.org/10.1177/105971239500300405)

### Foundational Theory

2. **Hopfield, J.J. (1984). "Neurons with graded response have collective computational properties like those of two-state neurons."** PNAS.
   - Precursor to CTRNNs
   - Introduces continuous-valued neural networks

3. **Beer, R.D. (1990). "Intelligence as Adaptive Behavior: An Experiment in Computational Neuroethology."** Academic Press.
   - Full treatment of using CTRNNs for behavior generation

### Evolution & Optimization

4. **Yamauchi, B.M. & Beer, R.D. (1994). "Integrating reactive, sequential, and learning behavior using dynamical neural networks."**
   - How to evolve CTRNN parameters

5. **Floreano, D., Dürr, P., & Mattiussi, C. (2008). "Neuroevolution: from architectures to learning."** Evolutionary Intelligence.
   - Comprehensive review of evolving neural networks

### Bio-Inspired Extensions

6. **Izquierdo, E.J. & Lockery, S.R. (2010). "Evolution and analysis of minimal neural circuits for klinotaxis in Caenorhabditis elegans."** Journal of Neuroscience.
   - Applying CTRNNs to model real neural circuits

7. **Maass, W. (1997). "Networks of spiking neurons: the third generation of neural network models."** Neural Networks.
   - Bridge to more biologically realistic models

---

## Hands-On Learning Projects

### Project 1: Parameter Explorer (Beginner)

**Goal**: Understand how each parameter affects network behavior.

Create `learning/01_parameter_explorer.py`:

```python
"""
Project 1: CTRNN Parameter Explorer
Systematically explore how each parameter affects a single neuron's dynamics.
"""
import sys
sys.path.insert(0, '/home/user/CTRNN')

import numpy as np
import matplotlib.pyplot as plt
from CTRNN import CTRNN

def explore_single_neuron():
    """Explore how tau, bias, and gain affect a single neuron."""

    fig, axes = plt.subplots(3, 3, figsize=(12, 10))

    # Vary tau (time constant)
    taus = [0.1, 1.0, 5.0]
    for i, tau in enumerate(taus):
        net = CTRNN(size=1, step_size=0.01)
        net.taus = [tau]
        net.biases = [0.0]
        net.weights[0, 0] = 0  # No self-connection
        net.states = [-2.0]    # Start below threshold

        outputs = []
        times = np.arange(0, 20, 0.01)
        for t in times:
            # Step input at t=5
            external_input = [1.0] if t > 5 else [0.0]
            net.euler_step(external_input)
            outputs.append(net.outputs[0])

        axes[0, i].plot(times, outputs)
        axes[0, i].set_title(f'τ = {tau}')
        axes[0, i].set_xlabel('Time')
        axes[0, i].set_ylabel('Output')
        axes[0, i].axvline(x=5, color='r', linestyle='--', alpha=0.5)

    # Vary bias
    biases = [-2.0, 0.0, 2.0]
    for i, bias in enumerate(biases):
        net = CTRNN(size=1, step_size=0.01)
        net.taus = [1.0]
        net.biases = [bias]
        net.weights[0, 0] = 0
        net.states = [0.0]

        outputs = []
        times = np.arange(0, 10, 0.01)
        for t in times:
            net.euler_step([0.0])  # No external input
            outputs.append(net.outputs[0])

        axes[1, i].plot(times, outputs)
        axes[1, i].axhline(y=0.5, color='r', linestyle='--', alpha=0.5)
        axes[1, i].set_title(f'θ (bias) = {bias}')
        axes[1, i].set_xlabel('Time')
        axes[1, i].set_ylabel('Output')

    # Vary gain
    gains = [0.5, 1.0, 5.0]
    for i, gain in enumerate(gains):
        # Show sigmoid with different gains
        x = np.linspace(-5, 5, 100)
        y = 1 / (1 + np.exp(-gain * x))
        axes[2, i].plot(x, y)
        axes[2, i].set_title(f'g (gain) = {gain}')
        axes[2, i].set_xlabel('State (y + θ)')
        axes[2, i].set_ylabel('Output σ(g·x)')
        axes[2, i].axhline(y=0.5, color='r', linestyle='--', alpha=0.5)
        axes[2, i].axvline(x=0, color='r', linestyle='--', alpha=0.5)

    plt.tight_layout()
    plt.savefig('learning/01_parameter_effects.png', dpi=150)
    plt.show()
    print("Saved to learning/01_parameter_effects.png")

if __name__ == "__main__":
    explore_single_neuron()
```

**Key Learnings**:
- τ controls response speed (biological: membrane time constant)
- Bias shifts the activation threshold
- Gain controls sensitivity/sharpness

---

### Project 2: Oscillator Analysis (Intermediate)

**Goal**: Deeply understand how the 2-neuron oscillator works.

Create `learning/02_oscillator_analysis.py`:

```python
"""
Project 2: Understanding the CTRNN Oscillator
Analyze the oscillator from the demo and understand why it oscillates.
"""
import sys
sys.path.insert(0, '/home/user/CTRNN')

import numpy as np
import matplotlib.pyplot as plt
from CTRNN import CTRNN

def analyze_oscillator():
    """
    The oscillator parameters:
    - weights[0,0] = 4.5 (strong self-excitation)
    - weights[0,1] = 1.0 (N1 excites N0)
    - weights[1,0] = -1.0 (N0 inhibits N1) <- Key asymmetry!
    - weights[1,1] = 4.5 (strong self-excitation)
    - biases = [-2.75, -1.75] (negative = shifts threshold up)
    """

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # Standard oscillator
    net = CTRNN(size=2, step_size=0.01)
    net.taus = [1., 1.]
    net.biases = [-2.75, -1.75]
    net.weights[0, 0] = 4.5
    net.weights[0, 1] = 1.0
    net.weights[1, 0] = -1.0  # This asymmetry creates oscillation
    net.weights[1, 1] = 4.5
    net.randomize_outputs(0.1, 0.2)

    outputs = []
    states = []
    for _ in range(10000):
        net.euler_step([0, 0])
        outputs.append(net.outputs.copy())
        states.append(net.states.copy())

    outputs = np.array(outputs)
    states = np.array(states)
    times = np.arange(len(outputs)) * 0.01

    # Time series
    axes[0, 0].plot(times, outputs[:, 0], label='Neuron 0', alpha=0.8)
    axes[0, 0].plot(times, outputs[:, 1], label='Neuron 1', alpha=0.8)
    axes[0, 0].set_xlabel('Time')
    axes[0, 0].set_ylabel('Output')
    axes[0, 0].set_title('Oscillator Output')
    axes[0, 0].legend()

    # Phase portrait (state space)
    axes[0, 1].plot(states[:, 0], states[:, 1], alpha=0.5, linewidth=0.5)
    axes[0, 1].scatter(states[0, 0], states[0, 1], c='green', s=100, label='Start', zorder=5)
    axes[0, 1].scatter(states[-1, 0], states[-1, 1], c='red', s=100, label='End', zorder=5)
    axes[0, 1].set_xlabel('State 0 (y₀)')
    axes[0, 1].set_ylabel('State 1 (y₁)')
    axes[0, 1].set_title('Phase Portrait (Limit Cycle)')
    axes[0, 1].legend()

    # What happens if we make it symmetric?
    net_symmetric = CTRNN(size=2, step_size=0.01)
    net_symmetric.taus = [1., 1.]
    net_symmetric.biases = [-2.75, -1.75]
    net_symmetric.weights[0, 0] = 4.5
    net_symmetric.weights[0, 1] = 1.0
    net_symmetric.weights[1, 0] = 1.0  # Now symmetric - should NOT oscillate
    net_symmetric.weights[1, 1] = 4.5
    net_symmetric.randomize_outputs(0.1, 0.2)

    outputs_sym = []
    for _ in range(10000):
        net_symmetric.euler_step([0, 0])
        outputs_sym.append(net_symmetric.outputs.copy())
    outputs_sym = np.array(outputs_sym)

    axes[1, 0].plot(times, outputs_sym[:, 0], label='Neuron 0', alpha=0.8)
    axes[1, 0].plot(times, outputs_sym[:, 1], label='Neuron 1', alpha=0.8)
    axes[1, 0].set_xlabel('Time')
    axes[1, 0].set_ylabel('Output')
    axes[1, 0].set_title('Symmetric Weights (No Oscillation)')
    axes[1, 0].legend()

    # Frequency analysis
    from scipy.fft import fft, fftfreq

    # Analyze last half (after transient)
    signal = outputs[5000:, 0]
    N = len(signal)
    yf = fft(signal - np.mean(signal))  # Remove DC component
    xf = fftfreq(N, 0.01)

    # Only positive frequencies
    pos_mask = xf > 0
    axes[1, 1].plot(xf[pos_mask], np.abs(yf[pos_mask]))
    axes[1, 1].set_xlabel('Frequency (Hz)')
    axes[1, 1].set_ylabel('Amplitude')
    axes[1, 1].set_title('Frequency Spectrum')
    axes[1, 1].set_xlim(0, 2)

    plt.tight_layout()
    plt.savefig('learning/02_oscillator_analysis.png', dpi=150)
    plt.show()

    # Key insight
    print("\n" + "="*60)
    print("KEY INSIGHT: Why does it oscillate?")
    print("="*60)
    print("""
    The asymmetric connection (w[1,0] = -1) creates a pursuit-evasion dynamic:

    1. Neuron 0 excites Neuron 1 (w[0,1] = +1)
    2. Neuron 1 INHIBITS Neuron 0 (w[1,0] = -1)
    3. Both have strong self-excitation (w[0,0] = w[1,1] = 4.5)

    This creates delayed negative feedback → oscillation!

    When you make the network symmetric, it settles to a fixed point instead.
    This is a fundamental principle: asymmetry in recurrent connections
    is necessary for oscillation.
    """)

if __name__ == "__main__":
    analyze_oscillator()
```

---

### Project 3: Sensory-Motor Control (Intermediate)

**Goal**: Build a network that responds to inputs.

Create `learning/03_sensory_motor.py`:

```python
"""
Project 3: Sensory-Motor Control
Build a simple agent that responds to sensor inputs.
"""
import sys
sys.path.insert(0, '/home/user/CTRNN')

import numpy as np
import matplotlib.pyplot as plt
from CTRNN import CTRNN

class SimpleSensorAgent:
    """
    A 4-neuron agent: 2 sensors → 2 motors

    Architecture:
        [Sensor L] ─┬─→ [Motor L]
                    ├─→ [Motor R]
        [Sensor R] ─┤
    """

    def __init__(self):
        self.net = CTRNN(size=4, step_size=0.1)

        # Neurons 0,1 = sensors (will receive external input)
        # Neurons 2,3 = motors (outputs)

        # Time constants: sensors fast, motors slower
        self.net.taus = [0.5, 0.5, 2.0, 2.0]
        self.net.biases = [0, 0, -1, -1]

        # Zero all weights first
        self.net.weights = self.net.weights * 0

        # Sensor → Motor connections (crossed for steering)
        self.net.weights[2, 0] = 3.0   # L sensor → L motor
        self.net.weights[2, 1] = 1.0   # R sensor → L motor
        self.net.weights[3, 0] = 1.0   # L sensor → R motor
        self.net.weights[3, 1] = 3.0   # R sensor → R motor

        # Motor mutual inhibition (for competition)
        self.net.weights[2, 3] = -1.0
        self.net.weights[3, 2] = -1.0

        self.net.randomize_states(-0.5, 0.5)

    def step(self, left_sensor, right_sensor):
        """Take sensor readings, return motor outputs."""
        inputs = [left_sensor, right_sensor, 0, 0]
        self.net.euler_step(inputs)
        return self.net.outputs[2], self.net.outputs[3]

def simulate_gradient_following():
    """Simulate agent following a gradient source."""

    agent = SimpleSensorAgent()

    # Agent state: [x, y, heading]
    pos = np.array([0.0, -3.0])
    heading = np.pi / 2  # Facing up

    # Source at origin
    source = np.array([0.0, 0.0])

    trajectory = [pos.copy()]
    motor_history = []
    sensor_history = []

    for step in range(500):
        # Sensor readings based on distance (simple gradient)
        # Left sensor is at -30deg, right at +30deg
        left_dir = heading + np.pi/6
        right_dir = heading - np.pi/6

        # Sensor positions (slightly ahead of agent)
        left_pos = pos + 0.2 * np.array([np.cos(left_dir), np.sin(left_dir)])
        right_pos = pos + 0.2 * np.array([np.cos(right_dir), np.sin(right_dir)])

        # Distance-based sensor activation
        left_signal = 1.0 / (1.0 + np.linalg.norm(source - left_pos))
        right_signal = 1.0 / (1.0 + np.linalg.norm(source - right_pos))

        sensor_history.append([left_signal, right_signal])

        # Get motor outputs
        left_motor, right_motor = agent.step(left_signal, right_signal)
        motor_history.append([left_motor, right_motor])

        # Differential drive: turn based on motor difference
        speed = 0.05 * (left_motor + right_motor)
        turn = 0.3 * (right_motor - left_motor)

        heading += turn
        pos = pos + speed * np.array([np.cos(heading), np.sin(heading)])
        trajectory.append(pos.copy())

        # Stop if close to source
        if np.linalg.norm(pos - source) < 0.1:
            print(f"Reached source at step {step}!")
            break

    trajectory = np.array(trajectory)
    motor_history = np.array(motor_history)
    sensor_history = np.array(sensor_history)

    # Plot
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    # Trajectory
    axes[0].plot(trajectory[:, 0], trajectory[:, 1], 'b-', alpha=0.7)
    axes[0].scatter(0, -3, c='green', s=100, label='Start', zorder=5)
    axes[0].scatter(trajectory[-1, 0], trajectory[-1, 1], c='blue', s=100, label='End', zorder=5)
    axes[0].scatter(0, 0, c='red', s=200, marker='*', label='Source', zorder=5)
    axes[0].set_xlabel('X')
    axes[0].set_ylabel('Y')
    axes[0].set_title('Agent Trajectory')
    axes[0].legend()
    axes[0].axis('equal')
    axes[0].grid(True, alpha=0.3)

    # Sensor history
    axes[1].plot(sensor_history[:, 0], label='Left Sensor')
    axes[1].plot(sensor_history[:, 1], label='Right Sensor')
    axes[1].set_xlabel('Step')
    axes[1].set_ylabel('Sensor Value')
    axes[1].set_title('Sensor Readings')
    axes[1].legend()

    # Motor history
    axes[2].plot(motor_history[:, 0], label='Left Motor')
    axes[2].plot(motor_history[:, 1], label='Right Motor')
    axes[2].set_xlabel('Step')
    axes[2].set_ylabel('Motor Output')
    axes[2].set_title('Motor Outputs')
    axes[2].legend()

    plt.tight_layout()
    plt.savefig('learning/03_sensory_motor.png', dpi=150)
    plt.show()

if __name__ == "__main__":
    simulate_gradient_following()
```

---

### Project 4: Evolving Network Parameters (Advanced)

**Goal**: Use evolutionary algorithms to find network parameters for a task.

Create `learning/04_evolution.py`:

```python
"""
Project 4: Evolving CTRNN Parameters
Use a simple evolutionary algorithm to evolve an oscillator.
"""
import sys
sys.path.insert(0, '/home/user/CTRNN')

import numpy as np
import matplotlib.pyplot as plt
from CTRNN import CTRNN

class CTRNNGenome:
    """Represents evolvable CTRNN parameters."""

    def __init__(self, size=2):
        self.size = size
        # Flatten all parameters into a single vector
        # [taus, biases, weights flattened]
        self.n_params = size + size + size * size  # taus + biases + weights
        self.params = np.random.uniform(-5, 5, self.n_params)
        # Constrain taus to be positive
        self.params[:size] = np.abs(self.params[:size]) + 0.1

        self.fitness = None

    def decode(self):
        """Create a CTRNN from this genome."""
        net = CTRNN(size=self.size, step_size=0.01)

        idx = 0
        net.taus = np.abs(self.params[idx:idx + self.size]) + 0.1
        idx += self.size

        net.biases = self.params[idx:idx + self.size]
        idx += self.size

        weights = self.params[idx:].reshape(self.size, self.size)
        for i in range(self.size):
            for j in range(self.size):
                net.weights[i, j] = weights[i, j]

        return net

    def mutate(self, mutation_rate=0.1, mutation_std=0.5):
        """Mutate parameters."""
        child = CTRNNGenome(self.size)
        child.params = self.params.copy()

        # Gaussian mutation
        mask = np.random.random(self.n_params) < mutation_rate
        child.params[mask] += np.random.normal(0, mutation_std, np.sum(mask))

        # Keep taus positive
        child.params[:self.size] = np.abs(child.params[:self.size]) + 0.1

        return child

def evaluate_oscillator(genome, target_frequency=0.1):
    """
    Fitness function: reward oscillation at target frequency.
    """
    net = genome.decode()
    net.randomize_outputs(0.1, 0.9)

    # Run simulation
    outputs = []
    for _ in range(5000):
        net.euler_step([0] * genome.size)
        outputs.append(net.outputs[0])

    outputs = np.array(outputs)

    # Analyze last portion (after transient)
    signal = outputs[2000:]

    # Check for oscillation: variance should be high
    variance = np.var(signal)
    if variance < 0.01:
        return 0.0  # No oscillation

    # Measure frequency via zero crossings
    centered = signal - np.mean(signal)
    crossings = np.where(np.diff(np.sign(centered)))[0]

    if len(crossings) < 4:
        return variance  # Some activity but not periodic

    # Average period from crossings
    periods = np.diff(crossings)
    avg_period = np.mean(periods) * 2 * 0.01  # Full cycle, in time units
    measured_freq = 1.0 / avg_period if avg_period > 0 else 0

    # Fitness: reward being close to target frequency
    freq_error = abs(measured_freq - target_frequency)
    freq_fitness = np.exp(-10 * freq_error)  # Gaussian fitness

    # Also reward amplitude
    amplitude = np.max(signal) - np.min(signal)

    return freq_fitness * amplitude * 10

def evolve_oscillator():
    """Evolve a CTRNN to oscillate at a target frequency."""

    population_size = 50
    generations = 100
    target_freq = 0.1  # Hz

    # Initialize population
    population = [CTRNNGenome(size=2) for _ in range(population_size)]

    best_history = []
    avg_history = []

    for gen in range(generations):
        # Evaluate
        for genome in population:
            genome.fitness = evaluate_oscillator(genome, target_freq)

        # Sort by fitness
        population.sort(key=lambda g: g.fitness, reverse=True)

        best_history.append(population[0].fitness)
        avg_history.append(np.mean([g.fitness for g in population]))

        if gen % 10 == 0:
            print(f"Gen {gen}: Best={population[0].fitness:.3f}, Avg={avg_history[-1]:.3f}")

        # Selection: keep top 20%
        survivors = population[:population_size // 5]

        # Create new population through mutation
        new_pop = survivors.copy()
        while len(new_pop) < population_size:
            parent = survivors[np.random.randint(len(survivors))]
            child = parent.mutate()
            new_pop.append(child)

        population = new_pop

    # Analyze best individual
    best = population[0]
    print(f"\nBest genome found with fitness {best.fitness:.3f}")

    net = best.decode()
    print(f"Taus: {net.taus}")
    print(f"Biases: {net.biases}")
    print(f"Weights:\n{net.weights.toarray()}")

    # Visualize
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    # Evolution progress
    axes[0, 0].plot(best_history, label='Best')
    axes[0, 0].plot(avg_history, label='Average', alpha=0.7)
    axes[0, 0].set_xlabel('Generation')
    axes[0, 0].set_ylabel('Fitness')
    axes[0, 0].set_title('Evolution Progress')
    axes[0, 0].legend()

    # Best network output
    net.randomize_outputs(0.1, 0.9)
    outputs = []
    for _ in range(5000):
        net.euler_step([0, 0])
        outputs.append(net.outputs.copy())
    outputs = np.array(outputs)
    times = np.arange(len(outputs)) * 0.01

    axes[0, 1].plot(times, outputs[:, 0], label='N0')
    axes[0, 1].plot(times, outputs[:, 1], label='N1')
    axes[0, 1].set_xlabel('Time')
    axes[0, 1].set_ylabel('Output')
    axes[0, 1].set_title('Evolved Oscillator Output')
    axes[0, 1].legend()

    # Phase portrait
    states_rec = []
    net.randomize_outputs(0.1, 0.9)
    for _ in range(5000):
        net.euler_step([0, 0])
        states_rec.append(net.states.copy())
    states_rec = np.array(states_rec)

    axes[1, 0].plot(states_rec[1000:, 0], states_rec[1000:, 1], alpha=0.5)
    axes[1, 0].set_xlabel('State 0')
    axes[1, 0].set_ylabel('State 1')
    axes[1, 0].set_title('Phase Portrait')

    # Network visualization
    ax = axes[1, 1]
    ax.set_xlim(-1.5, 1.5)
    ax.set_ylim(-1, 1)

    # Draw neurons
    neuron_pos = [(-0.5, 0), (0.5, 0)]
    for i, (x, y) in enumerate(neuron_pos):
        circle = plt.Circle((x, y), 0.2, fill=False, linewidth=2)
        ax.add_patch(circle)
        ax.text(x, y, f'N{i}', ha='center', va='center', fontsize=12)

    ax.set_title('Network Structure\n(see console for weights)')
    ax.axis('off')

    plt.tight_layout()
    plt.savefig('learning/04_evolved_oscillator.png', dpi=150)
    plt.show()

if __name__ == "__main__":
    evolve_oscillator()
```

---

### Project 5: Bistable Memory (Advanced)

**Goal**: Create a network with memory (multiple stable states).

Create `learning/05_bistable_memory.py`:

```python
"""
Project 5: Bistable Memory
Create a network that can remember a binary state.
"""
import sys
sys.path.insert(0, '/home/user/CTRNN')

import numpy as np
import matplotlib.pyplot as plt
from CTRNN import CTRNN

def create_bistable_neuron():
    """
    A single neuron with strong self-excitation can have two stable states.

    The key is: if w_self > 4, the system is bistable.
    (This is proven in Beer 1995)
    """
    net = CTRNN(size=1, step_size=0.01)
    net.taus = [1.0]
    net.biases = [0.0]  # Centered
    net.weights[0, 0] = 6.0  # Strong self-excitation

    return net

def test_bistability():
    """Demonstrate bistable behavior."""

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    # Test 1: Starting from different initial conditions
    ax = axes[0, 0]

    for initial in [0.1, 0.3, 0.5, 0.7, 0.9]:
        net = create_bistable_neuron()
        net.outputs = [initial]

        outputs = []
        for _ in range(1000):
            net.euler_step([0])
            outputs.append(net.outputs[0])

        ax.plot(outputs, label=f'Init={initial}')

    ax.set_xlabel('Step')
    ax.set_ylabel('Output')
    ax.set_title('Bistability: Different Initial Conditions\nConverge to 0 or 1')
    ax.legend()
    ax.axhline(y=0.5, color='r', linestyle='--', alpha=0.5)

    # Test 2: Set and reset with pulses
    ax = axes[0, 1]
    net = create_bistable_neuron()
    net.outputs = [0.1]  # Start low

    outputs = []
    times = []
    for t in range(3000):
        # Apply set pulse at t=500
        if 500 <= t < 550:
            inp = [2.0]  # Strong positive pulse
        # Apply reset pulse at t=1500
        elif 1500 <= t < 1550:
            inp = [-2.0]  # Strong negative pulse
        # Apply another set at t=2500
        elif 2500 <= t < 2550:
            inp = [2.0]
        else:
            inp = [0.0]

        net.euler_step(inp)
        outputs.append(net.outputs[0])
        times.append(t * 0.01)

    ax.plot(times, outputs)
    ax.axvspan(5, 5.5, alpha=0.3, color='green', label='SET pulse')
    ax.axvspan(15, 15.5, alpha=0.3, color='red', label='RESET pulse')
    ax.axvspan(25, 25.5, alpha=0.3, color='green')
    ax.set_xlabel('Time')
    ax.set_ylabel('Output')
    ax.set_title('Set-Reset Flip-Flop Behavior')
    ax.legend()

    # Test 3: Bifurcation diagram (varying self-weight)
    ax = axes[1, 0]

    weights = np.linspace(0, 8, 100)
    final_states_high = []
    final_states_low = []

    for w in weights:
        # From high initial condition
        net = CTRNN(size=1, step_size=0.01)
        net.biases = [0.0]
        net.weights[0, 0] = w
        net.outputs = [0.9]
        for _ in range(2000):
            net.euler_step([0])
        final_states_high.append(net.outputs[0])

        # From low initial condition
        net = CTRNN(size=1, step_size=0.01)
        net.biases = [0.0]
        net.weights[0, 0] = w
        net.outputs = [0.1]
        for _ in range(2000):
            net.euler_step([0])
        final_states_low.append(net.outputs[0])

    ax.plot(weights, final_states_high, 'b-', label='From high')
    ax.plot(weights, final_states_low, 'r-', label='From low')
    ax.axvline(x=4, color='k', linestyle='--', alpha=0.5, label='Critical w=4')
    ax.set_xlabel('Self-weight (w₀₀)')
    ax.set_ylabel('Final Output')
    ax.set_title('Bifurcation: w > 4 Creates Bistability')
    ax.legend()

    # Test 4: 2-neuron mutual inhibition memory
    ax = axes[1, 1]

    net = CTRNN(size=2, step_size=0.01)
    net.taus = [1.0, 1.0]
    net.biases = [0.0, 0.0]
    net.weights[0, 0] = 4.0  # Self-excitation
    net.weights[1, 1] = 4.0
    net.weights[0, 1] = -3.0  # Mutual inhibition
    net.weights[1, 0] = -3.0
    net.outputs = [0.6, 0.4]  # Slight asymmetry

    outputs = []
    for t in range(2000):
        # Flip at t=1000
        if 1000 <= t < 1020:
            inp = [-1, 1]  # Push to flip
        else:
            inp = [0, 0]
        net.euler_step(inp)
        outputs.append(net.outputs.copy())

    outputs = np.array(outputs)
    ax.plot(outputs[:, 0], label='N0')
    ax.plot(outputs[:, 1], label='N1')
    ax.axvspan(1000 * 0.01, 1020 * 0.01, alpha=0.3, color='yellow', label='Flip signal')
    ax.set_xlabel('Step')
    ax.set_ylabel('Output')
    ax.set_title('Winner-Take-All Memory (2 neurons)')
    ax.legend()

    plt.tight_layout()
    plt.savefig('learning/05_bistable_memory.png', dpi=150)
    plt.show()

    print("\n" + "="*60)
    print("KEY INSIGHTS")
    print("="*60)
    print("""
    1. A single neuron with self-weight > 4 is bistable
       (it can settle to either "high" or "low" states)

    2. This is the CTRNN analog of biological persistent activity
       and working memory

    3. Transient inputs can "flip" the state (set/reset)

    4. Two mutually inhibiting neurons create winner-take-all
       dynamics - only one can be "on" at a time

    Reference: Beer 1995, Section on single-neuron bifurcations
    """)

if __name__ == "__main__":
    test_bistability()
```

---

## Pathway to Bio-Inspired Networks

### Stage 1: Master CTRNN Fundamentals (Current)
- Complete Projects 1-5 above
- Read Beer 1995 thoroughly
- Understand dynamics: fixed points, limit cycles, bifurcations

### Stage 2: Biological Modeling Extensions
Consider these enhancements to make CTRNNs more biologically realistic:

**A. Adding Delays**
```python
# Synaptic transmission delays
class DelayedCTRNN(CTRNN):
    def __init__(self, size, step_size, delay_steps):
        super().__init__(size, step_size)
        self.delay_steps = delay_steps
        self.output_history = [np.zeros(size) for _ in range(delay_steps)]

    def euler_step(self, external_inputs):
        # Use delayed outputs for recurrent connections
        delayed_outputs = self.output_history[0]
        total_inputs = external_inputs + self.weights.dot(delayed_outputs)
        self.states += self.step_size * (1/self.taus) * (total_inputs - self.states)
        self.outputs = self.sigmoid(self.gains * (self.states + self.biases))

        # Update history
        self.output_history.pop(0)
        self.output_history.append(self.outputs.copy())
```

**B. Spiking Extensions**
- Study Izhikevich neuron model
- Implement spike-rate coding bridge
- Consider BRIAN2 or NEST simulators

**C. Synaptic Plasticity**
```python
# Simple Hebbian learning
class PlasticCTRNN(CTRNN):
    def learn(self, learning_rate=0.001):
        # Hebbian: strengthen connections between co-active neurons
        for i in range(self.size):
            for j in range(self.size):
                dw = learning_rate * self.outputs[i] * self.outputs[j]
                self.weights[i, j] += dw
```

### Stage 3: Advanced Topics to Explore

1. **Neuroevolution**: Evolving both topology and parameters
   - NEAT (NeuroEvolution of Augmenting Topologies)
   - HyperNEAT for large-scale patterns

2. **Embodied Cognition**: CTRNNs controlling agents
   - Simulated robots (PyBullet, MuJoCo)
   - Sensory-motor loops

3. **Reservoir Computing**: Use random CTRNNs as feature extractors
   - Echo State Networks
   - Liquid State Machines

4. **Biological Circuit Modeling**
   - C. elegans connectome
   - Central Pattern Generators (locomotion)
   - Sensory processing circuits

---

## Running the Learning Projects

```bash
# Create learning directory
mkdir -p /home/user/CTRNN/learning

# Run each project
PYTHONPATH=/home/user/CTRNN python learning/01_parameter_explorer.py
PYTHONPATH=/home/user/CTRNN python learning/02_oscillator_analysis.py
PYTHONPATH=/home/user/CTRNN python learning/03_sensory_motor.py
PYTHONPATH=/home/user/CTRNN python learning/04_evolution.py
PYTHONPATH=/home/user/CTRNN python learning/05_bistable_memory.py
```

---

## Quick Reference

### Creating a Network
```python
from CTRNN import CTRNN
net = CTRNN(size=3, step_size=0.01)
```

### Setting Parameters
```python
net.taus = [1.0, 2.0, 0.5]      # Time constants
net.biases = [-1.0, 0.0, 1.0]   # Biases
net.gains = [1.0, 1.0, 1.0]     # Gains
net.weights[i, j] = value        # Connection from j to i
```

### Running Simulation
```python
for t in range(1000):
    inputs = [sensor1, sensor2, 0]  # External inputs
    net.euler_step(inputs)
    motor_output = net.outputs[2]   # Read outputs
```

---

## Resources

- **This Repository**: https://github.com/madvn/CTRNN
- **StochSearch (evolution)**: https://github.com/madvn/stochsearch
- **TFSearch (GPU)**: https://github.com/madvn/TFSearch
- **Beer 1995 Paper**: https://doi.org/10.1177/105971239500300405
- **Randall Beer's Page**: https://rdbeer.pages.iu.edu/

---

*This guide created for learning CTRNNs from ground up toward bio-inspired neural networks.*
