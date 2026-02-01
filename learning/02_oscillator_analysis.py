"""
Project 2: Understanding the CTRNN Oscillator
==============================================
Deep dive into how and why the 2-neuron oscillator works.

Run with:
    PYTHONPATH=/home/user/CTRNN python learning/02_oscillator_analysis.py

Learning Goals:
- Understand why asymmetric connections create oscillation
- Learn about limit cycles and phase portraits
- Perform frequency analysis of oscillatory networks
"""
import sys
sys.path.insert(0, '/home/user/CTRNN')

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from CTRNN import CTRNN


def create_oscillator():
    """
    Create the classic 2-neuron oscillator.

    The key parameters from the demo:
    - weights[0,0] = 4.5 (strong self-excitation for N0)
    - weights[0,1] = 1.0 (N1 excites N0)
    - weights[1,0] = -1.0 (N0 INHIBITS N1) <- ASYMMETRY!
    - weights[1,1] = 4.5 (strong self-excitation for N1)
    - biases = [-2.75, -1.75] (negative biases shift thresholds up)
    """
    net = CTRNN(size=2, step_size=0.01)
    net.taus = [1., 1.]
    net.biases = [-2.75, -1.75]
    net.weights[0, 0] = 4.5
    net.weights[0, 1] = 1.0
    net.weights[1, 0] = -1.0  # This asymmetry is KEY
    net.weights[1, 1] = 4.5
    return net


def run_oscillator(net, duration=100, record_states=True):
    """Run the network and return time series."""
    net.randomize_outputs(0.1, 0.2)

    outputs = []
    states = [] if record_states else None
    steps = int(duration / net.step_size)

    for _ in range(steps):
        net.euler_step([0, 0])
        outputs.append(net.outputs.copy())
        if record_states:
            states.append(net.states.copy())

    return np.array(outputs), np.array(states) if states else None


def analyze_oscillator():
    """Main analysis of the oscillator."""
    fig = plt.figure(figsize=(14, 10))

    # ===== 1. Standard oscillator time series =====
    ax1 = fig.add_subplot(2, 2, 1)
    net = create_oscillator()
    outputs, states = run_oscillator(net, duration=50)
    times = np.arange(len(outputs)) * net.step_size

    ax1.plot(times, outputs[:, 0], label='Neuron 0', linewidth=2)
    ax1.plot(times, outputs[:, 1], label='Neuron 1', linewidth=2, alpha=0.8)
    ax1.set_xlabel('Time')
    ax1.set_ylabel('Output')
    ax1.set_title('Oscillator Output (Asymmetric Weights)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # ===== 2. Phase portrait (limit cycle) =====
    ax2 = fig.add_subplot(2, 2, 2)

    # Run longer to see the limit cycle clearly
    net = create_oscillator()
    outputs, states = run_oscillator(net, duration=100)

    # Plot trajectory in state space
    ax2.plot(states[1000:, 0], states[1000:, 1], 'b-', alpha=0.7, linewidth=1.5)
    ax2.scatter(states[1000, 0], states[1000, 1], c='green', s=100, zorder=5, label='After transient')

    ax2.set_xlabel('State 0 (y$_0$)')
    ax2.set_ylabel('State 1 (y$_1$)')
    ax2.set_title('Phase Portrait: Limit Cycle')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_aspect('equal', adjustable='box')

    # ===== 3. Compare symmetric vs asymmetric =====
    ax3 = fig.add_subplot(2, 2, 3)

    # Symmetric version (should NOT oscillate)
    net_sym = CTRNN(size=2, step_size=0.01)
    net_sym.taus = [1., 1.]
    net_sym.biases = [-2.75, -1.75]
    net_sym.weights[0, 0] = 4.5
    net_sym.weights[0, 1] = 1.0
    net_sym.weights[1, 0] = 1.0   # Now SYMMETRIC (no inhibition)
    net_sym.weights[1, 1] = 4.5

    outputs_sym, _ = run_oscillator(net_sym, duration=50, record_states=False)
    times_sym = np.arange(len(outputs_sym)) * net_sym.step_size

    ax3.plot(times_sym, outputs_sym[:, 0], label='Neuron 0', linewidth=2)
    ax3.plot(times_sym, outputs_sym[:, 1], label='Neuron 1', linewidth=2, alpha=0.8)
    ax3.set_xlabel('Time')
    ax3.set_ylabel('Output')
    ax3.set_title('Symmetric Weights: No Oscillation\n(w[1,0] = +1 instead of -1)')
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    # ===== 4. Frequency spectrum =====
    ax4 = fig.add_subplot(2, 2, 4)

    # Get a long run for better frequency resolution
    net = create_oscillator()
    outputs, _ = run_oscillator(net, duration=200, record_states=False)

    # Use second half to avoid transient
    signal = outputs[5000:, 0]
    signal = signal - np.mean(signal)  # Remove DC component

    # FFT
    from scipy.fft import fft, fftfreq
    N = len(signal)
    yf = fft(signal)
    xf = fftfreq(N, net.step_size)

    # Only positive frequencies
    pos_mask = xf > 0
    ax4.plot(xf[pos_mask], np.abs(yf[pos_mask]), linewidth=1.5)
    ax4.set_xlabel('Frequency (Hz)')
    ax4.set_ylabel('Amplitude')
    ax4.set_title('Frequency Spectrum')
    ax4.set_xlim(0, 1)
    ax4.grid(True, alpha=0.3)

    # Find peak frequency
    peak_idx = np.argmax(np.abs(yf[pos_mask]))
    peak_freq = xf[pos_mask][peak_idx]
    ax4.axvline(x=peak_freq, color='r', linestyle='--', alpha=0.7)
    ax4.annotate(f'Peak: {peak_freq:.3f} Hz',
                xy=(peak_freq, np.abs(yf[pos_mask][peak_idx])),
                xytext=(peak_freq + 0.1, np.abs(yf[pos_mask][peak_idx]) * 0.8),
                fontsize=10)

    plt.tight_layout()
    plt.savefig('learning/02_oscillator_analysis.png', dpi=150)
    print("Saved: learning/02_oscillator_analysis.png")

    return peak_freq


def parameter_sweep():
    """Explore how different parameters affect oscillation."""
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))

    # Vary the inhibitory weight
    inhib_weights = [-0.5, -1.0, -2.0]

    for i, w in enumerate(inhib_weights):
        net = CTRNN(size=2, step_size=0.01)
        net.taus = [1., 1.]
        net.biases = [-2.75, -1.75]
        net.weights[0, 0] = 4.5
        net.weights[0, 1] = 1.0
        net.weights[1, 0] = w   # Vary this
        net.weights[1, 1] = 4.5

        outputs, _ = run_oscillator(net, duration=50, record_states=False)
        times = np.arange(len(outputs)) * net.step_size

        axes[0, i].plot(times, outputs[:, 0], linewidth=1.5)
        axes[0, i].plot(times, outputs[:, 1], linewidth=1.5, alpha=0.8)
        axes[0, i].set_title(f'w[1,0] = {w}')
        axes[0, i].set_xlabel('Time')
        axes[0, i].set_ylabel('Output')
        axes[0, i].grid(True, alpha=0.3)

    # Vary the time constant
    tau_values = [0.5, 1.0, 2.0]

    for i, tau in enumerate(tau_values):
        net = create_oscillator()
        net.taus = [tau, tau]

        outputs, _ = run_oscillator(net, duration=50, record_states=False)
        times = np.arange(len(outputs)) * net.step_size

        axes[1, i].plot(times, outputs[:, 0], linewidth=1.5)
        axes[1, i].plot(times, outputs[:, 1], linewidth=1.5, alpha=0.8)
        axes[1, i].set_title(f'tau = {tau}')
        axes[1, i].set_xlabel('Time')
        axes[1, i].set_ylabel('Output')
        axes[1, i].grid(True, alpha=0.3)

    plt.suptitle('Parameter Effects on Oscillation', fontsize=14)
    plt.tight_layout()
    plt.savefig('learning/02_parameter_sweep.png', dpi=150)
    print("Saved: learning/02_parameter_sweep.png")


def main():
    print("="*60)
    print("CTRNN Oscillator Analysis")
    print("="*60)
    print()

    print("Analyzing the oscillator...")
    peak_freq = analyze_oscillator()
    print(f"   Peak oscillation frequency: {peak_freq:.3f} Hz")
    print(f"   Period: {1/peak_freq:.2f} time units")
    print()

    print("Running parameter sweep...")
    parameter_sweep()
    print()

    print("="*60)
    print("KEY INSIGHTS")
    print("="*60)
    print("""
    WHY DOES IT OSCILLATE?

    The key is the ASYMMETRIC connections:
    - Neuron 0 excites Neuron 1 (w[0,1] = +1)
    - Neuron 1 INHIBITS Neuron 0 (w[1,0] = -1)

    This creates a pursuit-evasion dynamic:
    1. When N0 is high, it pushes N1 up
    2. But N1 being high pushes N0 DOWN
    3. N0 drops, which lets N1 drop
    4. N0 can now recover, and the cycle repeats

    The self-excitation (w[0,0] = w[1,1] = 4.5) creates hysteresis,
    which helps maintain the oscillation amplitude.

    Without asymmetry (symmetric mutual excitation or inhibition),
    the network settles to a fixed point instead of oscillating.

    This is a fundamental principle in dynamical systems:
    asymmetric coupling enables oscillation.

    Reference: Beer (1995), Section on 2-neuron networks
    """)


if __name__ == "__main__":
    main()
