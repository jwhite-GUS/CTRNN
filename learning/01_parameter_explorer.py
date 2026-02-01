"""
Project 1: CTRNN Parameter Explorer
===================================
Systematically explore how each parameter affects network dynamics.

Run with:
    PYTHONPATH=/home/user/CTRNN python learning/01_parameter_explorer.py

Learning Goals:
- Understand how tau (time constant) affects response speed
- Understand how bias shifts the activation threshold
- Understand how gain controls sigmoid steepness
"""
import sys
sys.path.insert(0, '/home/user/CTRNN')

import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
from CTRNN import CTRNN


def explore_tau():
    """
    Tau (time constant) controls how fast the neuron responds.
    Higher tau = slower response, more temporal integration.

    Biological analog: membrane time constant = R * C
    """
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))

    taus = [0.1, 1.0, 5.0]

    for i, tau in enumerate(taus):
        net = CTRNN(size=1, step_size=0.01)
        net.taus = [tau]
        net.biases = [0.0]
        net.gains = [1.0]
        net.weights[0, 0] = 0  # No self-connection
        net.states = np.array([-2.0])    # Start below threshold

        outputs = []
        times = np.arange(0, 20, 0.01)

        for t in times:
            # Step input: zero until t=5, then 1.0
            external_input = [1.0] if t > 5 else [0.0]
            net.euler_step(external_input)
            outputs.append(net.outputs[0])

        axes[i].plot(times, outputs, linewidth=2)
        axes[i].set_title(f'tau = {tau}', fontsize=14)
        axes[i].set_xlabel('Time')
        axes[i].set_ylabel('Output')
        axes[i].axvline(x=5, color='r', linestyle='--', alpha=0.5, label='Input ON')
        axes[i].axhline(y=0.5, color='gray', linestyle=':', alpha=0.5)
        axes[i].legend()
        axes[i].set_ylim(0, 1)
        axes[i].grid(True, alpha=0.3)

    plt.suptitle('Effect of Time Constant (tau) on Response Speed', fontsize=16)
    plt.tight_layout()
    plt.savefig('learning/01a_tau_effects.png', dpi=150)
    print("Saved: learning/01a_tau_effects.png")


def explore_bias():
    """
    Bias shifts the activation threshold.
    Negative bias = higher threshold (needs more input to activate)
    Positive bias = lower threshold (activates more easily)
    """
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))

    biases = [-2.0, 0.0, 2.0]

    for i, bias in enumerate(biases):
        net = CTRNN(size=1, step_size=0.01)
        net.taus = [1.0]
        net.biases = [bias]
        net.gains = [1.0]
        net.weights[0, 0] = 0
        net.states = np.array([0.0])

        outputs = []
        times = np.arange(0, 10, 0.01)

        for t in times:
            net.euler_step([0.0])  # No external input
            outputs.append(net.outputs[0])

        axes[i].plot(times, outputs, linewidth=2)
        axes[i].axhline(y=0.5, color='r', linestyle='--', alpha=0.5)
        axes[i].set_title(f'bias = {bias}', fontsize=14)
        axes[i].set_xlabel('Time')
        axes[i].set_ylabel('Output')
        axes[i].set_ylim(0, 1)
        axes[i].grid(True, alpha=0.3)

        # Add annotation for resting level
        final = outputs[-1]
        axes[i].annotate(f'Rests at {final:.2f}',
                        xy=(8, final),
                        fontsize=10)

    plt.suptitle('Effect of Bias on Resting State', fontsize=16)
    plt.tight_layout()
    plt.savefig('learning/01b_bias_effects.png', dpi=150)
    print("Saved: learning/01b_bias_effects.png")


def explore_gain():
    """
    Gain controls the steepness of the sigmoid.
    Higher gain = sharper transition (more switch-like)
    Lower gain = smoother transition (more graded)
    """
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))

    gains = [0.5, 1.0, 5.0]

    for i, gain in enumerate(gains):
        x = np.linspace(-5, 5, 200)
        y = 1 / (1 + np.exp(-gain * x))

        axes[i].plot(x, y, linewidth=2)
        axes[i].set_title(f'gain = {gain}', fontsize=14)
        axes[i].set_xlabel('State (y + bias)')
        axes[i].set_ylabel('Output = sigmoid(gain * x)')
        axes[i].axhline(y=0.5, color='r', linestyle='--', alpha=0.5)
        axes[i].axvline(x=0, color='r', linestyle='--', alpha=0.5)
        axes[i].grid(True, alpha=0.3)
        axes[i].set_ylim(0, 1)

    plt.suptitle('Effect of Gain on Sigmoid Steepness', fontsize=16)
    plt.tight_layout()
    plt.savefig('learning/01c_gain_effects.png', dpi=150)
    print("Saved: learning/01c_gain_effects.png")


def explore_self_connection():
    """
    Self-connection (weight from neuron to itself) creates interesting dynamics:
    - Weak self-excitation: faster decay
    - Strong self-excitation: slower decay, can create bistability
    - Self-inhibition: faster decay
    """
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))

    self_weights = [-2.0, 0.0, 4.0]
    labels = ['Self-inhibition', 'No self-connection', 'Self-excitation']

    for i, w in enumerate(self_weights):
        net = CTRNN(size=1, step_size=0.01)
        net.taus = [1.0]
        net.biases = [0.0]
        net.weights[0, 0] = w
        net.outputs = np.array([0.7])  # Start above center

        outputs = []
        times = np.arange(0, 20, 0.01)

        for t in times:
            net.euler_step([0.0])
            outputs.append(net.outputs[0])

        axes[i].plot(times, outputs, linewidth=2)
        axes[i].set_title(f'w_self = {w}\n({labels[i]})', fontsize=12)
        axes[i].set_xlabel('Time')
        axes[i].set_ylabel('Output')
        axes[i].axhline(y=0.5, color='r', linestyle='--', alpha=0.5)
        axes[i].set_ylim(0, 1)
        axes[i].grid(True, alpha=0.3)

    plt.suptitle('Effect of Self-Connection Weight', fontsize=16)
    plt.tight_layout()
    plt.savefig('learning/01d_self_weight_effects.png', dpi=150)
    print("Saved: learning/01d_self_weight_effects.png")


def main():
    print("="*60)
    print("CTRNN Parameter Explorer")
    print("="*60)
    print()

    print("1. Exploring TAU (time constant)...")
    explore_tau()
    print("   Key insight: Larger tau = slower response, more integration")
    print()

    print("2. Exploring BIAS...")
    explore_bias()
    print("   Key insight: Bias shifts resting state and activation threshold")
    print()

    print("3. Exploring GAIN...")
    explore_gain()
    print("   Key insight: Higher gain = more binary/switch-like behavior")
    print()

    print("4. Exploring SELF-CONNECTION...")
    explore_self_connection()
    print("   Key insight: Self-excitation can create bistability (memory)")
    print()

    print("="*60)
    print("All plots saved to learning/ directory")
    print("="*60)


if __name__ == "__main__":
    main()
