#!/usr/bin/env python3
"""
Interactive Single Neuron CTRNN Laboratory
==========================================

A visual, interactive tool for understanding CTRNN dynamics at the
single-neuron level. Shows each calculation component in real-time,
comparing different activation functions side by side.

Based on the CTRNN equation:
    τ * dy/dt = -y + w*σ(y+θ) + I

Where:
    y      = membrane potential (state)
    τ (tau)= time constant
    w      = self-weight (recurrent connection)
    θ      = bias
    σ      = activation function (sigmoid, tanh, etc.)
    I      = external input

Run with:
    python learning/interactive_single_neuron.py
"""

import sys
sys.path.insert(0, '/home/user/CTRNN')

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button, RadioButtons, CheckButtons
from matplotlib.animation import FuncAnimation
from collections import deque
import matplotlib.patches as mpatches

# ============================================================================
# ACTIVATION FUNCTIONS
# ============================================================================

def sigmoid(x):
    """Standard logistic sigmoid: σ(x) = 1/(1+e^(-x)), output in [0,1]"""
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))

def sigmoid_centered(x):
    """Zero-centered sigmoid: σ(x) - 0.5, output in [-0.5, 0.5]"""
    return sigmoid(x) - 0.5

def tanh_activation(x):
    """Hyperbolic tangent: output in [-1, 1]"""
    return np.tanh(x)

def relu(x):
    """ReLU: max(0, x)"""
    return np.maximum(0, x)

def linear(x):
    """Linear (identity): just returns x"""
    return x

ACTIVATION_FUNCTIONS = {
    'sigmoid': (sigmoid, '[0, 1]', '#3498db'),
    'sigmoid_centered': (sigmoid_centered, '[-0.5, 0.5]', '#9b59b6'),
    'tanh': (tanh_activation, '[-1, 1]', '#e74c3c'),
    'relu': (relu, '[0, ∞)', '#2ecc71'),
    'linear': (linear, '(-∞, ∞)', '#f39c12'),
}

# ============================================================================
# SINGLE NEURON SIMULATOR
# ============================================================================

class SingleNeuronCTRNN:
    """
    Single CTRNN neuron with detailed calculation tracking.

    Tracks every intermediate value for visualization:
    - y_prior: state before update
    - activation_input: y + bias (input to activation)
    - sigma_y: σ(y + θ)
    - weighted_feedback: w * σ(y + θ)
    - total_drive: w * σ(y + θ) + I
    - leak_term: -y (pull toward zero)
    - net_current: -y + w*σ(y+θ) + I
    - dy_dt: (1/τ) * net_current
    - y_next: y + dt * dy_dt
    """

    def __init__(self, dt=0.01):
        # Parameters
        self.dt = dt
        self.tau = 1.0
        self.weight = 5.0  # Self-connection weight
        self.bias = -5.0
        self.external_input = 10.0
        self.activation_name = 'sigmoid'

        # State
        self.y = 0.0  # Membrane potential

        # Calculation trace (for display)
        self.trace = {}

    @property
    def activation_func(self):
        return ACTIVATION_FUNCTIONS[self.activation_name][0]

    def step(self):
        """
        Perform one Euler integration step, tracking all calculations.

        The CTRNN equation:
            τ * dy/dt = -y + w*σ(y+θ) + I

        Rearranged:
            dy/dt = (1/τ) * (-y + w*σ(y+θ) + I)

        Euler step:
            y_next = y + dt * dy/dt
        """
        σ = self.activation_func

        # Store prior state
        y_prior = self.y

        # Step 1: Compute activation input
        activation_input = self.y + self.bias  # y + θ

        # Step 2: Apply activation function
        sigma_y = σ(activation_input)  # σ(y + θ)

        # Step 3: Weight the feedback
        weighted_feedback = self.weight * sigma_y  # w * σ(y + θ)

        # Step 4: Total drive (feedback + external input)
        total_drive = weighted_feedback + self.external_input  # w*σ(y+θ) + I

        # Step 5: Neural leak term (pulls toward zero)
        leak_term = -self.y  # -y

        # Step 6: Net current (total change before time constant)
        net_current = leak_term + total_drive  # -y + w*σ(y+θ) + I

        # Step 7: Rate of change (scaled by time constant)
        dy_dt = (1.0 / self.tau) * net_current  # (1/τ) * (-y + w*σ(y+θ) + I)

        # Step 8: Euler integration
        y_next = self.y + self.dt * dy_dt

        # Update state
        self.y = y_next

        # Store trace for visualization
        self.trace = {
            'y_prior': y_prior,
            'activation_input': activation_input,
            'sigma_y': sigma_y,
            'weighted_feedback': weighted_feedback,
            'external_input': self.external_input,
            'total_drive': total_drive,
            'leak_term': leak_term,
            'net_current': net_current,
            'tau': self.tau,
            'dy_dt': dy_dt,
            'dt': self.dt,
            'y_next': y_next,
        }

        return self.trace

    def reset(self, y=0.0):
        self.y = y
        self.trace = {}


# ============================================================================
# INTERACTIVE VISUALIZATION
# ============================================================================

class InteractiveSingleNeuronLab:
    """
    Interactive laboratory for exploring single neuron CTRNN dynamics.
    """

    def __init__(self):
        # Create neurons for each activation function we want to compare
        self.neurons = {}
        self.active_functions = ['sigmoid', 'tanh']  # Start with two

        for name in ACTIVATION_FUNCTIONS:
            neuron = SingleNeuronCTRNN(dt=0.01)
            neuron.activation_name = name
            self.neurons[name] = neuron

        # History buffers for plotting
        self.history_length = 500
        self.histories = {name: {
            'time': deque(maxlen=self.history_length),
            'y': deque(maxlen=self.history_length),
            'sigma_y': deque(maxlen=self.history_length),
            'dy_dt': deque(maxlen=self.history_length),
        } for name in ACTIVATION_FUNCTIONS}

        self.time = 0.0
        self.running = False
        self.dt = 0.01

        # Setup the figure
        self.setup_figure()

    def setup_figure(self):
        """Create the matplotlib figure with all components."""
        # Use dark theme
        plt.style.use('dark_background')

        # Create figure with custom layout
        self.fig = plt.figure(figsize=(16, 10))
        self.fig.patch.set_facecolor('#1a1a2e')

        # Title
        self.fig.suptitle('Single Neuron CTRNN Laboratory',
                         fontsize=18, fontweight='bold', color='#eee')

        # Create grid for subplots
        gs = self.fig.add_gridspec(4, 4, hspace=0.4, wspace=0.3,
                                   left=0.06, right=0.72, top=0.92, bottom=0.08)

        # Main state plot (y over time)
        self.ax_state = self.fig.add_subplot(gs[0:2, 0:2])
        self.ax_state.set_title('Membrane Potential (y)', color='#ccc')
        self.ax_state.set_xlabel('Time', color='#aaa')
        self.ax_state.set_ylabel('y', color='#aaa')
        self.ax_state.set_facecolor('#16213e')
        self.ax_state.grid(True, alpha=0.2)

        # Activation output plot
        self.ax_activation = self.fig.add_subplot(gs[0:2, 2:4])
        self.ax_activation.set_title('Activation Output σ(y+θ)', color='#ccc')
        self.ax_activation.set_xlabel('Time', color='#aaa')
        self.ax_activation.set_ylabel('σ(y+θ)', color='#aaa')
        self.ax_activation.set_facecolor('#16213e')
        self.ax_activation.grid(True, alpha=0.2)

        # Rate of change plot
        self.ax_dydt = self.fig.add_subplot(gs[2, 0:2])
        self.ax_dydt.set_title('Rate of Change (dy/dt)', color='#ccc')
        self.ax_dydt.set_xlabel('Time', color='#aaa')
        self.ax_dydt.set_ylabel('dy/dt', color='#aaa')
        self.ax_dydt.set_facecolor('#16213e')
        self.ax_dydt.grid(True, alpha=0.2)

        # Activation function shapes
        self.ax_func = self.fig.add_subplot(gs[2, 2:4])
        self.ax_func.set_title('Activation Functions', color='#ccc')
        self.ax_func.set_xlabel('Input (y+θ)', color='#aaa')
        self.ax_func.set_ylabel('Output', color='#aaa')
        self.ax_func.set_facecolor('#16213e')
        self.ax_func.grid(True, alpha=0.2)
        self.draw_activation_functions()

        # Calculation breakdown panel
        self.ax_calc = self.fig.add_subplot(gs[3, :])
        self.ax_calc.set_facecolor('#16213e')
        self.ax_calc.axis('off')
        self.ax_calc.set_title('Live Calculation Breakdown', color='#ccc', loc='left')

        # Initialize plot lines
        self.lines_state = {}
        self.lines_activation = {}
        self.lines_dydt = {}
        self.markers = {}  # Current position markers on activation func plot

        for name, (_, _, color) in ACTIVATION_FUNCTIONS.items():
            self.lines_state[name], = self.ax_state.plot([], [], color=color,
                                                          label=name, linewidth=1.5, alpha=0.8)
            self.lines_activation[name], = self.ax_activation.plot([], [], color=color,
                                                                    label=name, linewidth=1.5, alpha=0.8)
            self.lines_dydt[name], = self.ax_dydt.plot([], [], color=color,
                                                        label=name, linewidth=1.5, alpha=0.8)

        # Legends
        self.ax_state.legend(loc='upper right', fontsize=8)
        self.ax_activation.legend(loc='upper right', fontsize=8)

        # Create control panel on the right side
        self.setup_controls()

        # Calculation text
        self.calc_text = self.ax_calc.text(0.02, 0.9, '', transform=self.ax_calc.transAxes,
                                           fontsize=9, family='monospace', color='#ddd',
                                           verticalalignment='top')

    def draw_activation_functions(self):
        """Draw the shapes of all activation functions."""
        x = np.linspace(-10, 10, 200)
        for name, (func, range_str, color) in ACTIVATION_FUNCTIONS.items():
            y = func(x)
            self.ax_func.plot(x, y, color=color, label=f'{name} {range_str}',
                             linewidth=1.5, alpha=0.7)
        self.ax_func.axhline(y=0, color='white', linewidth=0.5, alpha=0.3)
        self.ax_func.axvline(x=0, color='white', linewidth=0.5, alpha=0.3)
        self.ax_func.legend(loc='lower right', fontsize=7)
        self.ax_func.set_xlim(-10, 10)
        self.ax_func.set_ylim(-1.5, 1.5)

    def setup_controls(self):
        """Create sliders and buttons for parameter control."""
        # Control panel background
        ctrl_left = 0.75
        ctrl_width = 0.22

        # Slider positions
        slider_height = 0.02
        slider_spacing = 0.045
        start_y = 0.85

        # Parameter sliders
        self.sliders = {}

        params = [
            ('tau', 'τ (Time Constant)', 0.1, 5.0, 1.0),
            ('weight', 'w (Self-Weight)', -10.0, 10.0, 5.0),
            ('bias', 'θ (Bias)', -10.0, 10.0, -5.0),
            ('input', 'I (External Input)', -10.0, 20.0, 10.0),
            ('dt', 'Δt (Step Size)', 0.001, 0.1, 0.01),
        ]

        for i, (key, label, vmin, vmax, vinit) in enumerate(params):
            y_pos = start_y - i * slider_spacing
            ax = self.fig.add_axes([ctrl_left, y_pos, ctrl_width - 0.02, slider_height])
            ax.set_facecolor('#16213e')
            slider = Slider(ax, label, vmin, vmax, valinit=vinit, color='#3498db')
            slider.label.set_color('#ccc')
            slider.valtext.set_color('#fff')
            self.sliders[key] = slider
            slider.on_changed(self.on_slider_change)

        # Activation function checkboxes
        check_y = start_y - len(params) * slider_spacing - 0.05
        ax_check = self.fig.add_axes([ctrl_left, check_y - 0.15, ctrl_width - 0.02, 0.18])
        ax_check.set_facecolor('#16213e')
        ax_check.set_title('Activation Functions', color='#ccc', fontsize=10, loc='left')

        labels = list(ACTIVATION_FUNCTIONS.keys())
        actives = [name in self.active_functions for name in labels]
        colors = [ACTIVATION_FUNCTIONS[name][2] for name in labels]

        self.check_buttons = CheckButtons(ax_check, labels, actives)
        for i, (label, color) in enumerate(zip(self.check_buttons.labels, colors)):
            label.set_color(color)
            label.set_fontsize(9)
        self.check_buttons.on_clicked(self.on_activation_toggle)

        # Control buttons
        btn_y = check_y - 0.22
        btn_height = 0.04
        btn_spacing = 0.05

        ax_start = self.fig.add_axes([ctrl_left, btn_y, 0.08, btn_height])
        self.btn_start = Button(ax_start, 'Start', color='#27ae60', hovercolor='#2ecc71')
        self.btn_start.label.set_color('white')
        self.btn_start.on_clicked(self.on_start)

        ax_stop = self.fig.add_axes([ctrl_left + 0.09, btn_y, 0.08, btn_height])
        self.btn_stop = Button(ax_stop, 'Stop', color='#c0392b', hovercolor='#e74c3c')
        self.btn_stop.label.set_color('white')
        self.btn_stop.on_clicked(self.on_stop)

        ax_reset = self.fig.add_axes([ctrl_left, btn_y - btn_spacing, 0.08, btn_height])
        self.btn_reset = Button(ax_reset, 'Reset', color='#8e44ad', hovercolor='#9b59b6')
        self.btn_reset.label.set_color('white')
        self.btn_reset.on_clicked(self.on_reset)

        ax_step = self.fig.add_axes([ctrl_left + 0.09, btn_y - btn_spacing, 0.08, btn_height])
        self.btn_step = Button(ax_step, 'Step', color='#2980b9', hovercolor='#3498db')
        self.btn_step.label.set_color('white')
        self.btn_step.on_clicked(self.on_step)

        # Pulse input button
        ax_pulse = self.fig.add_axes([ctrl_left, btn_y - 2*btn_spacing, ctrl_width - 0.02, btn_height])
        self.btn_pulse = Button(ax_pulse, 'Pulse Input (+5 for 50 steps)',
                               color='#f39c12', hovercolor='#f1c40f')
        self.btn_pulse.label.set_color('black')
        self.btn_pulse.on_clicked(self.on_pulse)

        # Info text
        info_y = btn_y - 3*btn_spacing - 0.02
        self.fig.text(ctrl_left, info_y,
                     'CTRNN Equation:\n'
                     'τ·dy/dt = -y + w·σ(y+θ) + I\n\n'
                     'Components:\n'
                     '  -y: leak (decay to 0)\n'
                     '  w·σ(y+θ): self-feedback\n'
                     '  I: external input\n'
                     '  τ: time constant',
                     fontsize=9, color='#aaa', family='monospace',
                     verticalalignment='top')

        self.pulse_remaining = 0
        self.pulse_amount = 5.0

    def on_slider_change(self, val):
        """Update neuron parameters when sliders change."""
        for name, neuron in self.neurons.items():
            neuron.tau = self.sliders['tau'].val
            neuron.weight = self.sliders['weight'].val
            neuron.bias = self.sliders['bias'].val
            neuron.external_input = self.sliders['input'].val
            neuron.dt = self.sliders['dt'].val
        self.dt = self.sliders['dt'].val

    def on_activation_toggle(self, label):
        """Toggle activation function visibility."""
        if label in self.active_functions:
            self.active_functions.remove(label)
        else:
            self.active_functions.append(label)
        self.update_line_visibility()

    def update_line_visibility(self):
        """Update which lines are visible."""
        for name in ACTIVATION_FUNCTIONS:
            visible = name in self.active_functions
            self.lines_state[name].set_visible(visible)
            self.lines_activation[name].set_visible(visible)
            self.lines_dydt[name].set_visible(visible)

    def on_start(self, event):
        self.running = True

    def on_stop(self, event):
        self.running = False

    def on_reset(self, event):
        self.time = 0.0
        for name in self.neurons:
            self.neurons[name].reset(0.0)
            for key in self.histories[name]:
                self.histories[name][key].clear()
        self.pulse_remaining = 0

    def on_step(self, event):
        """Perform a single step."""
        self.do_step()
        self.update_plots()
        self.fig.canvas.draw_idle()

    def on_pulse(self, event):
        """Add a pulse to the input for 50 steps."""
        self.pulse_remaining = 50

    def do_step(self):
        """Perform one simulation step for all active neurons."""
        # Handle pulse
        original_input = self.sliders['input'].val
        if self.pulse_remaining > 0:
            for neuron in self.neurons.values():
                neuron.external_input = original_input + self.pulse_amount
            self.pulse_remaining -= 1
        else:
            for neuron in self.neurons.values():
                neuron.external_input = original_input

        # Step each neuron
        for name in self.active_functions:
            neuron = self.neurons[name]
            trace = neuron.step()

            # Record history
            self.histories[name]['time'].append(self.time)
            self.histories[name]['y'].append(trace['y_next'])
            self.histories[name]['sigma_y'].append(trace['sigma_y'])
            self.histories[name]['dy_dt'].append(trace['dy_dt'])

        self.time += self.dt

    def update_plots(self):
        """Update all plot lines with current data."""
        # Update lines for active functions
        for name in self.active_functions:
            hist = self.histories[name]
            if len(hist['time']) > 0:
                times = list(hist['time'])
                self.lines_state[name].set_data(times, list(hist['y']))
                self.lines_activation[name].set_data(times, list(hist['sigma_y']))
                self.lines_dydt[name].set_data(times, list(hist['dy_dt']))

        # Autoscale axes
        self.ax_state.relim()
        self.ax_state.autoscale_view()
        self.ax_activation.relim()
        self.ax_activation.autoscale_view()
        self.ax_dydt.relim()
        self.ax_dydt.autoscale_view()

        # Update calculation breakdown text
        self.update_calc_text()

    def update_calc_text(self):
        """Update the calculation breakdown display."""
        if not self.active_functions:
            return

        # Show calculation for first active function
        name = self.active_functions[0]
        neuron = self.neurons[name]
        trace = neuron.trace

        if not trace:
            return

        text = (
            f"[{name.upper()}]  t = {self.time:.3f}\n"
            f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
            f"y_prior     = {trace['y_prior']:>10.6f}     │  Membrane potential before update\n"
            f"y + θ       = {trace['activation_input']:>10.6f}     │  Activation input (y + bias)\n"
            f"σ(y+θ)      = {trace['sigma_y']:>10.6f}     │  Activation output\n"
            f"w·σ(y+θ)    = {trace['weighted_feedback']:>10.6f}     │  Weighted self-feedback\n"
            f"I           = {trace['external_input']:>10.6f}     │  External input\n"
            f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
            f"-y          = {trace['leak_term']:>10.6f}     │  Neural leak (decay toward 0)\n"
            f"w·σ(y+θ)+I  = {trace['total_drive']:>10.6f}     │  Total drive\n"
            f"net_current = {trace['net_current']:>10.6f}     │  -y + w·σ(y+θ) + I\n"
            f"(1/τ)       = {1/trace['tau']:>10.6f}     │  Time constant factor\n"
            f"dy/dt       = {trace['dy_dt']:>10.6f}     │  Rate of change\n"
            f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
            f"Δt          = {trace['dt']:>10.6f}     │  Integration step size\n"
            f"y_next      = {trace['y_next']:>10.6f}     │  y_prior + Δt·(dy/dt)\n"
        )

        self.calc_text.set_text(text)

    def animate(self, frame):
        """Animation callback."""
        if self.running:
            # Do multiple steps per frame for speed
            for _ in range(5):
                self.do_step()
            self.update_plots()
        return list(self.lines_state.values()) + list(self.lines_activation.values())

    def run(self):
        """Start the interactive visualization."""
        self.update_line_visibility()
        self.ani = FuncAnimation(self.fig, self.animate, interval=20, blit=False)
        plt.show()


# ============================================================================
# MAIN
# ============================================================================

if __name__ == '__main__':
    print("="*70)
    print("Single Neuron CTRNN Laboratory")
    print("="*70)
    print("""
    This interactive tool lets you explore single neuron CTRNN dynamics.

    Controls:
    - Sliders: Adjust τ, weight, bias, input, and step size
    - Checkboxes: Toggle different activation functions
    - Start/Stop: Control simulation
    - Step: Single step forward
    - Reset: Clear history and reset state
    - Pulse: Add temporary +5 to input

    Watch the calculation breakdown to see each step of the CTRNN equation!
    """)

    lab = InteractiveSingleNeuronLab()
    lab.run()
