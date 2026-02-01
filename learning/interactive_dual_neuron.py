#!/usr/bin/env python3
"""
Interactive Dual Neuron CTRNN Laboratory
=========================================

Explore how two CTRNN neurons interact through their connections.
Visualizes the weight matrix, individual neuron states, and how
asymmetric connections create oscillations.

The 2-neuron CTRNN equations:
    τ₀·dy₀/dt = -y₀ + w₀₀·σ(y₀+θ₀) + w₀₁·σ(y₁+θ₁) + I₀
    τ₁·dy₁/dt = -y₁ + w₁₀·σ(y₀+θ₀) + w₁₁·σ(y₁+θ₁) + I₁

Run with:
    python learning/interactive_dual_neuron.py
"""

import sys
sys.path.insert(0, '/home/user/CTRNN')

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button, RadioButtons
from matplotlib.animation import FuncAnimation
from matplotlib.patches import FancyArrowPatch, Circle
import matplotlib.patches as mpatches
from collections import deque

# ============================================================================
# ACTIVATION FUNCTIONS
# ============================================================================

def sigmoid(x):
    """Standard logistic sigmoid"""
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))

def tanh_activation(x):
    """Hyperbolic tangent"""
    return np.tanh(x)

# ============================================================================
# DUAL NEURON SIMULATOR
# ============================================================================

class DualNeuronCTRNN:
    """
    Two coupled CTRNN neurons with full connection tracking.
    """

    def __init__(self, dt=0.01):
        self.dt = dt
        self.size = 2

        # Per-neuron parameters
        self.taus = np.array([1.0, 1.0])
        self.biases = np.array([-2.75, -1.75])  # Oscillator defaults
        self.gains = np.array([1.0, 1.0])

        # Weight matrix: weights[i,j] = connection from j to i
        self.weights = np.array([
            [4.5,  1.0],   # To neuron 0: self=4.5, from N1=1.0
            [-1.0, 4.5],   # To neuron 1: from N0=-1.0, self=4.5
        ])

        # External inputs
        self.inputs = np.array([0.0, 0.0])

        # State
        self.states = np.array([0.0, 0.0])
        self.outputs = sigmoid(self.gains * (self.states + self.biases))

        # Activation function
        self.activation = sigmoid

        # Detailed trace for both neurons
        self.traces = [{}, {}]

    def step(self):
        """Perform one Euler step with full trace."""
        σ = self.activation

        # Store prior states
        y_prior = self.states.copy()
        o_prior = self.outputs.copy()

        traces = []
        for i in range(2):
            trace = {'neuron': i}

            # Prior state
            trace['y_prior'] = y_prior[i]
            trace['o_prior'] = o_prior[i]

            # Activation inputs
            trace['activation_input_0'] = y_prior[0] + self.biases[0]
            trace['activation_input_1'] = y_prior[1] + self.biases[1]

            # Activation outputs from each neuron
            trace['sigma_0'] = o_prior[0]
            trace['sigma_1'] = o_prior[1]

            # Weighted inputs from each connection
            trace['w_self'] = self.weights[i, i]
            trace['w_other'] = self.weights[i, 1-i]
            trace['from_self'] = self.weights[i, i] * o_prior[i]
            trace['from_other'] = self.weights[i, 1-i] * o_prior[1-i]

            # Total recurrent input
            trace['recurrent_total'] = trace['from_self'] + trace['from_other']

            # External input
            trace['external'] = self.inputs[i]

            # Total drive
            trace['total_drive'] = trace['recurrent_total'] + trace['external']

            # Leak term
            trace['leak'] = -y_prior[i]

            # Net current
            trace['net_current'] = trace['leak'] + trace['total_drive']

            # Time constant
            trace['tau'] = self.taus[i]

            # Rate of change
            trace['dy_dt'] = (1.0 / self.taus[i]) * trace['net_current']

            traces.append(trace)

        # Update states
        for i in range(2):
            self.states[i] = y_prior[i] + self.dt * traces[i]['dy_dt']
            traces[i]['y_next'] = self.states[i]

        # Update outputs
        self.outputs = σ(self.gains * (self.states + self.biases))
        for i in range(2):
            traces[i]['o_next'] = self.outputs[i]

        self.traces = traces
        return traces

    def reset(self):
        self.states = np.random.uniform(0.1, 0.2, 2)
        self.outputs = sigmoid(self.gains * (self.states + self.biases))
        self.traces = [{}, {}]


# ============================================================================
# INTERACTIVE VISUALIZATION
# ============================================================================

class InteractiveDualNeuronLab:
    """Interactive laboratory for exploring dual neuron CTRNN dynamics."""

    def __init__(self):
        self.neuron = DualNeuronCTRNN(dt=0.01)
        self.neuron.reset()

        # History
        self.history_length = 1000
        self.history = {
            'time': deque(maxlen=self.history_length),
            'y0': deque(maxlen=self.history_length),
            'y1': deque(maxlen=self.history_length),
            'o0': deque(maxlen=self.history_length),
            'o1': deque(maxlen=self.history_length),
        }

        self.time = 0.0
        self.running = False

        self.setup_figure()

    def setup_figure(self):
        """Create the figure."""
        plt.style.use('dark_background')

        self.fig = plt.figure(figsize=(18, 11))
        self.fig.patch.set_facecolor('#1a1a2e')
        self.fig.suptitle('Dual Neuron CTRNN Laboratory',
                         fontsize=18, fontweight='bold', color='#eee')

        # Grid layout
        gs = self.fig.add_gridspec(4, 5, hspace=0.35, wspace=0.35,
                                   left=0.05, right=0.72, top=0.92, bottom=0.06)

        # Network diagram
        self.ax_network = self.fig.add_subplot(gs[0:2, 0:2])
        self.ax_network.set_title('Network Diagram', color='#ccc')
        self.ax_network.set_facecolor('#16213e')
        self.ax_network.set_xlim(-2, 2)
        self.ax_network.set_ylim(-1.5, 1.5)
        self.ax_network.set_aspect('equal')
        self.ax_network.axis('off')

        # Output time series
        self.ax_output = self.fig.add_subplot(gs[0, 2:5])
        self.ax_output.set_title('Neuron Outputs σ(y+θ)', color='#ccc')
        self.ax_output.set_xlabel('Time', color='#aaa')
        self.ax_output.set_facecolor('#16213e')
        self.ax_output.grid(True, alpha=0.2)

        # State time series
        self.ax_state = self.fig.add_subplot(gs[1, 2:5])
        self.ax_state.set_title('Membrane Potentials (y)', color='#ccc')
        self.ax_state.set_xlabel('Time', color='#aaa')
        self.ax_state.set_facecolor('#16213e')
        self.ax_state.grid(True, alpha=0.2)

        # Phase portrait
        self.ax_phase = self.fig.add_subplot(gs[2, 0:2])
        self.ax_phase.set_title('Phase Portrait (y₀ vs y₁)', color='#ccc')
        self.ax_phase.set_xlabel('y₀', color='#aaa')
        self.ax_phase.set_ylabel('y₁', color='#aaa')
        self.ax_phase.set_facecolor('#16213e')
        self.ax_phase.grid(True, alpha=0.2)

        # Weight matrix heatmap
        self.ax_weights = self.fig.add_subplot(gs[2, 2:3])
        self.ax_weights.set_title('Weight Matrix', color='#ccc')
        self.ax_weights.set_facecolor('#16213e')

        # Calculation breakdown for neuron 0
        self.ax_calc0 = self.fig.add_subplot(gs[3, 0:2])
        self.ax_calc0.set_facecolor('#16213e')
        self.ax_calc0.axis('off')
        self.ax_calc0.set_title('Neuron 0 Calculations', color='#3498db', loc='left')

        # Calculation breakdown for neuron 1
        self.ax_calc1 = self.fig.add_subplot(gs[3, 2:4])
        self.ax_calc1.set_facecolor('#16213e')
        self.ax_calc1.axis('off')
        self.ax_calc1.set_title('Neuron 1 Calculations', color='#e74c3c', loc='left')

        # Info panel
        self.ax_info = self.fig.add_subplot(gs[2:4, 4])
        self.ax_info.set_facecolor('#16213e')
        self.ax_info.axis('off')

        # Initialize plots
        self.line_o0, = self.ax_output.plot([], [], '#3498db', label='N0', linewidth=2)
        self.line_o1, = self.ax_output.plot([], [], '#e74c3c', label='N1', linewidth=2)
        self.ax_output.legend(loc='upper right')

        self.line_y0, = self.ax_state.plot([], [], '#3498db', label='N0', linewidth=2)
        self.line_y1, = self.ax_state.plot([], [], '#e74c3c', label='N1', linewidth=2)
        self.ax_state.legend(loc='upper right')

        self.line_phase, = self.ax_phase.plot([], [], '#9b59b6', linewidth=1, alpha=0.7)
        self.point_phase, = self.ax_phase.plot([], [], 'o', color='#f1c40f', markersize=10)

        # Text displays
        self.calc0_text = self.ax_calc0.text(0.02, 0.95, '', transform=self.ax_calc0.transAxes,
                                             fontsize=8, family='monospace', color='#3498db',
                                             verticalalignment='top')
        self.calc1_text = self.ax_calc1.text(0.02, 0.95, '', transform=self.ax_calc1.transAxes,
                                             fontsize=8, family='monospace', color='#e74c3c',
                                             verticalalignment='top')

        # Draw network diagram
        self.draw_network()

        # Setup controls
        self.setup_controls()

    def draw_network(self):
        """Draw the neural network diagram."""
        ax = self.ax_network

        # Neuron positions
        n0_pos = (-0.8, 0)
        n1_pos = (0.8, 0)

        # Draw neurons as circles
        self.neuron0_circle = Circle(n0_pos, 0.3, fill=True, facecolor='#3498db',
                                     edgecolor='white', linewidth=2)
        self.neuron1_circle = Circle(n1_pos, 0.3, fill=True, facecolor='#e74c3c',
                                     edgecolor='white', linewidth=2)
        ax.add_patch(self.neuron0_circle)
        ax.add_patch(self.neuron1_circle)

        # Labels
        ax.text(n0_pos[0], n0_pos[1], 'N0', ha='center', va='center',
                fontsize=14, fontweight='bold', color='white')
        ax.text(n1_pos[0], n1_pos[1], 'N1', ha='center', va='center',
                fontsize=14, fontweight='bold', color='white')

        # Self-connection arrows (loops)
        self.draw_self_loop(ax, n0_pos, 0.3, 'left', '#3498db')
        self.draw_self_loop(ax, n1_pos, 0.3, 'right', '#e74c3c')

        # Cross-connections
        # N0 -> N1 (bottom arc)
        self.arrow_01 = ax.annotate('', xy=(n1_pos[0]-0.3, n1_pos[1]-0.1),
                                    xytext=(n0_pos[0]+0.3, n0_pos[1]-0.1),
                                    arrowprops=dict(arrowstyle='->', color='#2ecc71',
                                                   connectionstyle='arc3,rad=-0.3', lw=2))

        # N1 -> N0 (top arc)
        self.arrow_10 = ax.annotate('', xy=(n0_pos[0]+0.3, n0_pos[1]+0.1),
                                    xytext=(n1_pos[0]-0.3, n1_pos[1]+0.1),
                                    arrowprops=dict(arrowstyle='->', color='#e74c3c',
                                                   connectionstyle='arc3,rad=-0.3', lw=2))

        # Weight labels
        self.w00_text = ax.text(n0_pos[0]-0.6, n0_pos[1]+0.7, '', fontsize=9, color='#3498db')
        self.w11_text = ax.text(n1_pos[0]+0.3, n1_pos[1]+0.7, '', fontsize=9, color='#e74c3c')
        self.w01_text = ax.text(0, -0.5, '', fontsize=9, color='#2ecc71', ha='center')
        self.w10_text = ax.text(0, 0.5, '', fontsize=9, color='#e74c3c', ha='center')

        # Output displays
        self.o0_text = ax.text(n0_pos[0], n0_pos[1]-0.55, '', fontsize=10, color='#fff', ha='center')
        self.o1_text = ax.text(n1_pos[0], n1_pos[1]-0.55, '', fontsize=10, color='#fff', ha='center')

    def draw_self_loop(self, ax, pos, radius, side, color):
        """Draw a self-connection loop."""
        if side == 'left':
            start = (pos[0] - radius*0.7, pos[1] + radius*0.7)
            ax.annotate('', xy=(pos[0] - radius, pos[1]),
                       xytext=(pos[0] - radius*0.5, pos[1] + radius),
                       arrowprops=dict(arrowstyle='->', color=color,
                                      connectionstyle='arc3,rad=0.8', lw=2))
        else:
            ax.annotate('', xy=(pos[0] + radius, pos[1]),
                       xytext=(pos[0] + radius*0.5, pos[1] + radius),
                       arrowprops=dict(arrowstyle='->', color=color,
                                      connectionstyle='arc3,rad=-0.8', lw=2))

    def setup_controls(self):
        """Create parameter controls."""
        ctrl_left = 0.74
        ctrl_width = 0.24

        slider_h = 0.018
        spacing = 0.032
        start_y = 0.90

        self.sliders = {}

        # Define parameter groups
        params = [
            # Time constants
            ('tau0', 'τ₀', 0.1, 5.0, 1.0),
            ('tau1', 'τ₁', 0.1, 5.0, 1.0),
            # Biases
            ('bias0', 'θ₀', -5.0, 5.0, -2.75),
            ('bias1', 'θ₁', -5.0, 5.0, -1.75),
            # Self-weights
            ('w00', 'w₀₀ (N0→N0)', -5.0, 10.0, 4.5),
            ('w11', 'w₁₁ (N1→N1)', -5.0, 10.0, 4.5),
            # Cross-weights
            ('w01', 'w₀₁ (N1→N0)', -5.0, 5.0, 1.0),
            ('w10', 'w₁₀ (N0→N1)', -5.0, 5.0, -1.0),
            # Inputs
            ('i0', 'I₀ (Input to N0)', -5.0, 10.0, 0.0),
            ('i1', 'I₁ (Input to N1)', -5.0, 10.0, 0.0),
            # Step size
            ('dt', 'Δt', 0.001, 0.05, 0.01),
        ]

        for i, (key, label, vmin, vmax, vinit) in enumerate(params):
            y_pos = start_y - i * spacing
            ax = self.fig.add_axes([ctrl_left, y_pos, ctrl_width - 0.02, slider_h])
            ax.set_facecolor('#16213e')

            # Color code by type
            if 'tau' in key:
                color = '#9b59b6'
            elif 'bias' in key:
                color = '#f39c12'
            elif 'w0' in key and 'w00' not in key:
                color = '#2ecc71'
            elif 'w1' in key and 'w11' not in key:
                color = '#e74c3c'
            elif key == 'w00':
                color = '#3498db'
            elif key == 'w11':
                color = '#e74c3c'
            elif 'i' in key:
                color = '#1abc9c'
            else:
                color = '#95a5a6'

            slider = Slider(ax, label, vmin, vmax, valinit=vinit, color=color)
            slider.label.set_color('#ccc')
            slider.label.set_fontsize(9)
            slider.valtext.set_color('#fff')
            slider.valtext.set_fontsize(8)
            self.sliders[key] = slider
            slider.on_changed(self.on_slider_change)

        # Buttons
        btn_y = start_y - len(params) * spacing - 0.02
        btn_h = 0.035

        ax_start = self.fig.add_axes([ctrl_left, btn_y, 0.055, btn_h])
        self.btn_start = Button(ax_start, 'Start', color='#27ae60', hovercolor='#2ecc71')
        self.btn_start.label.set_color('white')
        self.btn_start.on_clicked(self.on_start)

        ax_stop = self.fig.add_axes([ctrl_left + 0.06, btn_y, 0.055, btn_h])
        self.btn_stop = Button(ax_stop, 'Stop', color='#c0392b', hovercolor='#e74c3c')
        self.btn_stop.label.set_color('white')
        self.btn_stop.on_clicked(self.on_stop)

        ax_reset = self.fig.add_axes([ctrl_left + 0.12, btn_y, 0.055, btn_h])
        self.btn_reset = Button(ax_reset, 'Reset', color='#8e44ad', hovercolor='#9b59b6')
        self.btn_reset.label.set_color('white')
        self.btn_reset.on_clicked(self.on_reset)

        ax_step = self.fig.add_axes([ctrl_left + 0.18, btn_y, 0.04, btn_h])
        self.btn_step = Button(ax_step, '→', color='#2980b9', hovercolor='#3498db')
        self.btn_step.label.set_color('white')
        self.btn_step.on_clicked(self.on_step)

        # Preset buttons
        preset_y = btn_y - 0.05
        ax_osc = self.fig.add_axes([ctrl_left, preset_y, 0.11, btn_h])
        self.btn_osc = Button(ax_osc, 'Oscillator', color='#16a085', hovercolor='#1abc9c')
        self.btn_osc.label.set_color('white')
        self.btn_osc.label.set_fontsize(9)
        self.btn_osc.on_clicked(self.preset_oscillator)

        ax_bistable = self.fig.add_axes([ctrl_left + 0.115, preset_y, 0.11, btn_h])
        self.btn_bistable = Button(ax_bistable, 'Bistable', color='#8e44ad', hovercolor='#9b59b6')
        self.btn_bistable.label.set_color('white')
        self.btn_bistable.label.set_fontsize(9)
        self.btn_bistable.on_clicked(self.preset_bistable)

        # Info text
        info_text = (
            "DUAL NEURON CTRNN\n"
            "═══════════════════\n\n"
            "Each neuron:\n"
            "τᵢ·dyᵢ/dt = -yᵢ + Σⱼwᵢⱼ·σⱼ + Iᵢ\n\n"
            "Weight Matrix:\n"
            "  w₀₀: N0 self-feedback\n"
            "  w₁₁: N1 self-feedback\n"
            "  w₀₁: N1 → N0\n"
            "  w₁₀: N0 → N1\n\n"
            "Key Insight:\n"
            "Asymmetric cross-weights\n"
            "(w₀₁ ≠ w₁₀) create\n"
            "oscillations!\n\n"
            "Try the presets to see\n"
            "different behaviors."
        )
        self.ax_info.text(0.05, 0.95, info_text, transform=self.ax_info.transAxes,
                         fontsize=9, family='monospace', color='#ccc',
                         verticalalignment='top')

    def on_slider_change(self, val):
        """Update parameters from sliders."""
        n = self.neuron
        n.taus[0] = self.sliders['tau0'].val
        n.taus[1] = self.sliders['tau1'].val
        n.biases[0] = self.sliders['bias0'].val
        n.biases[1] = self.sliders['bias1'].val
        n.weights[0, 0] = self.sliders['w00'].val
        n.weights[1, 1] = self.sliders['w11'].val
        n.weights[0, 1] = self.sliders['w01'].val
        n.weights[1, 0] = self.sliders['w10'].val
        n.inputs[0] = self.sliders['i0'].val
        n.inputs[1] = self.sliders['i1'].val
        n.dt = self.sliders['dt'].val

        self.update_network_display()

    def preset_oscillator(self, event):
        """Load oscillator preset."""
        presets = {
            'tau0': 1.0, 'tau1': 1.0,
            'bias0': -2.75, 'bias1': -1.75,
            'w00': 4.5, 'w11': 4.5,
            'w01': 1.0, 'w10': -1.0,  # Asymmetric!
            'i0': 0.0, 'i1': 0.0,
        }
        for key, val in presets.items():
            self.sliders[key].set_val(val)
        self.on_reset(None)

    def preset_bistable(self, event):
        """Load bistable (winner-take-all) preset."""
        presets = {
            'tau0': 1.0, 'tau1': 1.0,
            'bias0': 0.0, 'bias1': 0.0,
            'w00': 4.0, 'w11': 4.0,
            'w01': -3.0, 'w10': -3.0,  # Symmetric mutual inhibition
            'i0': 0.0, 'i1': 0.0,
        }
        for key, val in presets.items():
            self.sliders[key].set_val(val)
        self.on_reset(None)

    def on_start(self, event):
        self.running = True

    def on_stop(self, event):
        self.running = False

    def on_reset(self, event):
        self.time = 0.0
        self.neuron.reset()
        for key in self.history:
            self.history[key].clear()

    def on_step(self, event):
        self.do_step()
        self.update_plots()
        self.fig.canvas.draw_idle()

    def do_step(self):
        """Perform one simulation step."""
        traces = self.neuron.step()

        # Record history
        self.history['time'].append(self.time)
        self.history['y0'].append(self.neuron.states[0])
        self.history['y1'].append(self.neuron.states[1])
        self.history['o0'].append(self.neuron.outputs[0])
        self.history['o1'].append(self.neuron.outputs[1])

        self.time += self.neuron.dt

    def update_plots(self):
        """Update all plots."""
        h = self.history
        if len(h['time']) == 0:
            return

        times = list(h['time'])

        # Output time series
        self.line_o0.set_data(times, list(h['o0']))
        self.line_o1.set_data(times, list(h['o1']))
        self.ax_output.relim()
        self.ax_output.autoscale_view()

        # State time series
        self.line_y0.set_data(times, list(h['y0']))
        self.line_y1.set_data(times, list(h['y1']))
        self.ax_state.relim()
        self.ax_state.autoscale_view()

        # Phase portrait
        self.line_phase.set_data(list(h['y0']), list(h['y1']))
        if len(h['y0']) > 0:
            self.point_phase.set_data([h['y0'][-1]], [h['y1'][-1]])
        self.ax_phase.relim()
        self.ax_phase.autoscale_view()

        # Update network display
        self.update_network_display()

        # Update calculation text
        self.update_calc_text()

        # Update weight matrix display
        self.update_weight_matrix()

    def update_network_display(self):
        """Update the network diagram."""
        n = self.neuron

        # Update weight labels
        self.w00_text.set_text(f'w₀₀={n.weights[0,0]:.1f}')
        self.w11_text.set_text(f'w₁₁={n.weights[1,1]:.1f}')
        self.w01_text.set_text(f'w₀₁={n.weights[0,1]:.1f}')
        self.w10_text.set_text(f'w₁₀={n.weights[1,0]:.1f}')

        # Update output displays
        self.o0_text.set_text(f'o={n.outputs[0]:.3f}')
        self.o1_text.set_text(f'o={n.outputs[1]:.3f}')

        # Color neurons by output (brighter = higher)
        self.neuron0_circle.set_facecolor(plt.cm.Blues(0.3 + 0.7 * n.outputs[0]))
        self.neuron1_circle.set_facecolor(plt.cm.Reds(0.3 + 0.7 * n.outputs[1]))

    def update_weight_matrix(self):
        """Update weight matrix heatmap."""
        self.ax_weights.clear()
        self.ax_weights.set_title('Weight Matrix', color='#ccc')

        w = self.neuron.weights
        im = self.ax_weights.imshow(w, cmap='RdBu_r', vmin=-5, vmax=5)
        self.ax_weights.set_xticks([0, 1])
        self.ax_weights.set_yticks([0, 1])
        self.ax_weights.set_xticklabels(['From N0', 'From N1'], fontsize=8, color='#ccc')
        self.ax_weights.set_yticklabels(['To N0', 'To N1'], fontsize=8, color='#ccc')

        # Add text annotations
        for i in range(2):
            for j in range(2):
                self.ax_weights.text(j, i, f'{w[i,j]:.1f}', ha='center', va='center',
                                    color='white' if abs(w[i,j]) > 2 else 'black', fontsize=10)

    def update_calc_text(self):
        """Update calculation breakdown text."""
        traces = self.neuron.traces
        if not traces or not traces[0]:
            return

        for i, (trace, text_obj) in enumerate([(traces[0], self.calc0_text),
                                                (traces[1], self.calc1_text)]):
            other = 1 - i
            text = (
                f"y_prior    = {trace['y_prior']:>8.4f}\n"
                f"σ(y{i}+θ{i})   = {trace[f'sigma_{i}']:>8.4f}\n"
                f"σ(y{other}+θ{other})   = {trace[f'sigma_{other}']:>8.4f}\n"
                f"w{i}{i}·σ{i}    = {trace['from_self']:>8.4f}\n"
                f"w{i}{other}·σ{other}    = {trace['from_other']:>8.4f}\n"
                f"recurrent  = {trace['recurrent_total']:>8.4f}\n"
                f"I{i}         = {trace['external']:>8.4f}\n"
                f"-y{i}        = {trace['leak']:>8.4f}\n"
                f"net        = {trace['net_current']:>8.4f}\n"
                f"dy{i}/dt    = {trace['dy_dt']:>8.4f}\n"
                f"y_next     = {trace['y_next']:>8.4f}"
            )
            text_obj.set_text(text)

    def animate(self, frame):
        """Animation callback."""
        if self.running:
            for _ in range(5):  # Multiple steps per frame
                self.do_step()
            self.update_plots()
        return [self.line_o0, self.line_o1, self.line_y0, self.line_y1, self.line_phase]

    def run(self):
        """Start the interactive visualization."""
        self.update_weight_matrix()
        self.update_network_display()
        self.ani = FuncAnimation(self.fig, self.animate, interval=20, blit=False)
        plt.show()


# ============================================================================
# MAIN
# ============================================================================

if __name__ == '__main__':
    print("="*70)
    print("Dual Neuron CTRNN Laboratory")
    print("="*70)
    print("""
    Explore how two coupled CTRNN neurons interact!

    Key Concepts:
    - Self-weights (w₀₀, w₁₁): Control individual neuron dynamics
    - Cross-weights (w₀₁, w₁₀): Control inter-neuron coupling
    - ASYMMETRY in cross-weights creates OSCILLATION

    Presets:
    - Oscillator: Asymmetric coupling (w₀₁=+1, w₁₀=-1) → oscillation
    - Bistable: Symmetric mutual inhibition → winner-take-all memory

    Watch the phase portrait to see limit cycles and fixed points!
    """)

    lab = InteractiveDualNeuronLab()
    lab.run()
