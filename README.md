"""
RC / RL Circuit Simulator
=========================
Simulates the charging and discharging behavior of RC and RL circuits.
Plots voltage and current over time using matplotlib.

Requirements:
    pip install matplotlib numpy

Run:
    python circuit_simulator.py
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec


# ──────────────────────────────────────────────
#  CIRCUIT MATH
# ──────────────────────────────────────────────

def rc_circuit(V0, R, C, t):
    """
    RC Circuit equations.

    Charging:
        V_capacitor(t) = V0 * (1 - e^(-t/RC))
        I(t)           = (V0/R) * e^(-t/RC)

    Args:
        V0  : Source voltage (Volts)
        R   : Resistance (Ohms)
        C   : Capacitance (Farads)
        t   : Time array (seconds)

    Returns:
        v_charge, i_charge, v_discharge, i_discharge
    """
    tau = R * C                              # Time constant τ = RC

    # Charging phase
    v_charge = V0 * (1 - np.exp(-t / tau))
    i_charge = (V0 / R) * np.exp(-t / tau)

    # Discharging phase (starts fully charged at V0)
    v_discharge = V0 * np.exp(-t / tau)
    i_discharge = -(V0 / R) * np.exp(-t / tau)

    return v_charge, i_charge, v_discharge, i_discharge, tau


def rl_circuit(V0, R, L, t):
    """
    RL Circuit equations.

    Current build-up:
        I(t) = (V0/R) * (1 - e^(-Rt/L))
        V_inductor(t) = V0 * e^(-Rt/L)

    Args:
        V0  : Source voltage (Volts)
        R   : Resistance (Ohms)
        L   : Inductance (Henrys)
        t   : Time array (seconds)

    Returns:
        v_inductor, i_buildup, v_decay, i_decay
    """
    tau = L / R                              # Time constant τ = L/R

    # Current build-up phase
    i_buildup  = (V0 / R) * (1 - np.exp(-t / tau))
    v_inductor = V0 * np.exp(-t / tau)

    # Current decay phase
    i_decay  = (V0 / R) * np.exp(-t / tau)
    v_decay  = -V0 * np.exp(-t / tau)

    return v_inductor, i_buildup, v_decay, i_decay, tau


# ──────────────────────────────────────────────
#  PLOTTING
# ──────────────────────────────────────────────

def plot_rc(V0, R, C):
    tau = R * C
    t   = np.linspace(0, 5 * tau, 500)      # Simulate for 5 time constants

    v_charge, i_charge, v_discharge, i_discharge, tau = rc_circuit(V0, R, C, t)

    fig = plt.figure(figsize=(12, 8))
    fig.suptitle(f"RC Circuit Simulator  |  R={R}Ω  C={C*1e6:.1f}µF  V={V0}V  τ={tau*1000:.2f}ms",
                 fontsize=13, fontweight='bold', y=0.98)

    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.45, wspace=0.35)

    # ── Charging voltage ──
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(t * 1000, v_charge, color='#2196F3', linewidth=2)
    ax1.axhline(V0, color='gray', linestyle='--', linewidth=0.8, label=f'V₀ = {V0}V')
    ax1.axvline(tau * 1000, color='orange', linestyle=':', linewidth=1.2, label=f'τ = {tau*1000:.2f}ms')
    ax1.set_title('Charging — Voltage across Capacitor')
    ax1.set_xlabel('Time (ms)')
    ax1.set_ylabel('Voltage (V)')
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(0, V0 * 1.15)

    # ── Charging current ──
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(t * 1000, i_charge * 1000, color='#E91E63', linewidth=2)
    ax2.axvline(tau * 1000, color='orange', linestyle=':', linewidth=1.2, label=f'τ = {tau*1000:.2f}ms')
    ax2.set_title('Charging — Current through Resistor')
    ax2.set_xlabel('Time (ms)')
    ax2.set_ylabel('Current (mA)')
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)

    # ── Discharging voltage ──
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.plot(t * 1000, v_discharge, color='#4CAF50', linewidth=2)
    ax3.axvline(tau * 1000, color='orange', linestyle=':', linewidth=1.2, label=f'τ = {tau*1000:.2f}ms')
    ax3.set_title('Discharging — Voltage across Capacitor')
    ax3.set_xlabel('Time (ms)')
    ax3.set_ylabel('Voltage (V)')
    ax3.legend(fontsize=8)
    ax3.grid(True, alpha=0.3)

    # ── Discharging current ──
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.plot(t * 1000, i_discharge * 1000, color='#FF5722', linewidth=2)
    ax4.axvline(tau * 1000, color='orange', linestyle=':', linewidth=1.2, label=f'τ = {tau*1000:.2f}ms')
    ax4.set_title('Discharging — Current through Resistor')
    ax4.set_xlabel('Time (ms)')
    ax4.set_ylabel('Current (mA)')
    ax4.legend(fontsize=8)
    ax4.grid(True, alpha=0.3)

    plt.show()


def plot_rl(V0, R, L):
    tau = L / R
    t   = np.linspace(0, 5 * tau, 500)

    v_inductor, i_buildup, v_decay, i_decay, tau = rl_circuit(V0, R, L, t)

    fig = plt.figure(figsize=(12, 8))
    fig.suptitle(f"RL Circuit Simulator  |  R={R}Ω  L={L*1000:.1f}mH  V={V0}V  τ={tau*1000:.2f}ms",
                 fontsize=13, fontweight='bold', y=0.98)

    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.45, wspace=0.35)

    # ── Current build-up ──
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(t * 1000, i_buildup * 1000, color='#2196F3', linewidth=2)
    ax1.axhline((V0/R)*1000, color='gray', linestyle='--', linewidth=0.8, label=f'I_max = {V0/R*1000:.1f}mA')
    ax1.axvline(tau * 1000, color='orange', linestyle=':', linewidth=1.2, label=f'τ = {tau*1000:.2f}ms')
    ax1.set_title('Current Build-up through Inductor')
    ax1.set_xlabel('Time (ms)')
    ax1.set_ylabel('Current (mA)')
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.3)

    # ── Voltage across inductor (build-up) ──
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(t * 1000, v_inductor, color='#E91E63', linewidth=2)
    ax2.axvline(tau * 1000, color='orange', linestyle=':', linewidth=1.2, label=f'τ = {tau*1000:.2f}ms')
    ax2.set_title('Voltage across Inductor (Build-up)')
    ax2.set_xlabel('Time (ms)')
    ax2.set_ylabel('Voltage (V)')
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)

    # ── Current decay ──
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.plot(t * 1000, i_decay * 1000, color='#4CAF50', linewidth=2)
    ax3.axvline(tau * 1000, color='orange', linestyle=':', linewidth=1.2, label=f'τ = {tau*1000:.2f}ms')
    ax3.set_title('Current Decay through Inductor')
    ax3.set_xlabel('Time (ms)')
    ax3.set_ylabel('Current (mA)')
    ax3.legend(fontsize=8)
    ax3.grid(True, alpha=0.3)

    # ── Voltage decay ──
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.plot(t * 1000, v_decay, color='#FF5722', linewidth=2)
    ax4.axvline(tau * 1000, color='orange', linestyle=':', linewidth=1.2, label=f'τ = {tau*1000:.2f}ms')
    ax4.set_title('Voltage across Inductor (Decay)')
    ax4.set_xlabel('Time (ms)')
    ax4.set_ylabel('Voltage (V)')
    ax4.legend(fontsize=8)
    ax4.grid(True, alpha=0.3)

    plt.show()


# ──────────────────────────────────────────────
#  USER INPUT
# ──────────────────────────────────────────────

def get_float(prompt, unit=""):
    """Helper to safely get a positive float from the user."""
    while True:
        try:
            val = float(input(prompt))
            if val <= 0:
                print("  ⚠  Please enter a value greater than 0.")
                continue
            return val
        except ValueError:
            print("  ⚠  Invalid input. Enter a number.")


def main():
    print("=" * 45)
    print("   RC / RL Circuit Simulator")
    print("   Built with Python & Matplotlib")
    print("=" * 45)

    while True:
        print("\nChoose circuit type:")
        print("  1 → RC Circuit (Resistor + Capacitor)")
        print("  2 → RL Circuit (Resistor + Inductor)")
        print("  q → Quit")

        choice = input("\nEnter choice: ").strip().lower()

        if choice == 'q':
            print("\nGoodbye! ✓")
            break

        elif choice == '1':
            print("\n── RC Circuit ──")
            V0 = get_float("  Source Voltage V0 (V)       : ")
            R  = get_float("  Resistance R (Ω)            : ")
            C  = get_float("  Capacitance C (µF)          : ") * 1e-6   # convert µF → F
            print(f"\n  Time constant τ = RC = {R * C * 1000:.4f} ms")
            print("  Generating plot...")
            plot_rc(V0, R, C)

        elif choice == '2':
            print("\n── RL Circuit ──")
            V0 = get_float("  Source Voltage V0 (V)       : ")
            R  = get_float("  Resistance R (Ω)            : ")
            L  = get_float("  Inductance L (mH)           : ") * 1e-3   # convert mH → H
            print(f"\n  Time constant τ = L/R = {(L / R) * 1000:.4f} ms")
            print("  Generating plot...")
            plot_rl(V0, R, L)

        else:
            print("  ⚠  Invalid choice. Enter 1, 2, or q.")


# ──────────────────────────────────────────────
#  ENTRY POINT
# ──────────────────────────────────────────────

if __name__ == "__main__":
    main()
