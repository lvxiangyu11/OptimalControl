"""
Diff-Eq-SMC: Differentiable Equivalent Sliding Mode Control
可微分等效滑模控制 - 概念验证代码

This module provides a prototype implementation of the Diff-Eq-SMC algorithm,
which uses differentiable physics simulators to compute equivalent control
numerically instead of analytically.

Author: Research Implementation
Date: 2024
"""

import numpy as np
from typing import Callable, Tuple, Optional
from dataclasses import dataclass
from abc import ABC, abstractmethod


@dataclass
class DiffEqSMCParams:
    """Parameters for Diff-Eq-SMC controller."""
    
    # Sliding surface parameters
    lambda_gain: float = 1.0  # λ in s = ė + λe
    
    # Newton solver parameters
    max_newton_iters: int = 3
    newton_tol: float = 1e-6
    newton_fallback_step: float = 0.1  # Fallback step size when Jacobian is singular
    
    # Switching control parameters
    K_switch: float = 1.0  # Gain for switching control
    epsilon: float = 0.1   # Boundary layer thickness for sat()
    
    # Warm start
    use_warm_start: bool = True


class DifferentiableSimulator(ABC):
    """Abstract base class for differentiable physics simulators."""
    
    @abstractmethod
    def forward(self, x: np.ndarray, u: np.ndarray, dt: float) -> np.ndarray:
        """
        Compute forward dynamics: x_{k+1} = f(x_k, u_k)
        
        Args:
            x: Current state [position, velocity]
            u: Control input
            dt: Time step
            
        Returns:
            Next state x_{k+1}
        """
        pass
    
    @abstractmethod
    def jacobian_u(self, x: np.ndarray, u: np.ndarray, dt: float) -> np.ndarray:
        """
        Compute Jacobian of forward dynamics w.r.t. control input.
        
        Args:
            x: Current state
            u: Control input
            dt: Time step
            
        Returns:
            ∂f/∂u Jacobian matrix
        """
        pass


class SimplePendulumSimulator(DifferentiableSimulator):
    """
    Simple pendulum with differentiable dynamics.
    
    State: x = [θ, θ̇]
    Control: u = τ (torque)
    
    Dynamics: θ̈ = -g/l * sin(θ) - b*θ̇ + τ/(m*l²)
    """
    
    def __init__(self, m: float = 1.0, l: float = 1.0, b: float = 0.1, g: float = 9.81):
        self.m = m  # Mass
        self.l = l  # Length
        self.b = b  # Damping coefficient
        self.g = g  # Gravity
        self.I = m * l**2  # Moment of inertia
    
    def forward(self, x: np.ndarray, u: np.ndarray, dt: float) -> np.ndarray:
        """Forward dynamics using semi-implicit Euler."""
        theta, theta_dot = x[0], x[1]
        tau = float(u[0]) if isinstance(u, np.ndarray) else float(u)
        
        # Compute acceleration
        theta_ddot = (-self.g / self.l * np.sin(theta) 
                      - self.b * theta_dot 
                      + tau / self.I)
        
        # Semi-implicit Euler integration
        theta_dot_new = theta_dot + theta_ddot * dt
        theta_new = theta + theta_dot_new * dt
        
        return np.array([theta_new, theta_dot_new])
    
    def jacobian_u(self, x: np.ndarray, u: np.ndarray, dt: float) -> np.ndarray:
        """Jacobian ∂x_{k+1}/∂u analytically computed."""
        # ∂θ̈/∂τ = 1/(m*l²)
        d_acc_d_tau = 1.0 / self.I
        
        # ∂θ̇_{k+1}/∂τ = ∂θ̈/∂τ * dt
        d_vel_d_tau = d_acc_d_tau * dt
        
        # ∂θ_{k+1}/∂τ = ∂θ̇_{k+1}/∂τ * dt
        d_pos_d_tau = d_vel_d_tau * dt
        
        return np.array([[d_pos_d_tau], [d_vel_d_tau]])


class SlidingSurface:
    """Sliding surface definition: s = ė + λe"""
    
    def __init__(self, lambda_gain: float = 1.0):
        self.lambda_gain = lambda_gain
    
    def compute(self, x: np.ndarray, x_des: np.ndarray) -> float:
        """
        Compute sliding surface value.
        
        s = ė + λe = (θ̇ - θ̇_d) + λ(θ - θ_d)
        """
        e = x[0] - x_des[0]       # Position error
        e_dot = x[1] - x_des[1]   # Velocity error
        return e_dot + self.lambda_gain * e
    
    def gradient_x(self, x: np.ndarray, x_des: np.ndarray) -> np.ndarray:
        """Gradient of s w.r.t. state x: ∂s/∂x = [λ, 1]"""
        return np.array([self.lambda_gain, 1.0])


class DiffEqSMCController:
    """
    Differentiable Equivalent Sliding Mode Controller.
    
    Key innovation: Instead of computing τ_eq analytically, we solve
    numerically for τ such that s(f(x_k, τ)) = 0.
    
    This implicitly handles:
    - Contact forces
    - Model uncertainties
    - Nonlinear dynamics
    """
    
    def __init__(
        self, 
        simulator: DifferentiableSimulator,
        params: Optional[DiffEqSMCParams] = None,
        dt: float = 0.01
    ):
        self.sim = simulator
        self.params = params or DiffEqSMCParams()
        self.dt = dt
        self.sliding_surface = SlidingSurface(self.params.lambda_gain)
        
        # Warm start storage
        self._prev_tau_eq = 0.0
    
    def compute_equivalent_control(
        self, 
        x: np.ndarray, 
        x_des: np.ndarray
    ) -> Tuple[float, int]:
        """
        Numerically solve for equivalent control using Newton's method.
        
        Find τ_eq such that s(f(x, τ_eq)) = 0
        
        Returns:
            τ_eq: Equivalent control
            n_iters: Number of Newton iterations used
        """
        # Initialize with warm start or zero
        tau = self._prev_tau_eq if self.params.use_warm_start else 0.0
        
        for i in range(self.params.max_newton_iters):
            # Forward simulation
            x_next = self.sim.forward(x, np.array([tau]), self.dt)
            
            # Compute sliding surface at next state
            s = self.sliding_surface.compute(x_next, x_des)
            
            # Check convergence
            if abs(s) < self.params.newton_tol:
                break
            
            # Compute Jacobian: ∂s/∂τ = (∂s/∂x)(∂x/∂τ)
            # ds_dx is (2,), dx_dtau is (2,1), result ds_dtau is (1,)
            ds_dx = self.sliding_surface.gradient_x(x_next, x_des)  # shape: (2,)
            dx_dtau = self.sim.jacobian_u(x, np.array([tau]), self.dt)  # shape: (2, 1)
            ds_dtau = ds_dx @ dx_dtau  # Chain rule, result shape: (1,)
            
            # Newton update (with regularization for stability)
            ds_dtau_scalar = float(ds_dtau[0]) if ds_dtau.ndim > 0 else float(ds_dtau)
            if abs(ds_dtau_scalar) > 1e-10:
                tau = tau - s / ds_dtau_scalar
            else:
                # Fallback: configurable gradient step when Jacobian is near-singular
                tau = tau - self.params.newton_fallback_step * np.sign(s)
        
        # Store for warm start
        self._prev_tau_eq = tau
        
        return tau, i + 1
    
    def compute_switching_control(self, s: float) -> float:
        """
        Compute switching control with boundary layer (saturation).
        
        τ_sw = -K * sat(s/ε)
        
        This reduces chattering compared to sign() function.
        """
        K = self.params.K_switch
        eps = self.params.epsilon
        
        if abs(s) > eps:
            # Outside boundary layer: use sign
            return -K * np.sign(s)
        else:
            # Inside boundary layer: linear saturation
            return -K * (s / eps)
    
    def compute_control(
        self, 
        x: np.ndarray, 
        x_des: np.ndarray
    ) -> Tuple[float, dict]:
        """
        Compute total control: τ = τ_eq + τ_sw
        
        Args:
            x: Current state [position, velocity]
            x_des: Desired state
            
        Returns:
            tau: Total control input
            info: Debug information
        """
        # Step 1: Compute equivalent control numerically
        tau_eq, n_iters = self.compute_equivalent_control(x, x_des)
        
        # Step 2: Compute current sliding surface (for switching term)
        s = self.sliding_surface.compute(x, x_des)
        
        # Step 3: Compute switching control
        tau_sw = self.compute_switching_control(s)
        
        # Step 4: Total control
        tau = tau_eq + tau_sw
        
        info = {
            'tau_eq': tau_eq,
            'tau_sw': tau_sw,
            'sliding_surface': s,
            'newton_iters': n_iters
        }
        
        return tau, info


def simulate_pendulum_control():
    """
    Demo: Control a simple pendulum using Diff-Eq-SMC.
    
    Task: Swing-up from θ=0 to θ=π (inverted position)
    """
    # Create simulator and controller
    sim = SimplePendulumSimulator(m=1.0, l=1.0, b=0.1)
    params = DiffEqSMCParams(
        lambda_gain=2.0,
        K_switch=5.0,
        epsilon=0.1,
        max_newton_iters=3
    )
    controller = DiffEqSMCController(sim, params, dt=0.01)
    
    # Simulation parameters
    dt = 0.01
    T = 5.0
    n_steps = int(T / dt)
    
    # Initial and desired states
    x = np.array([0.1, 0.0])  # Start near bottom
    x_des = np.array([np.pi, 0.0])  # Target: inverted position
    
    # Storage for plotting
    history = {
        'time': [],
        'theta': [],
        'theta_dot': [],
        'tau': [],
        'tau_eq': [],
        'tau_sw': [],
        's': []
    }
    
    print("Diff-Eq-SMC Pendulum Control Simulation")
    print("=" * 50)
    print(f"Initial state: θ={x[0]:.2f}, θ̇={x[1]:.2f}")
    print(f"Target state:  θ={x_des[0]:.2f}, θ̇={x_des[1]:.2f}")
    print("=" * 50)
    
    for i in range(n_steps):
        t = i * dt
        
        # Compute control
        tau, info = controller.compute_control(x, x_des)
        
        # Store history
        history['time'].append(t)
        history['theta'].append(x[0])
        history['theta_dot'].append(x[1])
        history['tau'].append(tau)
        history['tau_eq'].append(info['tau_eq'])
        history['tau_sw'].append(info['tau_sw'])
        history['s'].append(info['sliding_surface'])
        
        # Apply control and simulate
        x = sim.forward(x, np.array([tau]), dt)
        
        # Print progress every second
        if i % 100 == 0:
            print(f"t={t:.1f}s: θ={x[0]:.3f}, θ̇={x[1]:.3f}, "
                  f"τ={tau:.2f} (τ_eq={info['tau_eq']:.2f}, τ_sw={info['tau_sw']:.2f}), "
                  f"s={info['sliding_surface']:.3f}")
    
    print("=" * 50)
    print(f"Final state: θ={x[0]:.3f}, θ̇={x[1]:.3f}")
    print(f"Final error: Δθ={x[0]-x_des[0]:.4f}, Δθ̇={x[1]-x_des[1]:.4f}")
    
    return history


def compare_with_traditional_smc():
    """
    Compare Diff-Eq-SMC with traditional SMC that uses analytical equivalent control.
    """
    print("\n" + "=" * 60)
    print("Comparison: Diff-Eq-SMC vs Traditional SMC")
    print("=" * 60)
    
    # Traditional SMC uses analytical τ_eq:
    # τ_eq = I*(θ̈_d - λ*ė) + b*θ̇ + m*g*l*sin(θ)
    
    # Diff-Eq-SMC uses numerical τ_eq from s(f(x,τ))=0
    
    # The key advantage appears when:
    # 1. Contact forces are present (not in this simple example)
    # 2. Model parameters are uncertain
    # 3. Dynamics are highly nonlinear or non-smooth
    
    print("\nKey Differences:")
    print("-" * 60)
    print("| Aspect           | Traditional SMC    | Diff-Eq-SMC       |")
    print("|------------------|-------------------|-------------------|")
    print("| τ_eq computation | Analytical formula | Numerical solve   |")
    print("| Model knowledge  | Explicit M,C,G    | Implicit via sim  |")
    print("| Contact handling | Treated as disturbance | Part of model  |")
    print("| Chattering       | Higher (large τ_sw)| Lower (small τ_sw)|")
    print("-" * 60)


if __name__ == "__main__":
    # Run simulation demo
    history = simulate_pendulum_control()
    
    # Print comparison
    compare_with_traditional_smc()
    
    print("\n✅ Diff-Eq-SMC prototype demonstration complete!")
    print("📊 For full validation, integrate with Isaac Gym, Brax, or Nimble")
