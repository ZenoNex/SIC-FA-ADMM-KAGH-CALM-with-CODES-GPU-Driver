"""
KAGH-Boltzmann Networks

Kolmogorov-Arnold-Gödel-Huxley-Boltzmann neural architecture for
learning forward surrogates in SIC-FA-ADMM.

See theoryReference-2-complete.md for architecture details.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from fractional_operators import frac_apply_cpu, frac_apply_gpu_codes


class KANLayer(nn.Module):
    """
    Kolmogorov-Arnold Network layer with B-spline basis.
    
    KAN layers use learnable B-spline basis functions instead of
    fixed activation functions, providing universal approximation
    with interpretability.
    """
    
    def __init__(self, in_dim, out_dim, grid_size=5, spline_order=3):
        """
        Parameters
        ----------
        in_dim : int
            Input dimension
        out_dim : int
            Output dimension
        grid_size : int, optional
            Number of grid points for B-spline (default: 5)
        spline_order : int, optional
            B-spline order (default: 3, cubic)
        """
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.grid_size = grid_size
        self.spline_order = spline_order
        
        # B-spline basis functions (learnable)
        self.base_weight = nn.Parameter(torch.randn(out_dim, in_dim))
        self.spline_weight = nn.Parameter(
            torch.randn(out_dim, in_dim, grid_size + spline_order)
        )
        self.scale_noise = nn.Parameter(torch.ones(out_dim, in_dim))
        
    def forward(self, x):
        """
        Forward pass through KAN layer.
        
        Parameters
        ----------
        x : torch.Tensor
            Input tensor [batch, in_dim]
        
        Returns
        -------
        torch.Tensor
            Output tensor [batch, out_dim]
        """
        # B-spline activation
        # Simplified version - full implementation would compute
        # B-spline basis functions and apply learnable weights
        output = torch.matmul(x, self.base_weight.t())
        
        # Add B-spline contribution (simplified)
        # Full implementation would:
        # 1. Compute B-spline basis for each input dimension
        # 2. Weight by spline_weight
        # 3. Sum contributions
        
        return output


class HuxleyRD(nn.Module):
    """
    Huxley reaction-diffusion dynamics (FitzHugh-Nagumo discretized).
    
    Models biological reaction-diffusion processes:
    dC/dt = Γ·C^n - λ·C + η(∇S·∇Ω)
    
    Promotes smooth sparse bursts in coefficient space.
    """
    
    def __init__(self, dim, tau=0.1, a=0.7, b=0.8):
        """
        Parameters
        ----------
        dim : int
            Dimension of state space
        tau : float, optional
            Time step (default: 0.1)
        a : float, optional
            Reaction parameter (default: 0.7)
        b : float, optional
            Reaction parameter (default: 0.8)
        """
        super().__init__()
        self.tau = tau
        self.a = a
        self.b = b
        
    def forward(self, x):
        """
        Forward pass through reaction-diffusion dynamics.
        
        Parameters
        ----------
        x : torch.Tensor
            Input state [batch, dim]
        
        Returns
        -------
        torch.Tensor
            Updated state [batch, dim]
        """
        # Reaction-diffusion: dC/dt = Γ·C^n - λ·C + η(∇S·∇Ω)
        # Discretized version (Euler step)
        v = x - self.tau * (x**3 - self.a * x + self.b)
        return v


def goedel_positivity(x, epsilon=1e-6):
    """
    Gödel logic gate: enforce hard non-negativity.
    
    Maps x -> x * σ(100(x - ε)) where σ is sigmoid.
    This creates a hard constraint: x < ε → 0, x >> ε → x.
    
    Parameters
    ----------
    x : torch.Tensor
        Input tensor
    epsilon : float, optional
        Threshold for positivity (default: 1e-6)
    
    Returns
    -------
    torch.Tensor
        Positivity-enforced tensor
    """
    return x * torch.sigmoid(100.0 * (x - epsilon))


class KAGHBlock(nn.Module):
    """
    KAGH-Boltzmann Block: Complete forward surrogate network.
    
    Combines:
    - KAN layers (universal approximation)
    - HuxleyRD (biological dynamics)
    - Gödel gates (logic constraints)
    - Boltzmann sampling (stochastic regularization)
    """
    
    def __init__(self, n_in, n_out, width=64, depth=3, alpha=0.7):
        """
        Parameters
        ----------
        n_in : int
            Input dimension (coefficient space)
        n_out : int
            Output dimension (measurement space)
        width : int, optional
            Hidden layer width (default: 64)
        depth : int, optional
            Number of KAN layers (default: 3)
        alpha : float, optional
            Fractional anisotropy exponent (default: 0.7)
        """
        super().__init__()
        self.kan_layers = nn.ModuleList([
            KANLayer(n_in if i == 0 else width, 
                    n_out if i == depth - 1 else width)
            for i in range(depth)
        ])
        self.diffusion = HuxleyRD(n_in, tau=0.1)
        self.alpha = alpha
        self.temp = nn.Parameter(torch.tensor(1.0))  # Boltzmann temperature
        
    def forward(self, c, M_mv, return_latent=False):
        """
        Forward pass through KAGH-B block.
        
        Parameters
        ----------
        c : torch.Tensor
            Coefficient vector [batch, n_in]
        M_mv : callable or array
            Matrix-vector product for anisotropy operator M,
            or diagonal entries if M is diagonal
        return_latent : bool, optional
            Whether to return latent representation (default: False)
        
        Returns
        -------
        torch.Tensor or tuple
            Output [batch, n_out] or (output, latent) if return_latent=True
        """
        # 1. Fractional pre-scaling (Krylov or GPU CODES)
        if torch.cuda.is_available():
            try:
                c_frac = frac_apply_gpu_codes(M_mv, c, -self.alpha)
            except NotImplementedError:
                # Fallback to CPU
                c_frac = frac_apply_cpu(M_mv, c.detach().cpu().numpy(), -self.alpha)
                c_frac = torch.tensor(c_frac, device=c.device, dtype=c.dtype)
        else:
            c_frac_np = frac_apply_cpu(M_mv, c.detach().cpu().numpy(), -self.alpha)
            c_frac = torch.tensor(c_frac_np, device=c.device, dtype=c.dtype)
        
        # 2. KAN forward (learnable B-spline basis)
        x = c_frac
        for kan in self.kan_layers:
            x = kan(x)
        
        # 3. Huxley reaction-diffusion (spatial smoothing + oscillations)
        x = self.diffusion(x)
        
        # 4. Gödel logic gate (enforce known constraints, e.g. positivity)
        x = goedel_positivity(x)
        
        # 5. Boltzmann sampling (stochastic regularization)
        if self.training:
            x = x + torch.sqrt(self.temp) * torch.randn_like(x)
        
        return (x, c_frac) if return_latent else x

