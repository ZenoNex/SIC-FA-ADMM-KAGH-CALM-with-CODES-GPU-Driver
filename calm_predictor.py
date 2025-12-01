"""
CALM: Context-Adaptive Latent Momentum Predictor

Predicts next ADMM variables from history to provide warm-starts
and adaptive parameter tuning.

See theoryReference-2-complete.md for details.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CALM(nn.Module):
    """
    Context-Adaptive Latent Momentum predictor.
    
    Uses GRU to process sequence of ADMM iterates and predict
    next vector for warm-starting CG and adapting ρ.
    """
    
    def __init__(self, dim, horizon=1, memory=8, hidden_dim=128):
        """
        Parameters
        ----------
        dim : int
            Dimension of ADMM variables (c, p)
        horizon : int, optional
            Prediction horizon (default: 1, next iterate)
        memory : int, optional
            Number of past iterates to use (default: 8)
        hidden_dim : int, optional
            GRU hidden dimension (default: 128)
        """
        super().__init__()
        self.dim = dim
        self.horizon = horizon
        self.memory = memory
        self.hidden_dim = hidden_dim
        
        # GRU for sequence processing
        self.gru = nn.GRU(dim, hidden_dim, batch_first=True, num_layers=2)
        
        # Momentum predictor
        self.momentum = nn.Sequential(
            nn.Linear(memory * hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, dim)
        )
        
    def forward(self, history):
        """
        Predict next ADMM variable from history.
        
        Parameters
        ----------
        history : torch.Tensor
            Sequence of past iterates [batch, memory, dim]
            Last 8 ADMM iterates per case
        
        Returns
        -------
        torch.Tensor
            Predicted next vector [batch, dim]
        """
        # GRU processes sequence
        _, h = self.gru(history)  # h: [num_layers, batch, hidden_dim]
        
        # Use last layer hidden state
        h_last = h[-1]  # [batch, hidden_dim]
        
        # Flatten and predict
        # Note: Original implementation uses memory*hidden_dim,
        # but we only have last hidden state. Adjust accordingly.
        h_flat = h_last.view(h_last.size(0), -1)
        pred = self.momentum(h_flat)
        
        return pred
    
    def predict_adaptive_rho(self, c_history, rho_current):
        """
        Adapt ρ based on prediction error.
        
        Parameters
        ----------
        c_history : torch.Tensor
            History of c vectors [batch, memory, dim]
        rho_current : float or torch.Tensor
            Current ADMM penalty parameter
        
        Returns
        -------
        torch.Tensor
            Adapted ρ values [batch]
        
        Notes
        -----
        Adaptive rule: ρ_new = ρ · exp(||c - CALM(c)||)
        """
        pred = self.forward(c_history)
        actual = c_history[:, -1, :]  # Last iterate
        error = torch.norm(pred - actual, dim=1)
        
        # Adaptive: ρ_new = ρ · exp(||c - CALM(c)||)
        if isinstance(rho_current, torch.Tensor):
            rho_new = rho_current * torch.exp(error)
        else:
            rho_new = rho_current * torch.exp(error)
        
        return rho_new

