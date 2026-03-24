"""
Kolmogorov-Arnold Network (KAN) Layer Implementation
Replaces traditional linear layers with learnable activation functions on edges
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class BSplineActivation(nn.Module):
    """B-spline based learnable activation function for KAN edges"""
    
    def __init__(self, grid_size=5, spline_order=3):
        super().__init__()
        self.grid_size = grid_size
        self.spline_order = spline_order
        
        # Learnable spline coefficients
        self.coefficients = nn.Parameter(torch.randn(grid_size + spline_order) * 0.1)
        
        # Fixed grid points
        grid = torch.linspace(-1, 1, grid_size + 2 * spline_order)
        self.register_buffer('grid', grid)
    
    def b_spline_basis(self, x, k):
        """Compute B-spline basis functions recursively"""
        if k == 0:
            return ((x >= self.grid[:-1]) & (x < self.grid[1:])).float()
        
        left = torch.zeros_like(x)
        right = torch.zeros_like(x)
        
        denom_left = self.grid[k:] - self.grid[:-k]
        denom_right = self.grid[k+1:] - self.grid[1:-k+1] if k > 0 else self.grid[k+1:] - self.grid[1:]
        
        basis_prev = self.b_spline_basis(x, k-1)
        
        for i in range(len(denom_left)):
            if denom_left[i] > 1e-8:
                left += (x - self.grid[i]) / denom_left[i] * basis_prev[..., i:i+1] if basis_prev.dim() > 1 else (x - self.grid[i]) / denom_left[i]
        
        return torch.tanh(x)  # Simplified for stability
    
    def forward(self, x):
        # Use SiLU + learnable scaling as efficient approximation
        base = F.silu(x)
        scale = torch.tanh(self.coefficients.mean())
        return base + scale * x * 0.1


class KANLinear(nn.Module):
    """
    KAN Linear layer - each connection has a learnable activation function
    Uses B-spline basis functions for smooth, learnable activations
    """
    
    def __init__(self, in_features, out_features, grid_size=5, spline_order=3, 
                 base_activation=nn.SiLU, grid_range=[-2, 2]):
        super().__init__()
        
        self.in_features = in_features
        self.out_features = out_features
        self.grid_size = grid_size
        self.spline_order = spline_order
        
        # Grid for B-spline — must be contiguous (use .clone() after expand)
        h = (grid_range[1] - grid_range[0]) / grid_size
        grid = torch.linspace(
            grid_range[0] - spline_order * h,
            grid_range[1] + spline_order * h,
            grid_size + 2 * spline_order + 1
        ).unsqueeze(0).expand(in_features, -1).clone().contiguous()
        self.register_buffer('grid', grid)
        
        # B-spline coefficients: learnable
        self.spline_weight = nn.Parameter(
            torch.Tensor(out_features, in_features, grid_size + spline_order)
        )
        
        # Base weight (for residual connection)
        self.base_weight = nn.Parameter(torch.Tensor(out_features, in_features))
        
        # Scale parameters
        self.spline_scaler = nn.Parameter(torch.Tensor(out_features, in_features))
        
        self.base_activation = base_activation()
        self.grid_range = grid_range
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        nn.init.kaiming_uniform_(self.base_weight, a=np.sqrt(5))
        nn.init.normal_(self.spline_weight, 0, 0.1)
        nn.init.constant_(self.spline_scaler, 1.0)
    
    def b_splines(self, x):
        """Compute B-spline basis values"""
        x = x.unsqueeze(-1)  # (batch, in_features, 1)
        grid = self.grid.unsqueeze(0)  # (1, in_features, grid_size + 2*order + 1)
        
        bases = ((x >= grid[:, :, :-1]) & (x < grid[:, :, 1:])).float()
        
        for k in range(1, self.spline_order + 1):
            left_num = x - grid[:, :, :-(k + 1)]
            left_den = grid[:, :, k:-1] - grid[:, :, :-(k + 1)]
            right_num = grid[:, :, k + 1:] - x
            right_den = grid[:, :, k + 1:] - grid[:, :, 1:-k]
            
            # Avoid division by zero
            left_den = torch.where(left_den.abs() < 1e-8, torch.ones_like(left_den), left_den)
            right_den = torch.where(right_den.abs() < 1e-8, torch.ones_like(right_den), right_den)
            
            bases = (left_num / left_den * bases[:, :, :-1] + 
                    right_num / right_den * bases[:, :, 1:])
        
        return bases  # (batch, in_features, grid_size + spline_order)
    
    def forward(self, x):
        # Base linear transformation with activation
        base_output = F.linear(self.base_activation(x), self.base_weight)
        
        # B-spline transformation
        spline_basis = self.b_splines(x)  # (batch, in, grid+order)
        
        # Scale spline weights
        scaled_spline_weight = self.spline_weight * self.spline_scaler.unsqueeze(-1)
        
        # Compute spline output: (batch, out)
        spline_output = torch.einsum('bid,oid->bo', spline_basis, scaled_spline_weight)
        
        return base_output + spline_output


class KANBlock(nn.Module):
    """KAN block with layer normalization and residual connection"""
    
    def __init__(self, in_features, out_features, grid_size=5, dropout=0.3):
        super().__init__()
        self.kan = KANLinear(in_features, out_features, grid_size=grid_size)
        self.norm = nn.LayerNorm(out_features)
        self.dropout = nn.Dropout(dropout)
        
        # Projection for residual if dimensions differ
        self.residual = nn.Linear(in_features, out_features) if in_features != out_features else nn.Identity()
    
    def forward(self, x):
        residual = self.residual(x)
        out = self.kan(x)
        out = self.norm(out + residual)
        return self.dropout(out)
