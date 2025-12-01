"""
SIC-FA-ADMM: Sparse Inverse Conjugation through Fractional Anisotropy

Main ADMM implementation with multi-case support, GPU acceleration,
and KAGH-CALM integration.

See theoryReference-1-complete.md and theoryReference-2-complete.md.
"""

import numpy as np
from collections import deque
try:
    import cupy as cp
    CUPY_AVAILABLE = True
except ImportError:
    CUPY_AVAILABLE = False
    cp = np

import torch
import torch.nn.functional as F

from fractional_operators import frac_apply_inv, frac_apply_inv_diagonal
from gpu_utils import (
    soft_threshold, soft_threshold_gpu,
    cg_solve, cg_solve_gpu_codes,
    cg_solve_p_gpu, cg_solve_c_gpu_codes,
    coherence_driver_init, coherence_driver_cleanup
)
from kagh_networks import KAGHBlock
from calm_predictor import CALM


def SIC_FA_ADMM_MC(cases, rho=1.0, maxit=1000, tol=1e-6, use_gpu=False):
    """
    Multi-case SIC-FA-ADMM (CPU version).
    
    Parameters
    ----------
    cases : list of dict
        List of case dictionaries, each containing:
        - B: forward matrix (m x n)
        - M or M_diag: anisotropy operator
        - alpha: fractional exponent
        - T: target vector (m)
        - W: data weighting matrix (m x m)
        - lam: sparsity weight
        - S: optional sparsity transform (default: identity)
        - n, m: dimensions
    rho : float, optional
        ADMM penalty parameter (default: 1.0)
    maxit : int, optional
        Maximum iterations (default: 1000)
    tol : float, optional
        Convergence tolerance (default: 1e-6)
    use_gpu : bool, optional
        Whether to use GPU (default: False)
    
    Returns
    -------
    list of ndarray
        Reconstructed coefficient vectors c for each case
    """
    K = len(cases)
    
    # Initialize variables
    c = [np.zeros(cases[k]['n']) for k in range(K)]
    y = [np.zeros(cases[k]['m']) for k in range(K)]
    p = [np.zeros(cases[k]['n']) for k in range(K)]
    z = [np.zeros(cases[k]['n']) for k in range(K)]
    uy = [np.zeros(cases[k]['m']) for k in range(K)]
    up = [np.zeros(cases[k]['n']) for k in range(K)]
    uz = [np.zeros(cases[k]['n']) for k in range(K)]
    
    for it in range(maxit):
        # y-update (block parallel)
        for k in range(K):
            case = cases[k]
            rhs = (case['B'].T @ (case['W'].T @ (case['W'] @ case['T']))
                   + rho * (case['B'] @ p[k] - uy[k]))
            
            def mat_y(w):
                return case['B'].T @ (case['W'].T @ (case['W'] @ (case['B'] @ w))) + rho * w
            
            from scipy.sparse.linalg import cg
            y[k], _ = cg(mat_y, rhs, x0=y[k], tol=1e-7)
        
        # p-update (block parallel)
        for k in range(K):
            case = cases[k]
            rhs = case['B'].T @ (y[k] + uy[k]) + rho * (
                frac_apply_inv(case, c[k], case['alpha']) - up[k]
            )
            
            def mat_p(w):
                return case['B'].T @ (case['B'] @ w) + rho * w
            
            from scipy.sparse.linalg import cg
            p[k], _ = cg(mat_p, rhs, x0=p[k], tol=1e-7)
        
        # c-update (block parallel)
        for k in range(K):
            case = cases[k]
            Ainv_yu = frac_apply_inv(case, p[k] + up[k], case['alpha'])
            Szv = case.get('S', np.eye(case['n'])) @ (z[k] + uz[k])
            rhs = rho * (Ainv_yu + Szv)
            
            def mat_c(w):
                return w + frac_apply_inv(case, w, -2*case['alpha'])
            
            from scipy.sparse.linalg import cg
            c[k], _ = cg(mat_c, rhs, x0=c[k], tol=1e-7)
        
        # z-update (soft-threshold)
        for k in range(K):
            case = cases[k]
            Sc = case.get('S', np.eye(case['n'])) @ c[k]
            z[k] = soft_threshold(Sc - uz[k], case['lam']/rho)
        
        # dual updates
        for k in range(K):
            uy[k] = uy[k] + y[k] - cases[k]['B'] @ p[k]
            up[k] = up[k] + p[k] - frac_apply_inv(cases[k], c[k], cases[k]['alpha'])
            uz[k] = uz[k] + z[k] - cases[k].get('S', np.eye(cases[k]['n'])) @ c[k]
        
        # convergence check
        r_pri = np.sqrt(
            sum(np.linalg.norm(y[k] - cases[k]['B'] @ p[k])**2 for k in range(K)) +
            sum(np.linalg.norm(p[k] - frac_apply_inv(cases[k], c[k], cases[k]['alpha']))**2 
                for k in range(K)) +
            sum(np.linalg.norm(z[k] - cases[k].get('S', np.eye(cases[k]['n'])) @ c[k])**2 
                for k in range(K))
        )
        if r_pri < tol:
            break
    
    return c


def SIC_FA_ADMM_KAGH_CALM_GPU(cases, kagh_nets, calm_net,
                              rho0=1.0, maxit=500, train_mode=False):
    """
    Complete hybrid framework with GPU acceleration and CODES.
    
    Parameters
    ----------
    cases : list of dict
        Case dictionaries (with GPU arrays)
    kagh_nets : list of KAGHBlock
        KAGH networks (one per case)
    calm_net : CALM
        CALM predictor
    rho0 : float, optional
        Initial ADMM penalty (default: 1.0)
    maxit : int, optional
        Maximum iterations (default: 500)
    train_mode : bool, optional
        Whether to train networks (default: False)
    
    Returns
    -------
    list of ndarray
        Reconstructed coefficient vectors
    """
    if not CUPY_AVAILABLE:
        raise RuntimeError("CuPy required for GPU version")
    
    K = len(cases)
    history = [deque(maxlen=8) for _ in range(K)]  # for CALM
    
    # Initialize on GPU
    c_gpu = [cp.zeros(cases[k]['n']) for k in range(K)]
    p_gpu = [cp.zeros(cases[k]['n']) for k in range(K)]
    y_gpu = [cp.zeros(cases[k]['m']) for k in range(K)]
    z_gpu = [cp.zeros(cases[k]['n']) for k in range(K)]
    u_y_gpu = [cp.zeros(cases[k]['m']) for k in range(K)]
    u_p_gpu = [cp.zeros(cases[k]['n']) for k in range(K)]
    u_z_gpu = [cp.zeros(cases[k]['n']) for k in range(K)]
    
    # Initialize CODES driver
    coherence_driver_init()
    
    try:
        for it in range(maxit):
            # === 1. CALM warm-start prediction ===
            calm_inputs = []
            for k in range(K):
                if len(history[k]) > 0:
                    hist_k = np.stack(list(history[k]) + [c_gpu[k].get()])
                else:
                    hist_k = np.tile(c_gpu[k].get(), (8, 1))
                calm_inputs.append(hist_k)
            
            calm_batch = torch.tensor(np.stack(calm_inputs), dtype=torch.float32)
            with torch.no_grad():
                calm_pred = calm_net(calm_batch).numpy()  # shape (K, n_k)
            
            # === 2. Parallel block updates (GPU kernels with CODES) ===
            for k in range(K):
                case = cases[k]
                net = kagh_nets[k]
                c_pred = calm_pred[k]
                
                # ---- y-update with KAGH surrogate (GPU) ----
                def y_obj_gpu(y_vec):
                    y_t = torch.tensor(y_vec, requires_grad=True, device='cuda')
                    c_t = torch.tensor(c_gpu[k].get(), device='cuda')
                    
                    # KAGH forward (on GPU)
                    f_pred, _ = net(c_t, case['M_mv'], return_latent=True)
                    
                    # Data fidelity
                    W = torch.tensor(case['W'].get(), device='cuda')
                    T = torch.tensor(case['T'].get(), device='cuda')
                    loss_data = 0.5 * torch.sum((W @ (f_pred - T))**2)
                    
                    # ADMM penalty with CALM warm-start
                    loss_admm = (rho0/2) * torch.sum((y_t - torch.tensor(c_pred, device='cuda'))**2)
                    
                    return (loss_data + loss_admm).item()
                
                # CG solve on GPU with CODES gating
                y_gpu[k] = cg_solve_gpu_codes(y_obj_gpu, x0=y_gpu[k])
                
                # ---- p, c, z updates (GPU with warm-start) ----
                p_gpu[k] = cg_solve_p_gpu(case, y_gpu[k], c_gpu[k], 
                                          u_p_gpu[k], x0=cp.array(c_pred))
                
                # c-update with fractional operator (CODES-coherent)
                c_gpu[k] = cg_solve_c_gpu_codes(
                    case, net, p_gpu[k], z_gpu[k], 
                    u_p_gpu[k], u_z_gpu[k], x0=cp.array(c_pred)
                )
                
                # z-update (soft-threshold on GPU)
                Sc = case.get('S', cp.eye(case['n'])) @ c_gpu[k]
                z_gpu[k] = soft_threshold_gpu(Sc - u_z_gpu[k], case['lam']/rho0)
                
                if train_mode:
                    # Add KAGH-Boltzmann noise
                    temp = net.temp.item()
                    z_gpu[k] += cp.sqrt(temp) * cp.random.randn(*z_gpu[k].shape)
                
                # ---- dual updates ----
                u_y_gpu[k] += y_gpu[k] - case['B'] @ p_gpu[k]
                u_p_gpu[k] += p_gpu[k] - frac_apply_inv_diagonal(
                    case['M_diag'], c_gpu[k], case['alpha']
                )
                u_z_gpu[k] += z_gpu[k] - case.get('S', cp.eye(case['n'])) @ c_gpu[k]
                
                # ---- update history for CALM ----
                history[k].append(c_gpu[k].get().copy())
            
            # === 3. Optional: Train KAGH-CALM on residuals ===
            if train_mode and it % 10 == 0:
                train_kagh_calm_gpu(cases, kagh_nets, calm_net, 
                                   c_gpu, y_gpu, [case['T'] for case in cases])
            
            # === 4. Collect CODES metrics ===
            if it % 50 == 0:
                from gpu_utils import coherence_collect_metrics
                coherence_collect_metrics(cp.cuda.Stream.null)
    
    finally:
        coherence_driver_cleanup()
    
    return [c_gpu[k].get() for k in range(K)]


def train_kagh_calm_gpu(cases, kagh_nets, calm_net, c_curr, y_curr, T_list, lr=1e-3):
    """
    Train KAGH-CALM on GPU with physics-informed loss.
    
    Parameters
    ----------
    cases : list of dict
        Case dictionaries
    kagh_nets : list of KAGHBlock
        KAGH networks
    calm_net : CALM
        CALM predictor
    c_curr : list of cupy.ndarray
        Current coefficient vectors
    y_curr : list of cupy.ndarray
        Current y vectors
    T_list : list of cupy.ndarray
        Target vectors
    lr : float, optional
        Learning rate (default: 1e-3)
    """
    optimizer = torch.optim.Adam(
        list(calm_net.parameters()) +
        [p for net in kagh_nets for p in net.parameters()],
        lr=lr
    )
    
    for k in range(len(cases)):
        net = kagh_nets[k]
        case = cases[k]
        
        # Move to GPU
        c_t = torch.tensor(c_curr[k].get(), requires_grad=True, device='cuda')
        T_t = torch.tensor(case['T'].get(), device='cuda')
        y_t = torch.tensor(y_curr[k].get(), device='cuda')
        
        # KAGH forward
        y_pred, latent = net(c_t, case['M_mv'], return_latent=True)
        
        # Physics-informed loss
        loss_data = F.mse_loss(y_pred, T_t)  # Data fidelity
        loss_admm = F.mse_loss(y_pred, y_t)  # ADMM consistency
        loss_anisotropy = torch.norm(latent - c_t)  # Anisotropy preservation
        
        loss = loss_data + 0.5 * loss_admm + 0.1 * loss_anisotropy
        loss.backward()
    
    optimizer.step()
    optimizer.zero_grad()

