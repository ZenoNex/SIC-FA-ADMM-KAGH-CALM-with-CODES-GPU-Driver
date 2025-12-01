"""
GPU Utility Functions for SIC-FA-ADMM

Helper functions for GPU-accelerated operations including:
- Soft thresholding
- Conjugate gradient solvers
- CODES driver integration

See theoryReference-1-complete.md and theoryReference-2-complete.md.
"""

import numpy as np
try:
    import cupy as cp
    CUPY_AVAILABLE = True
except ImportError:
    CUPY_AVAILABLE = False
    cp = np

# CODES driver integration (would be via ctypes or Cython)
try:
    # Placeholder for CODES driver bindings
    # In real implementation, this would import from compiled C library
    from codes_gpu_driver import (
        coherence_driver_init,
        coherence_driver_cleanup,
        compute_pas_h_warp
    )
    CODES_AVAILABLE = True
except ImportError:
    CODES_AVAILABLE = False
    # Placeholder functions
    def coherence_driver_init():
        pass
    def coherence_driver_cleanup():
        pass
    def compute_pas_h_warp(*args, **kwargs):
        return 1.0  # Default coherent


def soft_threshold(x, tau):
    """
    Soft thresholding operator (proximal operator for L1 norm).
    
    Parameters
    ----------
    x : array_like
        Input vector
    tau : float
        Threshold parameter
    
    Returns
    -------
    array_like
        Soft-thresholded vector: sign(x) * max(|x| - tau, 0)
    """
    x = np.asarray(x)
    return np.sign(x) * np.maximum(np.abs(x) - tau, 0.0)


def soft_threshold_gpu(x, tau):
    """
    GPU version of soft thresholding.
    
    Parameters
    ----------
    x : cupy.ndarray
        Input vector on GPU
    tau : float
        Threshold parameter
    
    Returns
    -------
    cupy.ndarray
        Soft-thresholded vector on GPU
    """
    if not CUPY_AVAILABLE:
        return soft_threshold(cp.asnumpy(x), tau)
    
    return cp.sign(x) * cp.maximum(cp.abs(x) - tau, 0.0)


def cg_solve(A_func, b, x0=None, tol=1e-7, maxiter=200):
    """
    Conjugate gradient solver for SPD systems.
    
    Solves Ax = b where A is symmetric positive definite.
    
    Parameters
    ----------
    A_func : callable
        Function that computes A @ x
    b : array_like
        Right-hand side vector
    x0 : array_like, optional
        Initial guess (default: zeros)
    tol : float, optional
        Convergence tolerance (default: 1e-7)
    maxiter : int, optional
        Maximum iterations (default: 200)
    
    Returns
    -------
    x : ndarray
        Solution vector
    info : dict
        Convergence information
    """
    b = np.asarray(b)
    if x0 is None:
        x = np.zeros_like(b)
    else:
        x = np.asarray(x0).copy()
    
    r = b - A_func(x)
    p = r.copy()
    rsold = np.dot(r, r)
    
    for i in range(maxiter):
        Ap = A_func(p)
        alpha = rsold / np.dot(p, Ap)
        x = x + alpha * p
        r = r - alpha * Ap
        rsnew = np.dot(r, r)
        
        if np.sqrt(rsnew) < tol:
            break
        
        p = r + (rsnew / rsold) * p
        rsold = rsnew
    
    info = {'iterations': i + 1, 'residual': np.sqrt(rsnew)}
    return x, info


def cg_solve_gpu_codes(A_func, b, x0=None, tol=1e-7, maxiter=200):
    """
    GPU CG solver with CODES coherence gating.
    
    Parameters
    ----------
    A_func : callable
        Function that computes A @ x (on GPU)
    b : cupy.ndarray
        Right-hand side vector on GPU
    x0 : cupy.ndarray, optional
        Initial guess on GPU
    tol : float, optional
        Convergence tolerance
    maxiter : int, optional
        Maximum iterations
    
    Returns
    -------
    cupy.ndarray
        Solution vector on GPU
    """
    if not CUPY_AVAILABLE:
        # Fallback to CPU
        return cg_solve(A_func, cp.asnumpy(b), 
                       cp.asnumpy(x0) if x0 is not None else None,
                       tol, maxiter)
    
    if x0 is None:
        x = cp.zeros_like(b)
    else:
        x = x0.copy()
    
    r = b - A_func(x)
    p = r.copy()
    rsold = cp.dot(r, r)
    
    for i in range(maxiter):
        # CODES coherence check (if available)
        if CODES_AVAILABLE:
            # Check PAS_h before computing Ap
            # (This would be done in CUDA kernel)
            pass
        
        Ap = A_func(p)
        alpha = rsold / cp.dot(p, Ap)
        x = x + alpha * p
        r = r - alpha * Ap
        rsnew = cp.dot(r, r)
        
        if cp.sqrt(rsnew) < tol:
            break
        
        p = r + (rsnew / rsold) * p
        rsold = rsnew
    
    return x


def cg_solve_p_gpu(case, y, c, u_p, x0=None, tol=1e-7):
    """
    CG solve for p-update in ADMM.
    
    Solves: (B^T B + ρI) p = B^T (y + u_y) + ρ(A_α^{-1} c - u_p)
    
    Parameters
    ----------
    case : dict
        Case dictionary with B, alpha, etc.
    y : cupy.ndarray
        Current y vector
    c : cupy.ndarray
        Current c vector
    u_p : cupy.ndarray
        Dual variable u_p
    x0 : cupy.ndarray, optional
        Initial guess (CALM prediction)
    tol : float, optional
        CG tolerance
    
    Returns
    -------
    cupy.ndarray
        Updated p vector
    """
    from fractional_operators import frac_apply_inv_diagonal
    
    B = case['B']
    alpha = case['alpha']
    rho = case.get('rho', 1.0)
    
    # Right-hand side
    rhs = B.T @ (y + case.get('u_y', cp.zeros_like(y)))
    if 'M_diag' in case:
        Ainv_c = frac_apply_inv_diagonal(case['M_diag'], c, alpha)
        rhs += rho * (Ainv_c - u_p)
    
    # Matrix-vector product function
    def matvec_p(p):
        return B.T @ (B @ p) + rho * p
    
    return cg_solve_gpu_codes(matvec_p, rhs, x0, tol)


def cg_solve_c_gpu_codes(case, net, p, z, u_p, u_z, x0=None, tol=1e-7):
    """
    CG solve for c-update in ADMM with CODES coherence.
    
    Solves: (A_α^{-2} + I) c = A_α^{-1}(p + u_p) + (z + u_z)
    
    Parameters
    ----------
    case : dict
        Case dictionary
    net : KAGHBlock
        KAGH network (for latent preconditioner)
    p : cupy.ndarray
        Current p vector
    z : cupy.ndarray
        Current z vector
    u_p : cupy.ndarray
        Dual variable
    u_z : cupy.ndarray
        Dual variable
    x0 : cupy.ndarray, optional
        Initial guess (CALM prediction)
    tol : float, optional
        CG tolerance
    
    Returns
    -------
    cupy.ndarray
        Updated c vector
    """
    from fractional_operators import frac_apply_inv_diagonal, frac_apply_diagonal
    
    alpha = case['alpha']
    rho = case.get('rho', 1.0)
    
    # Right-hand side
    if 'M_diag' in case:
        Ainv_pu = frac_apply_inv_diagonal(case['M_diag'], p + u_p, alpha)
    else:
        # Would use general frac_apply
        raise NotImplementedError("Non-diagonal M not yet supported in GPU CG")
    
    Szv = case.get('S', cp.eye(case['n'])) @ (z + u_z)
    rhs = rho * (Ainv_pu + Szv)
    
    # Matrix-vector product function
    def matvec_c(c):
        if 'M_diag' in case:
            Ainv2_c = frac_apply_diagonal(case['M_diag'], c, -2*alpha)
        else:
            raise NotImplementedError
        return c + Ainv2_c
    
    return cg_solve_gpu_codes(matvec_c, rhs, x0, tol)

