"""
Fractional Operator Computation for SIC-FA-ADMM

This module provides functions for computing fractional powers of matrices:
M^alpha @ v using Krylov/Lanczos approximation.

See theoryReference-1-complete.md for mathematical details.
"""

import numpy as np
from scipy.sparse.linalg import aslinearoperator, LinearOperator
from collections import deque


def frac_apply(M_mv, v, alpha, lanczos_steps=40, eps=1e-12):
    """
    Compute M^alpha @ v using Lanczos approximation.
    
    Parameters
    ----------
    M_mv : callable
        Matrix-vector product function: w -> M @ w (or block-diagonal version)
    v : array_like
        Input vector
    alpha : float
        Real exponent (non-integer allowed)
    lanczos_steps : int, optional
        Number of Lanczos steps (default: 40)
    eps : float, optional
        Spectral floor to avoid zero eigenvalues (default: 1e-12)
    
    Returns
    -------
    array_like
        Approximation of M^alpha @ v
    
    Notes
    -----
    For large n, eigen-decomposition M=QΛQ^T is expensive.
    This uses Krylov/Lanczos approximation instead.
    
    Cost: k matvecs with M (typically k=20-80).
    
    If M is diagonal, use frac_apply_diagonal for better performance.
    
    See Also
    --------
    frac_apply_diagonal : Optimized version for diagonal matrices
    frac_apply_inv : Compute M^{-alpha} @ v
    """
    # Clamp spectrum away from zero
    def f(lam): 
        return np.maximum(lam, eps)**alpha
    
    # Convert to linear operator
    Mop = aslinearoperator(M_mv)
    
    # Build Lanczos basis V_k and tridiagonal T_k
    # Note: This is a simplified version. Full implementation would use
    # scipy.sparse.linalg.eigsh or a custom Lanczos routine
    T, V = lanczos(Mop, v, lanczos_steps)
    
    # Compute eigenvalues and eigenvectors of tridiagonal
    eigvals, eigvecs = np.linalg.eigh(T)
    
    # Apply function to eigenvalues and reconstruct
    return V @ (eigvecs @ (f(eigvals) * (eigvecs.T @ (V.T @ v))))


def frac_apply_diagonal(M_diag, v, alpha, eps=1e-12):
    """
    Compute M^alpha @ v for diagonal matrix M (optimized).
    
    Parameters
    ----------
    M_diag : array_like
        Diagonal entries of matrix M
    v : array_like
        Input vector
    alpha : float
        Real exponent
    eps : float, optional
        Spectral floor (default: 1e-12)
    
    Returns
    -------
    array_like
        M^alpha @ v = (M_diag^alpha) * v (element-wise)
    
    Notes
    -----
    For diagonal matrices, this is much faster than Lanczos.
    No Krylov needed - just element-wise power.
    """
    M_diag = np.asarray(M_diag)
    v = np.asarray(v)
    
    # Clamp spectrum away from zero
    M_diag_clamped = np.maximum(M_diag, eps)
    
    # Element-wise power
    M_alpha = M_diag_clamped ** alpha
    
    return M_alpha * v


def frac_apply_inv(M_mv, v, alpha, lanczos_steps=40, eps=1e-12):
    """
    Compute M^{-alpha} @ v using Lanczos approximation.
    
    Parameters
    ----------
    M_mv : callable
        Matrix-vector product function
    v : array_like
        Input vector
    alpha : float
        Real exponent
    lanczos_steps : int, optional
        Number of Lanczos steps (default: 40)
    eps : float, optional
        Spectral floor (default: 1e-12)
    
    Returns
    -------
    array_like
        Approximation of M^{-alpha} @ v
    """
    return frac_apply(M_mv, v, -alpha, lanczos_steps, eps)


def frac_apply_inv_diagonal(M_diag, v, alpha, eps=1e-12):
    """
    Compute M^{-alpha} @ v for diagonal matrix M.
    
    Parameters
    ----------
    M_diag : array_like
        Diagonal entries of matrix M
    v : array_like
        Input vector
    alpha : float
        Real exponent
    eps : float, optional
        Spectral floor (default: 1e-12)
    
    Returns
    -------
    array_like
        M^{-alpha} @ v
    """
    return frac_apply_diagonal(M_diag, v, -alpha, eps)


def lanczos(A, v, k):
    """
    Lanczos algorithm to build tridiagonal matrix T_k and basis V_k.
    
    Parameters
    ----------
    A : LinearOperator
        Matrix operator
    v : array_like
        Starting vector
    k : int
        Number of Lanczos steps
    
    Returns
    -------
    T : ndarray
        Tridiagonal matrix (k x k)
    V : ndarray
        Lanczos basis vectors (n x k)
    
    Notes
    -----
    This is a simplified implementation. For production use, consider
    using scipy.sparse.linalg.eigsh with which='LM' or a robust
    Lanczos implementation with reorthogonalization.
    """
    n = len(v)
    v = np.asarray(v)
    v = v / np.linalg.norm(v)  # Normalize
    
    V = np.zeros((n, k))
    alpha = np.zeros(k)
    beta = np.zeros(k-1)
    
    V[:, 0] = v
    w = A @ v
    alpha[0] = np.dot(w, v)
    w = w - alpha[0] * v
    
    for j in range(1, k):
        beta[j-1] = np.linalg.norm(w)
        if beta[j-1] < 1e-10:
            # Early termination
            break
        V[:, j] = w / beta[j-1]
        w = A @ V[:, j]
        alpha[j] = np.dot(w, V[:, j])
        w = w - alpha[j] * V[:, j] - beta[j-1] * V[:, j-1]
    
    # Build tridiagonal matrix
    T = np.diag(alpha[:j+1]) + np.diag(beta[:j], k=1) + np.diag(beta[:j], k=-1)
    
    return T, V[:, :j+1]


# GPU versions (placeholder - would interface with CODES driver)
def frac_apply_gpu_codes(M_mv, v, alpha):
    """
    GPU version with CODES coherence gating.
    
    This would interface with the CODES GPU driver to compute
    fractional operators with deterministic coherence enforcement.
    
    See codes_gpu_driver.c for CUDA implementation.
    """
    # Placeholder - would call CUDA kernel via ctypes or cupy
    raise NotImplementedError("GPU version requires CODES driver integration")


def frac_apply_cpu(M_mv, v, alpha):
    """CPU fallback version."""
    if hasattr(M_mv, '__len__') and not callable(M_mv):
        # Assume diagonal
        return frac_apply_diagonal(M_mv, v, alpha)
    else:
        return frac_apply(M_mv, v, alpha)

