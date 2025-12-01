"""
Example Usage of SIC-FA-ADMM-KAGH-CALM

See theoryReference-1-complete.md and theoryReference-2-complete.md
for detailed documentation.
"""

import numpy as np
try:
    import cupy as cp
    CUPY_AVAILABLE = True
except ImportError:
    CUPY_AVAILABLE = False
    cp = np

from kagh_networks import KAGHBlock
from calm_predictor import CALM
from sic_fa_admm import SIC_FA_ADMM_MC, SIC_FA_ADMM_KAGH_CALM_GPU
from gpu_utils import coherence_driver_init, coherence_driver_cleanup


def example_basic_cpu():
    """Basic CPU example from theoryReference-1-complete.md"""
    import numpy as np
    from scipy.sparse import diags
    from sic_fa_admm import SIC_FA_ADMM_MC
    
    cases = []
    for seed in range(3):
        np.random.seed(seed)
        n, m = 64, 128
        k = np.arange(n)
        Mdiag = (1.0 + k)**1.8
        alpha = 0.5 + 0.4*np.random.rand()
        B = np.vander(np.linspace(-1,1,m), N=n, increasing=True)
        c_true = np.zeros(n)
        c_true[np.random.choice(n,5,replace=False)] = np.random.randn(5)
        T = B @ ((Mdiag**(-alpha)) * c_true) + 1e-3*np.random.randn(m)
        
        cases.append({
            'B': B,
            'M_diag': Mdiag,
            'M_mv': lambda v, Md=Mdiag: Md*v,
            'alpha': alpha,
            'T': T,
            'W': np.eye(m),
            'lam': 5e-3,
            'S': np.eye(n),
            'n': n,
            'm': m
        })
    
    c_rec = SIC_FA_ADMM_MC(cases, rho=2.0, maxit=800)
    print(f"Reconstructed {len(c_rec)} cases")
    return c_rec


def example_gpu_with_kagh_calm():
    """GPU example with KAGH-CALM from theoryReference-2-complete.md"""
    if not CUPY_AVAILABLE:
        print("CuPy not available, skipping GPU example")
        return
    
    # Setup cases
    cases = []
    for seed in range(3):
        np.random.seed(seed)
        n, m = 64, 128
        k = np.arange(n)
        Mdiag = (1.0 + k)**1.8
        alpha = 0.5 + 0.4*np.random.rand()
        B = np.vander(np.linspace(-1,1,m), N=n, increasing=True)
        c_true = np.zeros(n)
        c_true[np.random.choice(n,5,replace=False)] = np.random.randn(5)
        T = B @ ((Mdiag**(-alpha)) * c_true) + 1e-3*np.random.randn(m)
        
        cases.append({
            'B': cp.array(B),
            'M_diag': cp.array(Mdiag),
            'M_mv': lambda v, Md=cp.array(Mdiag): Md*v,
            'alpha': alpha,
            'T': cp.array(T),
            'W': cp.eye(m),
            'lam': 5e-3,
            'S': cp.eye(n),
            'n': n,
            'm': m
        })
    
    # Initialize networks
    kagh_nets = [KAGHBlock(n, m, alpha=cases[k]['alpha']) for k in range(3)]
    calm_net = CALM(dim=max(c['n'] for c in cases))
    
    # Initialize CODES
    coherence_driver_init()
    
    try:
        # Run hybrid ADMM
        c_rec = SIC_FA_ADMM_KAGH_CALM_GPU(
            cases, kagh_nets, calm_net,
            rho0=2.0, maxit=300, train_mode=True
        )
        print(f"Reconstructed {len(c_rec)} cases on GPU")
    finally:
        coherence_driver_cleanup()
    
    return c_rec


if __name__ == '__main__':
    print("Running CPU example...")
    example_basic_cpu()
    
    print("\nRunning GPU example...")
    example_gpu_with_kagh_calm()

