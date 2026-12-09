import random
import numpy as np
import torch

# Seed všech relevantních knihoven
def set_seed(seed):
    """Seed Python, NumPy, and PyTorch random number generators.

        Seed CPU and CUDA generators, enable deterministic cuDNN behavior,
        and disable cuDNN benchmarking.

        Args:
            seed (int): Random seed applied to the configured generators.

        Notes:
            These settings support reproducibility but do not guarantee identical
            results across different software versions, devices, or operations.
    """
    print(f"Set SEED: {seed}")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def make_worker_seed_fn(seed):
    """Create a DataLoader callback that seeds NumPy and Python per worker.

    Args:
        seed (int): Base seed to which each worker identifier is added.

    Returns:
        Callable[[int], None]: Worker initialization callback using
            seed + worker_id for NumPy and Python's random module.

    Notes:
        The callback does not explicitly seed PyTorch or MONAI transforms.
    """
    def seed_worker(worker_id):
        worker_seed = seed + worker_id
        np.random.seed(worker_seed)
        random.seed(worker_seed)
    return seed_worker

def get_generator(seed):
    """Create and seed a PyTorch random number generator.

    Args:
        seed (int): Seed assigned to the new generator.

    Returns:
        torch.Generator: Seeded generator suitable for DataLoader's generator
            argument.
    """
    g = torch.Generator()
    g.manual_seed(seed)
    return g

