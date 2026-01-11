"""
distributed.py - General distributed training utilities

Supports multiple launch methods:
- torchrun / torch.distributed.launch
- SLURM srun
- Manual multi-node setup
- Single GPU (no distributed)

The code auto-detects the environment and sets up accordingly.
"""

import os
import socket
import datetime
import torch
import torch.distributed as dist
from typing import Tuple, Optional


# =============================================================================
# Environment Detection and Setup
# =============================================================================

def _get_free_port() -> int:
    """Find a free port on localhost."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(('', 0))
        return s.getsockname()[1]


def _setup_env_from_slurm():
    """
    Map SLURM environment variables to PyTorch distributed format.
    
    SLURM sets:
        SLURM_PROCID: Global rank
        SLURM_LOCALID: Local rank within node
        SLURM_NTASKS: World size
        SLURM_NODELIST: List of nodes
        SLURM_JOB_ID: Job ID (used for unique port)
    
    PyTorch expects:
        RANK, LOCAL_RANK, WORLD_SIZE, MASTER_ADDR, MASTER_PORT
    """
    if "SLURM_PROCID" in os.environ:
        os.environ.setdefault("RANK", os.environ["SLURM_PROCID"])
    
    if "SLURM_LOCALID" in os.environ:
        os.environ.setdefault("LOCAL_RANK", os.environ["SLURM_LOCALID"])
    
    if "SLURM_NTASKS" in os.environ:
        os.environ.setdefault("WORLD_SIZE", os.environ["SLURM_NTASKS"])
    
    # Master address from nodelist
    if "MASTER_ADDR" not in os.environ and "SLURM_NODELIST" in os.environ:
        try:
            import subprocess
            result = subprocess.run(
                ["scontrol", "show", "hostnames", os.environ["SLURM_NODELIST"]],
                capture_output=True, text=True, timeout=10
            )
            first_node = result.stdout.strip().split('\n')[0]
            os.environ["MASTER_ADDR"] = first_node
        except Exception:
            os.environ["MASTER_ADDR"] = "localhost"
    
    # Unique port based on job ID
    if "MASTER_PORT" not in os.environ:
        job_id = int(os.environ.get("SLURM_JOB_ID", 0))
        os.environ["MASTER_PORT"] = str(29500 + (job_id % 1000))


def _setup_env_from_mpi():
    """
    Map OpenMPI environment variables to PyTorch distributed format.
    
    OpenMPI sets:
        OMPI_COMM_WORLD_RANK: Global rank
        OMPI_COMM_WORLD_LOCAL_RANK: Local rank
        OMPI_COMM_WORLD_SIZE: World size
    """
    if "OMPI_COMM_WORLD_RANK" in os.environ:
        os.environ.setdefault("RANK", os.environ["OMPI_COMM_WORLD_RANK"])
    
    if "OMPI_COMM_WORLD_LOCAL_RANK" in os.environ:
        os.environ.setdefault("LOCAL_RANK", os.environ["OMPI_COMM_WORLD_LOCAL_RANK"])
    
    if "OMPI_COMM_WORLD_SIZE" in os.environ:
        os.environ.setdefault("WORLD_SIZE", os.environ["OMPI_COMM_WORLD_SIZE"])


def _setup_env_from_pbs():
    """
    Map PBS/Torque environment variables to PyTorch distributed format.
    """
    if "PBS_NODENUM" in os.environ:
        # PBS doesn't directly provide rank, need to compute from node info
        pass  # Implementation depends on specific PBS setup


def setup_distributed_env():
    """
    Auto-detect and setup distributed environment variables.
    
    Checks for (in order):
    1. PyTorch variables already set (torchrun)
    2. SLURM srun (SLURM_PROCID is only set when using srun)
    3. OpenMPI variables
    4. Single GPU fallback
    """
    # Already set up (e.g., by torchrun)
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        return
    
    # Try SLURM - but only if actually using srun (not just sbatch)
    # SLURM_PROCID is only set when using srun, not when just running sbatch
    if "SLURM_PROCID" in os.environ:
        _setup_env_from_slurm()
        return
    
    # Try OpenMPI
    if "OMPI_COMM_WORLD_SIZE" in os.environ:
        _setup_env_from_mpi()
        return
    
    # Single GPU defaults
    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("LOCAL_RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "1")
    os.environ.setdefault("MASTER_ADDR", "localhost")
    os.environ.setdefault("MASTER_PORT", str(_get_free_port()))


# =============================================================================
# Distributed Initialization
# =============================================================================

def init_distributed(timeout_minutes: int = 60) -> Tuple[int, int, int, torch.device]:
    """
    Initialize distributed training.
    
    Returns:
        rank: Global rank
        local_rank: Rank within this node
        world_size: Total number of processes
        device: CUDA device for this process
    """
    # Setup environment variables
    setup_distributed_env()
    
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    
    # Set CUDA device before initializing distributed
    # This works with CUDA_VISIBLE_DEVICES remapping (e.g., SLURM random GPU assignment)
    if torch.cuda.is_available():
        num_gpus = torch.cuda.device_count()
        if local_rank >= num_gpus:
            raise RuntimeError(
                f"LOCAL_RANK={local_rank} but only {num_gpus} GPUs visible. "
                f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', 'not set')}"
            )
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cpu")
    
    # Initialize process group
    if world_size > 1 and not dist.is_initialized():
        # Ensure master address and port are set
        os.environ.setdefault("MASTER_ADDR", "localhost")
        os.environ.setdefault("MASTER_PORT", "29500")
        
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(
            backend=backend,
            timeout=datetime.timedelta(minutes=timeout_minutes),
            rank=rank,
            world_size=world_size,
        )
    
    # Print debug info
    if rank == 0:
        print("=" * 60)
        print("Distributed Setup")
        print("=" * 60)
        print(f"  Backend: {dist.get_backend() if dist.is_initialized() else 'none'}")
        print(f"  World size: {world_size}")
        print(f"  Rank: {rank}")
        print(f"  Local rank: {local_rank}")
        print(f"  Device: {device}")
        print(f"  CUDA_VISIBLE_DEVICES: {os.environ.get('CUDA_VISIBLE_DEVICES', 'not set')}")
        if torch.cuda.is_available():
            print(f"  GPU: {torch.cuda.get_device_name(device)}")
        print("=" * 60)
    
    return rank, local_rank, world_size, device


def cleanup_distributed():
    """Clean up distributed training."""
    if dist.is_initialized():
        dist.destroy_process_group()


# =============================================================================
# Helper Functions
# =============================================================================

def is_main_process() -> bool:
    """Check if this is the main process (rank 0)."""
    if dist.is_initialized():
        return dist.get_rank() == 0
    return True


def get_rank() -> int:
    """Get current process rank."""
    if dist.is_initialized():
        return dist.get_rank()
    return 0


def get_world_size() -> int:
    """Get total number of processes."""
    if dist.is_initialized():
        return dist.get_world_size()
    return 1


def barrier():
    """Synchronize all processes."""
    if dist.is_initialized():
        dist.barrier()


def print_main(msg: str):
    """Print only on main process."""
    if is_main_process():
        print(msg)


def print_rank(msg: str):
    """Print with rank prefix."""
    print(f"[Rank {get_rank()}] {msg}")
