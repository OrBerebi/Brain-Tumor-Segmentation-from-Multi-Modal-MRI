"""
MRI Course - Final Project (361.2.6501)
Brain Tumor Segmentation

Or Berebi      - 204327886
Yhonatan Gayer - 316389592

One place that decides what makes a run repeatable, so the answer cannot drift
between the stages that main.py launches.

Before this existed the seed was set three times in three files, each with its own
default of 0: they agreed by coincidence rather than by construction, and nothing
recorded which device produced a number.

Depends on numpy and the standard library only. torch is imported behind the same
guard models.py uses, because the classical baseline has to keep running on a
machine where torch is not installed - so importing this module must never be the
thing that requires it.
"""

import importlib.metadata
import os
import platform
import random
import sys

import numpy as np

try:
    import torch
    _TORCH_OK = True
except ImportError:                     # no torch: the GMM baseline still runs
    torch, _TORCH_OK = None, False

# Reported in summary.md so a number can be traced to what produced it.
_PACKAGES = ["numpy", "scipy", "scikit-learn", "pandas", "matplotlib", "torch"]

# Thread counts change the order BLAS reduces in, which is exactly the kind of
# thing that moves the baseline's third decimal. main.py pins them, but with
# setdefault - so an exported value wins, and we record what was actually in force.
_ENV_VARS = ["PYTHONHASHSEED", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
             "KMP_DUPLICATE_LIB_OK"]


def seed_everything(seed):
    """
    Seed every generator this project draws from. Returns the seed.

    torch.manual_seed already reaches the MPS and CUDA generators, so there is no
    separate call for those.
    """
    random.seed(seed)
    np.random.seed(seed)
    if _TORCH_OK:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    return seed


def make_deterministic(warn_only=True):
    """
    Ask torch to complain about non-deterministic kernels. A no-op without torch.

    This is a tripwire, not a fix, and the distinction matters. On the MPS backend
    the flag selects no algorithm and makes nothing deterministic - individual
    kernels simply report themselves, and the flag decides whether that raises.
    Our inference path is already stable without it: the same weights and input
    give byte-identical logits across separate processes.

    So it earns its place only as an alarm for the day someone adds an op that
    would silently make a result irreproducible. warn_only=True on purpose:
    scatter_add_ and index_put_(accumulate=True) DO raise on MPS, and a hard
    failure here would break a run that is currently correct.

    What it cannot do is make two devices agree. The same checkpoint on cpu and on
    mps differs in the last bits, which is why the device is recorded rather than
    assumed.
    """
    if not _TORCH_OK:
        return {}
    torch.use_deterministic_algorithms(True, warn_only=warn_only)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    return {"use_deterministic_algorithms": f"True (warn_only={warn_only})",
            "cudnn.deterministic": "True", "cudnn.benchmark": "False"}


def _version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def environment_report():
    """
    (label, value) pairs describing what a number here depends on.

    Deliberately carries nothing that varies between two runs on this machine - no
    clock, no hostname, no path. Two runs must produce byte-identical output files,
    and a timestamp in here would defeat exactly the check it exists to support.
    """
    python = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    rows = [("python", f"{python} on {platform.machine()} {platform.system()}")]
    rows += [(name, _version(name)) for name in _PACKAGES]
    rows += [(name, os.environ.get(name, "unset")) for name in _ENV_VARS]
    return rows
