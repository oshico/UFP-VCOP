import multiprocessing
import platform
import random
from concurrent.futures import ProcessPoolExecutor

import av
import cv2
import numpy as np
import torch
import torchvision
import transformers
import yaml


def load_config(path, overrides=()):
    """YAML config + `key=value` overrides (values parsed as YAML: k=1, epochs=2, ...)."""
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for item in overrides:
        key, value = item.split("=", 1)
        if key not in cfg:
            raise KeyError(f"Unknown config key: {key}")
        cfg[key] = yaml.safe_load(value)
    return cfg


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds CUDA/ROCm/XPU and the DataLoader worker seeds


def _one_thread():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)


def worker_pool(cfg):
    """Processes for CPU work (decoding, descriptors), one thread each.

    "spawn" and not "fork": forking after PyTorch has started its threads (or CUDA) deadlocks.
    """
    return ProcessPoolExecutor(cfg["num_workers"] or 1, initializer=_one_thread,
                               mp_context=multiprocessing.get_context("spawn"))


def env_info(device=None, amp_dtype=None, use_scaler=False):
    """Library versions + backend, device, precision and driver (see vcop.device.describe)."""
    from vcop.device import describe, select
    device = torch.device(device) if device is not None else select("auto")
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "transformers": transformers.__version__,
        "av": av.__version__,
        "opencv": cv2.__version__,
        **describe(device, amp_dtype, use_scaler),
    }
