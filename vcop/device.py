"""Device handling for every script: which device, which precision, and backend-neutral helpers.

PyTorch exposes AMD GPUs (ROCm/HIP builds) through the same `cuda` device type as NVIDIA GPUs,
so the device type alone does not say which hardware ran. `backend()` records the real one:
CUDA (NVIDIA), ROCm (AMD), XPU (Intel Arc / Core Ultra) or CPU.

Config key `device` (override with `--set device=...`):
    auto   first available of CUDA/ROCm, then XPU, then CPU
    cuda   NVIDIA GPU, error if not available
    rocm   AMD GPU (needs a ROCm build of PyTorch), error if not available
    xpu    Intel GPU, error if not available
    cpu    always available
An index can be added (cuda:1, xpu:0).
"""
import platform
import re
import subprocess
from pathlib import Path

import torch

CHOICES = ("auto", "cuda", "rocm", "xpu", "cpu")


def _xpu_available():
    return hasattr(torch, "xpu") and torch.xpu.is_available()


def _is_rocm():
    return getattr(torch.version, "hip", None) is not None


def _build():
    """Which accelerator this PyTorch build was made for (not whether a GPU is present)."""
    if _is_rocm():
        return "ROCm"
    if torch.version.cuda:
        return "CUDA"
    if getattr(torch.version, "xpu", None):
        return "XPU"
    return "CPU-only"


def select(requested="auto"):
    """torch.device for the `device` config value; raises if a requested GPU is not usable."""
    requested = str(requested or "auto").lower()
    kind, _, index = requested.partition(":")
    if kind not in CHOICES:
        raise ValueError(f"device={requested!r}: expected one of {', '.join(CHOICES)} (optionally :N)")
    suffix = f":{index}" if index else ""
    if kind == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("xpu") if _xpu_available() else torch.device("cpu")
    if kind == "cpu":
        return torch.device("cpu")
    hint = (f"This PyTorch is a {_build()} build ({torch.__version__}). Install the matching one "
            f"(uv sync --extra {kind}) and run `python check_env.py`, or use --set device=auto.")
    if kind == "xpu":
        if not _xpu_available():
            raise RuntimeError(f"device=xpu requested but no Intel GPU is available. {hint}")
        return torch.device("xpu" + suffix)
    # cuda and rocm both appear as torch 'cuda'; tell them apart so a request is never misread
    if kind == "cuda" and _is_rocm():
        raise RuntimeError(f"device=cuda requested but this is a ROCm (AMD) build; use device=rocm. {hint}")
    if kind == "rocm" and not _is_rocm():
        raise RuntimeError(f"device=rocm requested but this is not a ROCm build. {hint}")
    if not torch.cuda.is_available():
        raise RuntimeError(f"device={kind} requested but no {'AMD' if kind == 'rocm' else 'NVIDIA'} "
                           f"GPU is available to PyTorch. {hint}")
    return torch.device("cuda" + suffix)


def backend(device):
    if device.type == "cuda":
        return "ROCm" if _is_rocm() else "CUDA"
    return {"xpu": "XPU", "cpu": "CPU"}.get(device.type, device.type.upper())


def _accel(device):
    """torch.cuda / torch.xpu for GPU devices, None for CPU."""
    return {"cuda": torch.cuda, "xpu": getattr(torch, "xpu", None)}.get(device.type)


def amp_setup(device):
    """(autocast dtype, use GradScaler).

    NVIDIA: bf16 on compute capability >= 8 (Ampere+: A100, L4, RTX 30xx), fp16 + loss scaling
    below (T4, GTX 16xx, RTX 20xx). Same rule as before, so Colab runs are unchanged; it is not
    `is_bf16_supported()`, which also returns True on a T4 through emulation.
    AMD / Intel: the compute capability means nothing there, so ask the backend whether bf16 is
    supported natively. CPU: fp32, no autocast.
    """
    b = backend(device)
    if b == "CUDA":
        return (torch.bfloat16, False) if torch.cuda.get_device_capability(device)[0] >= 8 \
            else (torch.float16, True)
    if b in ("ROCm", "XPU"):
        mod = _accel(device)
        try:
            bf16 = mod.is_bf16_supported(including_emulation=False)
        except TypeError:  # older signature without the argument
            bf16 = mod.is_bf16_supported()
        return (torch.bfloat16, False) if bf16 else (torch.float16, True)
    return torch.float32, False


def precision(amp_dtype, use_scaler):
    return {torch.bfloat16: "bf16", torch.float16: "fp16"}.get(amp_dtype, "fp32") + \
        ("+GradScaler" if use_scaler else "")


def autocast(device, amp_dtype):
    return torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype != torch.float32)


def grad_scaler(device, enabled):
    return torch.amp.GradScaler(device.type, enabled=enabled)


def pin_memory(device):
    return device.type in ("cuda", "xpu")


def synchronize(device):
    if (mod := _accel(device)) is not None:
        mod.synchronize(device)


def empty_cache(device):
    if (mod := _accel(device)) is not None:
        mod.empty_cache()


def reset_peak_memory(device):
    if (mod := _accel(device)) is not None:
        mod.reset_peak_memory_stats(device)


def peak_memory_gb(device):
    """Peak memory allocated by PyTorch tensors since the last reset; None on CPU."""
    mod = _accel(device)
    return None if mod is None else round(mod.max_memory_allocated(device) / 2**30, 2)


def cpu_name():
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine() or "cpu"


def device_name(device):
    if (mod := _accel(device)) is not None:
        return mod.get_device_name(device)
    return cpu_name()


def _nvidia_driver():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=10)
        return out.stdout.strip().splitlines()[0] if out.returncode == 0 and out.stdout.strip() else None
    except (OSError, subprocess.SubprocessError):
        return None


def versions(device):
    """Accelerator library and driver versions (only those that apply to this backend)."""
    b, info = backend(device), {}
    if b == "CUDA":
        info["cuda"] = torch.version.cuda
        info["cudnn"] = torch.backends.cudnn.version()
        info["compute_capability"] = ".".join(map(str, torch.cuda.get_device_capability(device)))
        info["driver"] = _nvidia_driver()
    elif b == "ROCm":
        info["hip"] = torch.version.hip
        info["gcn_arch"] = getattr(torch.cuda.get_device_properties(device), "gcnArchName", None)
        info["kernel"] = platform.release()  # amdgpu ships with the Linux kernel
    elif b == "XPU":
        info["xpu"] = getattr(torch.version, "xpu", None)
        props = torch.xpu.get_device_properties(device)
        info["driver"] = getattr(props, "driver_version", None)
        info["kernel"] = platform.release()
    return info


def describe(device, amp_dtype=None, use_scaler=False):
    """What every metrics/JSON file records about the hardware and precision of a run."""
    if amp_dtype is None:
        amp_dtype, use_scaler = amp_setup(device)
    name = device_name(device)
    return {"backend": backend(device), "device": str(device), "device_name": name,
            "gpu": name if device.type != "cpu" else "cpu",  # same key/meaning as before
            "precision": precision(amp_dtype, use_scaler), **versions(device)}


def slug(text):
    text = re.sub(r"\((r|tm)\)|\b(cpu|graphics|corporation)\b|@.*$", "", text.lower())
    return re.sub(r"[^a-z0-9]+", "-", text).strip("-")[:48] or "unknown"


def run_root(cfg, device=None):
    """Output folder for this machine: <output_dir>/<run_tag>.

    run_tag: auto -> name of the selected device (e.g. nvidia-geforce-gtx-1650-super, or the CPU
    model when running on CPU), so runs from different machines never overwrite each other;
    any other string is used as given; "" or null keeps the flat <output_dir>/ layout.
    """
    tag = cfg.get("run_tag", "auto")
    if tag == "auto":
        device = device or select(cfg.get("device", "auto"))
        tag = slug(device_name(device)) if device.type != "cpu" else "cpu-" + slug(cpu_name())
    return Path(cfg["output_dir"]) / tag if tag else Path(cfg["output_dir"])
