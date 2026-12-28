"""Validate a machine in seconds, without the dataset or the checkpoint download.

Prints the backend (CUDA / ROCm / XPU / CPU), device, driver and library versions, and the
precision train.py would use; then runs training steps of a randomly initialised VideoMAE-base
(same architecture and input shape as the real model, strategy k=2) on random tensors, with the
same autocast + GradScaler code as train.py, and checks that the loss and gradients are finite.

    python check_env.py                  # device from the config (auto)
    python check_env.py --set device=xpu # fail clearly if the Intel GPU is not usable
    python check_env.py --batch-size 8   # memory check at the real batch size
"""
import argparse
import platform
import sys
import time

import torch
import torch.nn.functional as F
import transformers
from transformers import VideoMAEConfig, VideoMAEForVideoClassification

from vcop import device as dev
from vcop.model import apply_strategy, count_parameters, param_groups
from vcop.utils import load_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--set", nargs="*", default=[], help="config overrides, e.g. device=cpu")
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--steps", type=int, default=3, help="the first one includes warm-up")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)

    print(f"OS         {platform.system()} {platform.release()} ({platform.machine()})")
    print(f"Python     {platform.python_version()}")
    print(f"PyTorch    {torch.__version__}  (cuda {torch.version.cuda}, hip "
          f"{getattr(torch.version, 'hip', None)}, xpu {getattr(torch.version, 'xpu', None)})")
    print(f"transformers {transformers.__version__}")
    print(f"Visible    cuda/rocm: {torch.cuda.device_count() if torch.cuda.is_available() else 0}, "
          f"xpu: {torch.xpu.device_count() if hasattr(torch, 'xpu') and torch.xpu.is_available() else 0}")
    try:
        device = dev.select(cfg["device"])
    except (RuntimeError, ValueError) as e:
        sys.exit(f"FAIL  {e}")
    amp_dtype, use_scaler = dev.amp_setup(device)
    info = dev.describe(device, amp_dtype, use_scaler)
    print(f"device={cfg['device']} -> {device}")
    for key, value in info.items():
        print(f"  {key:<18} {value}")
    print(f"  {'runs folder':<18} {dev.run_root(cfg, device)}")

    # same architecture as MCG-NJU/videomae-base (the config defaults), random weights
    model = VideoMAEForVideoClassification(VideoMAEConfig(num_labels=len(cfg["classes"])))
    model = apply_strategy(model, 2).to(device).train()
    optimizer = torch.optim.AdamW(param_groups(model, cfg))
    scaler = dev.grad_scaler(device, use_scaler)
    bs, t, size = args.batch_size, cfg["num_frames"], cfg["image_size"]
    x = torch.randn(bs, t, 3, size, size, device=device)
    y = torch.randint(len(cfg["classes"]), (bs,), device=device)
    print(f"Model      VideoMAE-base, random init, k=2: {count_parameters(model)['trainable']:,} "
          f"trainable | input {tuple(x.shape)}")

    dev.reset_peak_memory(device)
    for step in range(1, args.steps + 1):
        dev.synchronize(device)
        t0 = time.perf_counter()
        with dev.autocast(device, amp_dtype):
            logits = model(pixel_values=x).logits
        loss = F.cross_entropy(logits.float(), y)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        grad = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        dev.synchronize(device)
        ms = 1000 * (time.perf_counter() - t0)
        print(f"  step {step}: {ms:8.1f} ms | loss {loss.item():.4f} | grad norm {grad.item():.3f} "
              f"| logits {logits.dtype}")
        if not torch.isfinite(loss):
            sys.exit("FAIL  non-finite loss")
    # with fp16 + GradScaler an inf gradient only skips a step; but it must not happen every time
    if not torch.isfinite(grad) and not use_scaler:
        sys.exit("FAIL  non-finite gradients")
    peak = dev.peak_memory_gb(device)
    print(f"Peak memory {peak} GB (batch {bs})" if peak is not None else "Peak memory: n/a on CPU")
    print(f"OK  {info['backend']} | {info['device_name']} | {info['precision']}")


if __name__ == "__main__":
    main()
