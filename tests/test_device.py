"""Device selection, precision rules and the mixed-hardware check of report.py (no GPU needed)."""
import pytest
import torch

from report import check_same_hardware, resolve_runs_dir
from vcop import device as dev


def test_cpu_is_fp32_without_scaler():
    cpu = dev.select("cpu")
    assert (cpu.type, dev.backend(cpu)) == ("cpu", "CPU")
    assert dev.amp_setup(cpu) == (torch.float32, False)
    assert dev.peak_memory_gb(cpu) is None
    assert dev.describe(cpu)["precision"] == "fp32"


def test_auto_never_fails():
    assert dev.select("auto").type in ("cuda", "xpu", "cpu")


@pytest.mark.parametrize("kind", ["cuda", "xpu"])
def test_missing_gpu_is_an_error(kind, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(dev, "_xpu_available", lambda: False)
    with pytest.raises(RuntimeError, match=f"device={kind} requested"):
        dev.select(kind)


def test_unknown_device_name():
    with pytest.raises(ValueError):
        dev.select("gpu")


@pytest.mark.parametrize("capability, expected", [((7, 5), (torch.float16, True)),   # T4, GTX 16xx
                                                  ((8, 9), (torch.bfloat16, False))])  # L4
def test_nvidia_precision_rule_unchanged(capability, expected, monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda d=None: capability)
    assert dev.amp_setup(torch.device("cuda")) == expected


@pytest.mark.parametrize("bf16, expected", [(True, (torch.bfloat16, False)),    # Arc B580
                                            (False, (torch.float16, True))])
def test_xpu_asks_the_backend(bf16, expected, monkeypatch):
    monkeypatch.setattr(torch.xpu, "is_bf16_supported", lambda including_emulation=True: bf16)
    assert dev.amp_setup(torch.device("xpu")) == expected


def test_run_root():
    cfg = {"output_dir": "runs", "device": "cpu"}
    assert dev.run_root({**cfg, "run_tag": "auto"}).as_posix().startswith("runs/cpu-")
    assert dev.run_root({**cfg, "run_tag": "t4"}).as_posix() == "runs/t4"
    assert dev.run_root({**cfg, "run_tag": None}).as_posix() == "runs"
    assert dev.slug("NVIDIA GeForce GTX 1650 SUPER") == "nvidia-geforce-gtx-1650-super"
    assert dev.slug("Intel(R) Arc(TM) B580 Graphics") == "intel-arc-b580"


def _run(gpu, precision="fp16+GradScaler", backend="CUDA"):
    return {"env": {"gpu": gpu, "precision": precision, "backend": backend}}


def test_report_refuses_mixed_hardware():
    same = {0: _run("Tesla T4"), 1: _run("Tesla T4"), 2: _run("Tesla T4")}
    assert check_same_hardware(same, None) == []
    mixed = {**same, 2: _run("NVIDIA L4", "bf16")}
    with pytest.raises(SystemExit, match="differ in gpu"):
        check_same_hardware(mixed, None)
    assert len(check_same_hardware(mixed, None, allow_mixed=True)) == 2   # gpu and precision
    with pytest.raises(SystemExit, match="differ in backend"):
        check_same_hardware(same, {"env": _run("Tesla T4", backend="XPU")["env"]})


def test_report_warns_on_old_metrics():
    old = {0: {"env": {"gpu": "Tesla T4"}}, 1: _run("Tesla T4")}
    assert any("predate" in w for w in check_same_hardware(old, None))


def test_report_finds_the_machine_folder(tmp_path):
    (tmp_path / "tesla-t4" / "k0").mkdir(parents=True)
    (tmp_path / "tesla-t4" / "k0" / "metrics.json").write_text("{}")
    assert resolve_runs_dir(tmp_path) == tmp_path / "tesla-t4"
    (tmp_path / "nvidia-l4" / "classic").mkdir(parents=True)
    (tmp_path / "nvidia-l4" / "classic" / "metrics.json").write_text("{}")
    with pytest.raises(SystemExit, match="several machines"):
        resolve_runs_dir(tmp_path)


def test_right_build_without_gpu_points_to_the_driver(monkeypatch):
    monkeypatch.setattr(dev, "_xpu_available", lambda: False)
    monkeypatch.setattr(dev, "_build", lambda: "XPU")
    with pytest.raises(RuntimeError, match="intel-compute-runtime"):
        dev.select("xpu")
