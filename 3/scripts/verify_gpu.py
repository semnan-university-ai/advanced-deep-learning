import json
import tempfile
from pathlib import Path

import torch


def train_step(model, optimizer, scaler, x, y):
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.float16):
        prediction = model(x)
        if prediction.dtype != torch.float16 or prediction.shape != y.shape:
            raise RuntimeError("Unexpected model output.")
        loss = torch.nn.functional.mse_loss(prediction, y)
    if not torch.isfinite(loss):
        raise RuntimeError("Nonfinite loss.")
    scaler.scale(loss).backward()
    if any(
        p.grad is None or not torch.isfinite(p.grad).all() for p in model.parameters()
    ):
        raise RuntimeError("Invalid gradient.")
    scaler.step(optimizer)
    scaler.update()
    return loss.detach()


def main():
    torch.manual_seed(42)
    if not torch.cuda.is_available() or not (torch.version.cuda or "").startswith(
        "12."
    ):
        raise RuntimeError("CUDA 12.x access is required.")
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    props = torch.cuda.get_device_properties(device)
    if (props.major, props.minor) != (7, 0) or "V100" not in props.name:
        raise RuntimeError(f"Expected a Tesla V100 on device 0, got {props.name}.")
    if props.total_memory < 15 * 1024**3:
        raise RuntimeError("Expected the 16 GB V100 configuration.")

    torch.cuda.reset_peak_memory_stats(device)
    x_cpu = ((torch.arange(1024).reshape(32, 32) % 7) - 3).half()
    x_gpu = x_cpu.to(device)
    torch.testing.assert_close(x_gpu.cpu(), x_cpu, rtol=0, atol=0)
    product = x_gpu @ x_gpu.T
    assert product.dtype == torch.float16 and product.is_cuda
    torch.testing.assert_close(
        product.cpu(), (x_cpu.float() @ x_cpu.float().T).half(), rtol=0, atol=0
    )
    model = torch.nn.Linear(8, 4).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    scaler = torch.amp.GradScaler("cuda", init_scale=128)
    train_x, train_y = torch.randn(8, 8, device=device), torch.randn(
        8, 4, device=device
    )
    initial = model.weight.detach().clone()
    train_step(model, optimizer, scaler, train_x, train_y)
    assert not torch.equal(initial, model.weight)
    with tempfile.TemporaryDirectory(prefix="gpu-checkpoint-") as temp:
        path = Path(temp) / "checkpoint.pt"
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(),
                "step": 1,
            },
            path,
        )
        expected_loss = train_step(model, optimizer, scaler, train_x, train_y)
        loaded = torch.load(path, map_location=device, weights_only=True)
        assert loaded["step"] == 1
        restored = torch.nn.Linear(8, 4).to(device)
        restored_optimizer = torch.optim.Adam(restored.parameters())
        restored_scaler = torch.amp.GradScaler("cuda")
        restored.load_state_dict(loaded["model"])
        restored_optimizer.load_state_dict(loaded["optimizer"])
        restored_scaler.load_state_dict(loaded["scaler"])
        actual_loss = train_step(
            restored, restored_optimizer, restored_scaler, train_x, train_y
        )
    torch.testing.assert_close(actual_loss, expected_loss, rtol=0, atol=0)
    for actual, expected in zip(restored.parameters(), model.parameters(), strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.cuda.synchronize(device)
    peak = torch.cuda.max_memory_allocated(device)
    assert 0 < peak <= props.total_memory
    print(
        json.dumps(
            {
                "device": 0,
                "gpu": props.name,
                "device_memory_bytes": props.total_memory,
                "cuda": torch.version.cuda,
                "pytorch": str(torch.__version__),
                "peak_allocated_bytes": peak,
                "cpu_gpu_round_trip": "passed",
                "fp16_matmul": "passed",
                "model_forward": "passed",
                "model_backward": "passed",
                "checkpoint_save_load": "passed",
                "checkpoint_resume": "passed",
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
