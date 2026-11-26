from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
import os
import platform
import time
import warnings

import torch
import torch.nn as nn

from convoca.ca_funcs import DeviceLike, LIFELIKE_RULES, get_device, make_ca_rule, make_glider
from convoca.train_ca import (
    _sync_device,
    evaluate_model,
    generate_dataset,
    initialize_model,
    train_model,
)


def hardware_info(device: DeviceLike) -> dict[str, object]:
    dev = get_device(device)
    info: dict[str, object] = {
        "device": str(dev),
        "torch_version": torch.__version__,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
    }
    if dev.type == "cuda":
        info["gpu_name"] = torch.cuda.get_device_name(dev)
    return info


def _maybe_compile(module: nn.Module, enable: bool, sample_input: torch.Tensor | None = None) -> nn.Module:
    if not enable:
        return module
    try:
        compiled = torch.compile(module)
        if sample_input is not None:
            with torch.inference_mode():
                compiled(sample_input)
        return compiled
    except Exception as exc:
        warnings.warn(f"torch.compile failed ({exc}); falling back to eager mode.", stacklevel=2)
        return module


def benchmark_simulation(
    rule: str = "life",
    grid_sizes: Sequence[int] = (64, 128, 256),
    batch_size: int = 16,
    steps: int = 50,
    warmup: int = 10,
    device: DeviceLike = None,
    compile_model: bool = False,
) -> list[dict[str, object]]:
    dev = get_device(device)
    base_ca = make_ca_rule(rule, device=dev).eval()
    sample = torch.zeros((batch_size, 1, grid_sizes[0], grid_sizes[0]), device=dev)
    ca = _maybe_compile(base_ca, compile_model, sample_input=sample)
    results: list[dict[str, object]] = []

    with torch.inference_mode():
        for size in grid_sizes:
            state = (torch.rand((batch_size, 1, size, size), device=dev) < 0.5).to(torch.float32)
            for _ in range(warmup):
                state = ca(state)
            _sync_device(dev)

            t0 = time.perf_counter()
            for _ in range(steps):
                state = ca(state)
            _sync_device(dev)
            elapsed = time.perf_counter() - t0

            total_cells = batch_size * size * size * steps
            results.append(
                {
                    "rule": rule,
                    "grid_size": size,
                    "batch_size": batch_size,
                    "steps": steps,
                    "elapsed_s": elapsed,
                    "ms_per_step": 1e3 * elapsed / steps,
                    "steps_per_sec": steps / elapsed,
                    "mcells_per_sec": total_cells / elapsed / 1e6,
                }
            )

    return results


def _benchmark_model_inference(
    model: nn.Module,
    grid_size: int,
    batch_size: int,
    steps: int,
    warmup: int,
    dev: torch.device,
    compile_model: bool = False,
) -> dict[str, object]:
    model.eval()
    sample = torch.zeros((batch_size, 1, grid_size, grid_size), device=dev)
    fn = _maybe_compile(model, compile_model, sample_input=sample)
    with torch.inference_mode():
        state = (torch.rand((batch_size, 1, grid_size, grid_size), device=dev) < 0.5).to(torch.float32)
        for _ in range(warmup):
            state = fn(state).argmax(dim=1, keepdim=True).to(torch.float32)
        _sync_device(dev)

        t0 = time.perf_counter()
        for _ in range(steps):
            state = fn(state).argmax(dim=1, keepdim=True).to(torch.float32)
        _sync_device(dev)
        elapsed = time.perf_counter() - t0

    total_cells = batch_size * grid_size * grid_size * steps
    return {
        "grid_size": grid_size,
        "batch_size": batch_size,
        "steps": steps,
        "elapsed_s": elapsed,
        "ms_per_step": 1e3 * elapsed / steps,
        "mcells_per_sec": total_cells / elapsed / 1e6,
    }


def benchmark_training(
    rule: str = "life",
    arch: str = "both",
    grid_size: int = 16,
    train_size: int = 200,
    val_size: int = 50,
    epochs: int = 100,
    batch_size: int = 32,
    lr: float = 1e-2,
    layer_dims: Sequence[int] = (16, 16, 16),
    nhood: int = 1,
    infer_grid_size: int = 256,
    infer_batch_size: int = 16,
    infer_steps: int = 50,
    infer_warmup: int = 10,
    seed: int = 0,
    device: DeviceLike = None,
    compile_model: bool = False,
) -> list[dict[str, object]]:
    dev = get_device(device)
    ca = make_ca_rule(rule, device=dev)
    x_train, y_train = generate_dataset(ca, train_size, (grid_size, grid_size), seed=seed, device=dev)
    x_val, y_val = generate_dataset(ca, val_size, (grid_size, grid_size), seed=seed + 1, device=dev)

    archs = ["standard", "totalistic"] if arch == "both" else [arch]
    results: list[dict[str, object]] = []

    for arch_name in archs:
        torch.manual_seed(seed)
        if dev.type == "cuda":
            torch.cuda.manual_seed_all(seed)

        totalistic = arch_name == "totalistic"
        model = initialize_model(
            (grid_size, grid_size),
            layer_dims=layer_dims,
            nhood=nhood,
            num_classes=2,
            totalistic=totalistic,
            bc="periodic",
            device=dev,
        )
        param_count = model.count_parameters(trainable_only=True)
        train_fn_model = _maybe_compile(model, compile_model, sample_input=x_train[:1])

        history = train_model(
            train_fn_model,
            x_train,
            y_train,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            seed=seed,
            device=dev,
        )
        val_metrics = evaluate_model(model, x_val, y_val, device=dev)

        glider_rollout_exact: bool | None = None
        if rule.lower() in ("life", "gol", "game_of_life"):
            g0 = torch.as_tensor(make_glider(16), dtype=torch.float32, device=dev)
            pred_traj = model.rollout(g0, steps=4)
            true_traj = ca.rollout(g0, steps=4)
            glider_rollout_exact = bool(torch.equal(pred_traj[-1].long(), true_traj[-1].round().long()))

        infer = _benchmark_model_inference(
            model,
            grid_size=infer_grid_size,
            batch_size=infer_batch_size,
            steps=infer_steps,
            warmup=infer_warmup,
            dev=dev,
            compile_model=compile_model,
        )

        elapsed_s = float(history["elapsed_s"])
        losses = history["loss"]
        results.append(
            {
                "rule": rule,
                "arch": arch_name,
                "params": param_count,
                "epochs": epochs,
                "train_size": train_size,
                "grid_size": grid_size,
                "train_s": elapsed_s,
                "epochs_per_sec": epochs / elapsed_s,
                "final_train_loss": losses[-1],
                "val_loss": val_metrics["loss"],
                "val_acc": val_metrics["accuracy"],
                "val_exact": val_metrics["exact_match"],
                "glider_4step_exact": glider_rollout_exact,
                "infer_ms_per_step": infer["ms_per_step"],
                "infer_mcells_per_sec": infer["mcells_per_sec"],
                "infer_grid_size": infer_grid_size,
            }
        )

    return results


def run_benchmarks(
    *,
    device: DeviceLike = "auto",
    rule: str = "life",
    arch: str = "both",
    grid_size: int = 16,
    sim_sizes: Sequence[int] = (64, 128, 256),
    sim_batch_size: int = 16,
    sim_steps: int = 50,
    train_size: int = 200,
    val_size: int = 50,
    epochs: int = 100,
    batch_size: int = 32,
    lr: float = 1e-2,
    layer_dims: Sequence[int] = (16, 16, 16),
    infer_grid_size: int = 256,
    seed: int = 0,
    compile_model: bool = False,
) -> dict[str, object]:
    dev = get_device(device)
    return {
        "hardware": hardware_info(dev),
        "simulation": benchmark_simulation(
            rule=rule,
            grid_sizes=sim_sizes,
            batch_size=sim_batch_size,
            steps=sim_steps,
            device=dev,
            compile_model=compile_model,
        ),
        "training": benchmark_training(
            rule=rule,
            arch=arch,
            grid_size=grid_size,
            train_size=train_size,
            val_size=val_size,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            layer_dims=layer_dims,
            infer_grid_size=infer_grid_size,
            infer_batch_size=sim_batch_size,
            infer_steps=sim_steps,
            seed=seed,
            device=dev,
            compile_model=compile_model,
        ),
    }


def format_results(results: dict[str, object]) -> str:
    hw = results["hardware"]
    lines = [
        f"device={hw['device']}  torch={hw['torch_version']}  python={hw['python_version']}  arch={hw['machine']}",
        "",
        "Simulation throughput:",
        f"  {'rule':<10} {'grid':>9} {'batch':>5} {'ms/step':>9} {'Mcells/s':>10}",
    ]
    for row in results["simulation"]:
        g = f"{row['grid_size']}x{row['grid_size']}"
        lines.append(
            f"  {row['rule']:<10} {g:>9} {row['batch_size']:>5} "
            f"{row['ms_per_step']:>9.3f} {row['mcells_per_sec']:>10.2f}"
        )

    lines.extend(
        [
            "",
            "Training & inference:",
            f"  {'arch':<11} {'params':>6} {'train(s)':>8} {'val_acc':>8} {'exact':>7} {'glider4':>7} {'infer(Mc/s)':>11}",
        ]
    )
    for row in results["training"]:
        g4 = "-" if row["glider_4step_exact"] is None else ("pass" if row["glider_4step_exact"] else "fail")
        lines.append(
            f"  {row['arch']:<11} {row['params']:>6} {row['train_s']:>8.3f} "
            f"{row['val_acc']:>8.4f} {row['val_exact']:>7.3f} {g4:>7} {row['infer_mcells_per_sec']:>11.2f}"
        )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="convoca-benchmark")
    parser.add_argument("--device", default="auto", help="auto, cpu, mps, or cuda")
    parser.add_argument("--rule", default="life", choices=sorted(LIFELIKE_RULES))
    parser.add_argument("--arch", default="both", choices=["standard", "totalistic", "both"])
    parser.add_argument("--grid-size", type=int, default=16)
    parser.add_argument("--sim-sizes", type=int, nargs="+", default=[64, 128, 256])
    parser.add_argument("--sim-batch-size", type=int, default=16)
    parser.add_argument("--sim-steps", type=int, default=50)
    parser.add_argument("--train-size", type=int, default=200)
    parser.add_argument("--val-size", type=int, default=50)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--layer-dims", type=int, nargs="+", default=[16, 16, 16])
    parser.add_argument("--infer-grid-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile")
    parser.add_argument("--quick", action="store_true", help="Run a short smoke benchmark")
    parser.add_argument("--json", action="store_true", help="Emit JSON output")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.quick:
        args.sim_sizes = [64, 128]
        args.sim_steps = 20
        args.train_size = 100
        args.val_size = 25
        args.epochs = 60
        args.infer_grid_size = 128

    results = run_benchmarks(
        device=args.device,
        rule=args.rule,
        arch=args.arch,
        grid_size=args.grid_size,
        sim_sizes=tuple(args.sim_sizes),
        sim_batch_size=args.sim_batch_size,
        sim_steps=args.sim_steps,
        train_size=args.train_size,
        val_size=args.val_size,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        layer_dims=tuple(args.layer_dims),
        infer_grid_size=args.infer_grid_size,
        seed=args.seed,
        compile_model=args.compile,
    )

    if args.json:
        print(json.dumps(results, indent=2))
    else:
        print(format_results(results))


if __name__ == "__main__":
    main()
