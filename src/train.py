"""Train Tiny-NeRF with optional depth smoothness and resumable Drive checkpoints."""

import argparse
import csv
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from src.config import load_config
from src.dataset import TruckDataset
from src.losses import nerf_loss
from src.model import TinyNeRF, build_model, render_rays


def sampling_config(cfg: dict[str, Any]) -> tuple[int, float]:
    """Sampling is independent of the loss so B and C can use identical rays."""
    train = cfg["train"]
    patch_size = train.get("patch_size", 1)
    weight = float(train.get("depth_smooth_weight", 0.0))
    if type(patch_size) is not int or patch_size < 1:
        raise ValueError("patch_size must be a positive integer")
    if not math.isfinite(weight) or weight < 0:
        raise ValueError("depth_smooth_weight must be finite and non-negative")
    if weight > 0 and patch_size < 2:
        raise ValueError("Depth smoothness requires patch_size >= 2")
    return patch_size, weight


def seed_everything(seed: int) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def mse_to_psnr(mse: float) -> float:
    """Convert mean squared error in [0, 1] RGB space to PSNR (dB)."""
    return -10.0 * math.log10(max(mse, 1e-10))


@torch.no_grad()
def render_preview(
    model: TinyNeRF,
    dataset: TruckDataset,
    cfg: dict[str, Any],
    view_idx: int = 0,
    save_path: Path | None = None,
) -> float:
    """Render a full image from `dataset[view_idx]`, save [GT | Pred], return PSNR."""
    model.eval()
    rays_o = dataset.rays_o[view_idx]  # (H, W, 3)
    rays_d = dataset.rays_d[view_idx]  # (H, W, 3)
    gt_rgb = dataset.images[view_idx]  # (H, W, 3)

    out = render_rays(
        model,
        rays_o,
        rays_d,
        near=float(cfg["data"]["near"]),
        far=float(cfg["data"]["far"]),
        n_samples=int(cfg["model"]["n_samples"]),
        perturb=False,
        white_bg=True,
        chunk_size=int(cfg["eval"].get("chunk_size", 4096)),
    )
    pred_rgb = out["rgb"].clamp(0.0, 1.0)
    mse = F.mse_loss(pred_rgb, gt_rgb).item()
    psnr = mse_to_psnr(mse)

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        gt_u8 = (gt_rgb.detach().cpu().numpy() * 255.0).round().astype(np.uint8)
        pred_u8 = (pred_rgb.detach().cpu().numpy() * 255.0).round().astype(np.uint8)
        side_by_side = np.concatenate([gt_u8, pred_u8], axis=1)
        Image.fromarray(side_by_side).save(save_path)

    model.train()
    return psnr


def save_checkpoint(
    path: Path,
    step: int,
    model: TinyNeRF,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    elapsed_sec: float,
    cfg: dict[str, Any],
) -> None:
    """Atomically save a training checkpoint for reliable resume on Colab."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".tmp")
    torch.save(
        {
            "step": step,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "elapsed_sec": elapsed_sec,
            "config": cfg,
            "sampling_config": sampling_config(cfg),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
        },
        tmp_path,
    )
    tmp_path.replace(path)


LEGACY_FIELDS = ["step", "loss", "train_psnr", "val_psnr", "lr", "elapsed_sec"]
LOG_FIELDS = LEGACY_FIELDS + ["rgb_loss", "depth_smooth_loss"]


def align_log_to_checkpoint(log_path: Path, step: int) -> None:
    """Keep only committed steps on resume, upgrading old RGB-only logs if needed."""
    if not log_path.exists() or not log_path.stat().st_size:
        return
    with log_path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames not in (LOG_FIELDS, LEGACY_FIELDS):
            raise ValueError(f"Unrecognized log header in {log_path}")
        legacy = reader.fieldnames == LEGACY_FIELDS
        rows = list(reader)
    if not legacy and all(int(row["step"]) <= step for row in rows):
        return

    tmp = log_path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        writer.writeheader()
        for row in rows:
            if int(row["step"]) <= step:
                if legacy:
                    row.update(rgb_loss=row["loss"], depth_smooth_loss="0")
                writer.writerow(row)
    tmp.replace(log_path)


def append_log_row(log_path: Path, row: dict[str, Any]) -> None:
    """Append one metrics row to train_log.csv (writing header if new)."""
    is_new = not log_path.exists() or log_path.stat().st_size == 0
    with log_path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if is_new:
            writer.writeheader()
        writer.writerow(row)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Tiny-NeRF on Truck.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config.")
    parser.add_argument("--data_dir", type=str, default=None, help="Override data.data_dir.")
    parser.add_argument("--cache_dir", type=str, default=None, help="Override data.cache_dir.")
    parser.add_argument("--output_dir", type=str, default=None, help="Override train.output_dir.")
    parser.add_argument("--num_iters", type=int, default=None, help="Override train.num_iters.")
    parser.add_argument("--save_every", type=int, default=None, help="Override train.save_every.")
    parser.add_argument("--log_every", type=int, default=None, help="Override train.log_every.")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from <output_dir>/latest.pt if present.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    overrides = {
        "data.data_dir": args.data_dir,
        "data.cache_dir": args.cache_dir,
        "train.output_dir": args.output_dir,
        "train.num_iters": args.num_iters,
        "train.save_every": args.save_every,
        "train.log_every": args.log_every,
    }
    cfg = load_config(args.config, overrides=overrides)
    patch_size, smooth_weight = sampling_config(cfg)
    seed_everything(int(cfg.get("seed", 42)))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = Path(cfg["train"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    preview_dir = output_dir / "previews"
    latest_ckpt = output_dir / "latest.pt"
    final_ckpt = output_dir / "final.pt"
    log_path = output_dir / "train_log.csv"
    resuming = args.resume and latest_ckpt.exists()
    if not resuming and (latest_ckpt.exists() or (log_path.exists() and log_path.stat().st_size)):
        raise ValueError(
            f"Existing run in {output_dir}. Use --resume with latest.pt or a new --output_dir."
        )

    print(
        f"[Train] exp={cfg['exp_name']} | device={device} | output={output_dir} | "
        f"patch_size={patch_size} | depth_smooth_weight={smooth_weight}"
    )

    t_data = time.perf_counter()
    train_ds = TruckDataset(
        data_dir=cfg["data"]["data_dir"],
        split="train",
        split_file=cfg["data"].get("split_file"),
        img_scale=float(cfg["data"]["img_scale"]),
        cache_dir=cfg["data"].get("cache_dir"),
        device=device,
    )
    val_ds = TruckDataset(
        data_dir=cfg["data"]["data_dir"],
        split="test",
        split_file=None,
        img_scale=float(cfg["data"]["img_scale"]),
        cache_dir=cfg["data"].get("cache_dir"),
        device=device,
    )
    print(
        f"[Data] train={len(train_ds)} imgs, test={len(val_ds)} imgs, "
        f"res={train_ds.W}x{train_ds.H} ({time.perf_counter() - t_data:.2f}s)"
    )

    model = build_model(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[Model] TinyNeRF params={n_params:,}")

    lr = float(cfg["train"]["lr"])
    num_iters = int(cfg["train"]["num_iters"])
    batch_rays = int(cfg["train"]["batch_rays"])
    lr_decay_steps = int(cfg["train"].get("lr_decay_steps", num_iters))
    lr_decay_factor = float(cfg["train"].get("lr_decay_factor", 0.1))
    log_every = int(cfg["train"].get("log_every", 200))
    save_every = int(cfg["train"].get("save_every", 1000))

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    gamma = lr_decay_factor ** (1.0 / max(1, lr_decay_steps))
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=gamma)

    start_step = 0
    prior_elapsed = 0.0
    if resuming:
        ckpt = torch.load(latest_ckpt, map_location="cpu", weights_only=True)
        # Legacy checkpoints always used random RGB rays, even with exp_c.yaml.
        if (
            ckpt["config"]["exp_name"] != cfg["exp_name"]
            or ckpt.get("sampling_config", (1, 0.0)) != (patch_size, smooth_weight)
        ):
            raise ValueError(
                "Checkpoint experiment, patch_size or depth_smooth_weight differs. "
                "Use a new --output_dir for this run."
            )
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if "torch_rng" in ckpt:
            torch.set_rng_state(ckpt["torch_rng"])
        if device.type == "cuda" and ckpt.get("cuda_rng") is not None:
            torch.cuda.set_rng_state(ckpt["cuda_rng"])
        start_step = int(ckpt["step"])
        prior_elapsed = float(ckpt.get("elapsed_sec", 0.0))
        print(
            f"[Resume] Loaded {latest_ckpt} at step {start_step}/{num_iters} "
            f"(prior_elapsed={prior_elapsed:.1f}s)"
        )
    elif args.resume:
        print(f"[Resume] No checkpoint at {latest_ckpt}, starting from step 0.")

    if start_step >= num_iters:
        print(f"[Done] Already reached step {start_step} >= {num_iters}.")
        return

    if resuming:
        align_log_to_checkpoint(log_path, start_step)

    near = float(cfg["data"]["near"])
    far = float(cfg["data"]["far"])
    n_samples = int(cfg["model"]["n_samples"])
    perturb = bool(cfg["model"].get("perturb", True))

    model.train()
    t_start = time.perf_counter()

    for step in range(start_step + 1, num_iters + 1):
        if patch_size > 1:
            rays_o, rays_d, target_rgb = train_ds.sample_patch_rays(batch_rays, patch_size)
        else:
            rays_o, rays_d, target_rgb = train_ds.sample_random_rays(batch_rays)
        out = render_rays(
            model,
            rays_o,
            rays_d,
            near=near,
            far=far,
            n_samples=n_samples,
            perturb=perturb,
            white_bg=True,
        )
        loss, rgb_loss, smooth_loss = nerf_loss(
            out["rgb"], target_rgb, out["depth"], smooth_weight
        )

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()

        is_log = (step % log_every == 0) or (step == 1) or (step == num_iters)
        is_save = (step % save_every == 0) or (step == num_iters)

        if is_log or is_save:
            elapsed = prior_elapsed + (time.perf_counter() - t_start)
            loss_val = loss.item()
            rgb_val = rgb_loss.item()
            smooth_val = smooth_loss.item()
            train_psnr = mse_to_psnr(rgb_val)
            cur_lr = optimizer.param_groups[0]["lr"]
            val_psnr_str = ""
            val_psnr_val: float | str = ""

            if is_save:
                val_psnr_val = render_preview(
                    model,
                    val_ds,
                    cfg,
                    view_idx=0,
                    save_path=preview_dir / f"step_{step:06d}.png",
                )
                val_psnr_str = f" | val_psnr={val_psnr_val:.2f} dB"
                elapsed = prior_elapsed + (time.perf_counter() - t_start)
                save_checkpoint(
                    latest_ckpt, step, model, optimizer, scheduler, elapsed, cfg
                )

            print(
                f"step {step:6d}/{num_iters} | loss={loss_val:.6f} | "
                f"rgb_loss={rgb_val:.6f} | depth_smooth_loss={smooth_val:.6f} | "
                f"train_psnr={train_psnr:.2f} dB{val_psnr_str} | "
                f"lr={cur_lr:.2e} | elapsed={elapsed:.1f}s"
            )
            append_log_row(
                log_path,
                {
                    "step": step,
                    "loss": f"{loss_val:.9g}",
                    "rgb_loss": f"{rgb_val:.9g}",
                    "depth_smooth_loss": f"{smooth_val:.9g}",
                    "train_psnr": f"{train_psnr:.4f}",
                    "val_psnr": f"{val_psnr_val:.4f}" if isinstance(val_psnr_val, float) else "",
                    "lr": f"{cur_lr:.6e}",
                    "elapsed_sec": f"{elapsed:.2f}",
                },
            )

    total_elapsed = prior_elapsed + (time.perf_counter() - t_start)
    save_checkpoint(final_ckpt, num_iters, model, optimizer, scheduler, total_elapsed, cfg)
    print(f"[Finished] Saved final checkpoint to {final_ckpt} (total={total_elapsed:.1f}s)")


if __name__ == "__main__":
    main()
