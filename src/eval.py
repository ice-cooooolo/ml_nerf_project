"""Evaluation and 3-group comparison CLI for Tiny-NeRF on the NSVF Truck scene."""

import argparse
import csv
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity
import torch
import torch.nn.functional as F

from src.dataset import TruckDataset
from src.model import TinyNeRF, build_model, render_rays
from src.train import mse_to_psnr


FORMAL_SPECS: dict[str, dict[str, Any]] = {
    "a": {
        "exp_name": "exp_a_multiview_baseline",
        "step": 10000,
        "sampling_config": (1, 0.0),
    },
    "b": {
        "exp_name": "exp_b_fewshot_baseline",
        "step": 10000,
        "sampling_config": (2, 0.0),
    },
    "c": {
        "exp_name": "exp_c_fewshot_depth_smooth",
        "step": 10000,
        "sampling_config": (2, 0.05),
    },
}

FORMAL_SEED = 42
FORMAL_BATCH_RAYS = 1024
FORMAL_LR_DECAY_STEPS = 10000
FORMAL_IMG_SCALE = 0.25
FORMAL_NUM_TEST_VIEWS = 32
FORMAL_TEST_SIZE = (480, 270)  # (W, H)

TRAIN_TIME_NOTE = "from ckpt elapsed_sec (includes training preview overhead)"
RENDER_TIME_NOTE = "render_rays only after 1-view warmup (excludes data load, metrics, image I/O)"

PER_VIEW_FIELDS = [
    "code_version",
    "group",
    "exp_name",
    "step",
    "view_index",
    "filename",
    "psnr",
    "ssim",
    "render_sec",
]

SUMMARY_FIELDS = [
    "code_version",
    "group",
    "exp_name",
    "step",
    "sampling_config",
    "num_views",
    "mean_psnr",
    "mean_ssim",
    "train_elapsed_sec",
    "train_time_note",
    "render_device",
    "render_total_sec",
    "render_sec_per_view",
    "render_time_note",
]


@dataclass
class ViewResult:
    """Per-view evaluation output."""

    view_index: int
    filename: str
    psnr: float
    ssim: float
    render_sec: float
    pred_rgb: np.ndarray  # float32 (H, W, 3) in [0, 1]
    gt_rgb: np.ndarray    # float32 (H, W, 3) in [0, 1]


@dataclass
class GroupEvalResult:
    """Aggregated evaluation output for one checkpoint."""

    group: str
    exp_name: str
    step: int
    sampling_config: tuple[int, float] | None
    train_elapsed_sec: float
    render_device: str
    views: list[ViewResult]

    @property
    def mean_psnr(self) -> float:
        return float(np.mean([v.psnr for v in self.views]))

    @property
    def mean_ssim(self) -> float:
        return float(np.mean([v.ssim for v in self.views]))

    @property
    def render_total_sec(self) -> float:
        return float(np.sum([v.render_sec for v in self.views]))

    @property
    def render_sec_per_view(self) -> float:
        return self.render_total_sec / max(1, len(self.views))


def get_code_version() -> str:
    """Return short git commit hash, or 'unknown' if unavailable."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def _normalize_sampling_config(raw: Any) -> tuple[int, float] | None:
    if raw is None:
        return None
    if isinstance(raw, (list, tuple)) and len(raw) == 2:
        return (int(raw[0]), float(raw[1]))
    raise ValueError(f"Unexpected sampling_config format: {raw!r}")


def load_checkpoint(path: str | Path) -> dict[str, Any]:
    """Load a checkpoint safely in read-only mode on CPU."""
    ckpt_path = Path(path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    return torch.load(ckpt_path, map_location="cpu", weights_only=True)


def build_eval_model(ckpt: dict[str, Any], device: torch.device) -> TinyNeRF:
    """Rebuild TinyNeRF from checkpoint config and strictly load weights."""
    cfg = ckpt["config"]
    model = build_model(cfg)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.to(device)
    model.eval()
    return model


def validate_formal_checkpoint(
    ckpt: dict[str, Any],
    group: str,
    expected_step: int | None = None,
) -> None:
    """Ensure a checkpoint meets all formal 3-group comparison requirements."""
    if group not in FORMAL_SPECS:
        raise ValueError(f"Unknown formal group '{group}'; expected one of {list(FORMAL_SPECS)}")

    spec = FORMAL_SPECS[group]
    req_step = spec["step"] if expected_step is None else expected_step
    cfg = ckpt.get("config")
    if not isinstance(cfg, dict):
        raise ValueError(f"Group {group.upper()} checkpoint is missing 'config'.")

    errors: list[str] = []
    exp_name = cfg.get("exp_name")
    if exp_name != spec["exp_name"]:
        errors.append(f"exp_name={exp_name!r} (expected {spec['exp_name']!r})")

    step = ckpt.get("step")
    if step != req_step:
        errors.append(f"step={step!r} (expected {req_step})")

    samp = _normalize_sampling_config(ckpt.get("sampling_config"))
    exp_samp = spec["sampling_config"]
    if samp is None or samp[0] != exp_samp[0] or not np.isclose(samp[1], exp_samp[1]):
        errors.append(f"sampling_config={samp!r} (expected {exp_samp!r})")

    seed = cfg.get("seed")
    if seed != FORMAL_SEED:
        errors.append(f"seed={seed!r} (expected {FORMAL_SEED})")

    train_cfg = cfg.get("train", {})
    if train_cfg.get("batch_rays") != FORMAL_BATCH_RAYS:
        errors.append(
            f"train.batch_rays={train_cfg.get('batch_rays')!r} (expected {FORMAL_BATCH_RAYS})"
        )
    if train_cfg.get("lr_decay_steps") != FORMAL_LR_DECAY_STEPS:
        errors.append(
            f"train.lr_decay_steps={train_cfg.get('lr_decay_steps')!r} (expected {FORMAL_LR_DECAY_STEPS})"
        )

    if errors:
        joined = "; ".join(errors)
        raise ValueError(
            f"Checkpoint for group {group.upper()} is not eligible for formal comparison: "
            f"{joined}. Use --checkpoint for single-model debugging."
        )


def compute_psnr(gt_rgb: np.ndarray, pred_rgb: np.ndarray) -> float:
    """Compute PSNR (dB) on float RGB images in [0, 1]."""
    gt = np.asarray(gt_rgb, dtype=np.float64)
    pred = np.asarray(pred_rgb, dtype=np.float64)
    if gt.shape != pred.shape:
        raise ValueError(f"Shape mismatch: gt={gt.shape}, pred={pred.shape}")
    mse = float(np.mean((gt - pred) ** 2))
    return mse_to_psnr(mse)


def compute_ssim(gt_rgb: np.ndarray, pred_rgb: np.ndarray) -> float:
    """Compute SSIM on HxWx3 float RGB images in [0, 1]."""
    gt = np.asarray(gt_rgb, dtype=np.float32)
    pred = np.asarray(pred_rgb, dtype=np.float32)
    if gt.shape != pred.shape:
        raise ValueError(f"Shape mismatch: gt={gt.shape}, pred={pred.shape}")
    return float(structural_similarity(gt, pred, channel_axis=-1, data_range=1.0))


def _sync_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def evaluate_checkpoint(
    ckpt: dict[str, Any],
    dataset: TruckDataset,
    group: str,
    device: torch.device,
    max_views: int | None = None,
    warmup: bool = True,
) -> GroupEvalResult:
    """Render test views for one checkpoint and compute per-view PSNR, SSIM, and timing."""
    cfg = ckpt["config"]
    model = build_eval_model(ckpt, device)

    near = float(cfg["data"]["near"])
    far = float(cfg["data"]["far"])
    n_samples = int(cfg["model"]["n_samples"])
    chunk_size = int(cfg.get("eval", {}).get("chunk_size", 4096))

    num_views = len(dataset) if max_views is None else min(len(dataset), max_views)
    if num_views <= 0:
        raise ValueError("No test views selected for evaluation.")

    views: list[ViewResult] = []
    with torch.inference_mode():
        if warmup:
            _ = render_rays(
                model,
                dataset.rays_o[0],
                dataset.rays_d[0],
                near=near,
                far=far,
                n_samples=n_samples,
                perturb=False,
                white_bg=True,
                chunk_size=chunk_size,
            )
            _sync_cuda(device)

        for idx in range(num_views):
            rays_o = dataset.rays_o[idx]
            rays_d = dataset.rays_d[idx]
            gt_tensor = dataset.images[idx]

            _sync_cuda(device)
            t0 = time.perf_counter()
            out = render_rays(
                model,
                rays_o,
                rays_d,
                near=near,
                far=far,
                n_samples=n_samples,
                perturb=False,
                white_bg=True,
                chunk_size=chunk_size,
            )
            _sync_cuda(device)
            render_sec = time.perf_counter() - t0

            pred_tensor = out["rgb"].clamp(0.0, 1.0)
            mse = F.mse_loss(pred_tensor, gt_tensor).item()
            psnr = mse_to_psnr(mse)

            pred_np = pred_tensor.detach().cpu().numpy().astype(np.float32)
            gt_np = gt_tensor.detach().cpu().numpy().astype(np.float32)
            ssim = compute_ssim(gt_np, pred_np)

            views.append(
                ViewResult(
                    view_index=idx,
                    filename=dataset.filenames[idx],
                    psnr=psnr,
                    ssim=ssim,
                    render_sec=render_sec,
                    pred_rgb=pred_np,
                    gt_rgb=gt_np,
                )
            )

    return GroupEvalResult(
        group=group,
        exp_name=str(cfg["exp_name"]),
        step=int(ckpt["step"]),
        sampling_config=_normalize_sampling_config(ckpt.get("sampling_config")),
        train_elapsed_sec=float(ckpt.get("elapsed_sec", 0.0)),
        render_device=str(device),
        views=views,
    )


def verify_view_alignment(
    results: list[GroupEvalResult],
    expected_filenames: list[str] | None = None,
) -> list[str]:
    """Check that every group evaluated the exact same filenames in the same order."""
    if not results:
        raise ValueError("No evaluation results provided.")

    ref_names = [v.filename for v in results[0].views]
    if expected_filenames is not None and ref_names != expected_filenames:
        missing = sorted(set(expected_filenames) - set(ref_names))
        extra = sorted(set(ref_names) - set(expected_filenames))
        raise ValueError(
            f"Test view mismatch for group '{results[0].group}': "
            f"missing={missing}, extra={extra}, order_match={len(missing) == 0 and len(extra) == 0}"
        )

    for res in results[1:]:
        names = [v.filename for v in res.views]
        if names != ref_names:
            missing = sorted(set(ref_names) - set(names))
            extra = sorted(set(names) - set(ref_names))
            raise ValueError(
                f"View alignment mismatch between '{results[0].group}' and '{res.group}': "
                f"missing={missing}, extra={extra}"
            )
    return ref_names


def _to_u8(rgb: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(rgb * 255.0), 0, 255).astype(np.uint8)


def write_outputs(
    results: list[GroupEvalResult],
    output_dir: Path,
    code_version: str,
    save_individual: bool = True,
) -> None:
    """Write per_view.csv, summary.csv, individual renders, and side-by-side panels."""
    filenames = verify_view_alignment(results)
    output_dir.mkdir(parents=True, exist_ok=True)
    side_dir = output_dir / "side_by_side"
    side_dir.mkdir(parents=True, exist_ok=True)

    per_view_path = output_dir / "per_view.csv"
    with per_view_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=PER_VIEW_FIELDS)
        writer.writeheader()
        for res in results:
            for v in res.views:
                writer.writerow(
                    {
                        "code_version": code_version,
                        "group": res.group,
                        "exp_name": res.exp_name,
                        "step": res.step,
                        "view_index": v.view_index,
                        "filename": v.filename,
                        "psnr": f"{v.psnr:.6f}",
                        "ssim": f"{v.ssim:.6f}",
                        "render_sec": f"{v.render_sec:.6f}",
                    }
                )

    summary_path = output_dir / "summary.csv"
    with summary_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        for res in results:
            writer.writerow(
                {
                    "code_version": code_version,
                    "group": res.group,
                    "exp_name": res.exp_name,
                    "step": res.step,
                    "sampling_config": str(res.sampling_config),
                    "num_views": len(res.views),
                    "mean_psnr": f"{res.mean_psnr:.6f}",
                    "mean_ssim": f"{res.mean_ssim:.6f}",
                    "train_elapsed_sec": f"{res.train_elapsed_sec:.2f}",
                    "train_time_note": TRAIN_TIME_NOTE,
                    "render_device": res.render_device,
                    "render_total_sec": f"{res.render_total_sec:.4f}",
                    "render_sec_per_view": f"{res.render_sec_per_view:.4f}",
                    "render_time_note": RENDER_TIME_NOTE,
                }
            )

    if save_individual:
        for res in results:
            render_dir = output_dir / "renders" / res.group
            render_dir.mkdir(parents=True, exist_ok=True)
            for v in res.views:
                Image.fromarray(_to_u8(v.pred_rgb)).save(render_dir / f"{v.filename}.png")

    for i, fname in enumerate(filenames):
        panels = [_to_u8(results[0].views[i].gt_rgb)] + [
            _to_u8(res.views[i].pred_rgb) for res in results
        ]
        composite = np.concatenate(panels, axis=1)
        Image.fromarray(composite).save(side_dir / f"{fname}.png")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a single Tiny-NeRF checkpoint or formally compare A/B/C."
    )
    parser.add_argument("--checkpoint", type=str, default=None, help="Single checkpoint path.")
    parser.add_argument("--exp_a", type=str, default=None, help="Formal comparison: Group A checkpoint.")
    parser.add_argument("--exp_b", type=str, default=None, help="Formal comparison: Group B checkpoint.")
    parser.add_argument("--exp_c", type=str, default=None, help="Formal comparison: Group C checkpoint.")
    parser.add_argument("--data_dir", type=str, required=True, help="Path to Truck dataset directory.")
    parser.add_argument("--output_dir", type=str, required=True, help="Writable output directory.")
    parser.add_argument("--cache_dir", type=str, default=None, help="Optional dataset cache directory.")
    parser.add_argument("--max_views", type=int, default=None, help="Optional cap on test views.")
    parser.add_argument("--skip_warmup", action="store_true", help="Skip 1-view timing warmup.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    compare_paths = {"a": args.exp_a, "b": args.exp_b, "c": args.exp_c}
    any_compare = any(p is not None for p in compare_paths.values())

    if args.checkpoint is not None and any_compare:
        raise ValueError("Pass either --checkpoint (single mode) OR --exp_a/--exp_b/--exp_c (compare mode).")
    if args.checkpoint is None and not any_compare:
        raise ValueError("Specify --checkpoint for single evaluation or --exp_a, --exp_b, --exp_c for comparison.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = Path(args.output_dir)
    code_version = get_code_version()

    if args.checkpoint is not None:
        ckpt = load_checkpoint(args.checkpoint)
        cfg = ckpt["config"]
        img_scale = float(cfg["data"]["img_scale"])
        test_ds = TruckDataset(
            data_dir=args.data_dir,
            split="test",
            split_file=None,
            img_scale=img_scale,
            cache_dir=args.cache_dir,
            device=device,
        )
        print(
            f"[Eval Single] exp={cfg['exp_name']} | step={ckpt['step']} | "
            f"test={len(test_ds)} imgs ({test_ds.W}x{test_ds.H}) | device={device}"
        )
        res = evaluate_checkpoint(
            ckpt,
            test_ds,
            group=str(cfg["exp_name"]),
            device=device,
            max_views=args.max_views,
            warmup=not args.skip_warmup,
        )
        write_outputs([res], output_dir, code_version=code_version)
        print(
            f"[Done] views={len(res.views)} | mean_psnr={res.mean_psnr:.4f} dB | "
            f"mean_ssim={res.mean_ssim:.4f} | train={res.train_elapsed_sec:.1f}s | "
            f"render={res.render_total_sec:.2f}s ({res.render_sec_per_view:.3f}s/view) -> {output_dir}"
        )
        return

    # Formal 3-group comparison mode
    missing_groups = [g.upper() for g, p in compare_paths.items() if p is None]
    if missing_groups:
        raise ValueError(
            f"Formal comparison requires all three groups (A, B, C); missing: {', '.join(missing_groups)}. "
            "To evaluate a single checkpoint, use --checkpoint instead."
        )

    ckpts: dict[str, dict[str, Any]] = {}
    for g in ("a", "b", "c"):
        ckpt = load_checkpoint(compare_paths[g])
        validate_formal_checkpoint(ckpt, g)
        ckpts[g] = ckpt

    test_ds = TruckDataset(
        data_dir=args.data_dir,
        split="test",
        split_file=None,
        img_scale=FORMAL_IMG_SCALE,
        cache_dir=args.cache_dir,
        device=device,
    )
    if args.max_views is None:
        if len(test_ds) != FORMAL_NUM_TEST_VIEWS or (test_ds.W, test_ds.H) != FORMAL_TEST_SIZE:
            raise ValueError(
                f"Formal test set must have {FORMAL_NUM_TEST_VIEWS} views at "
                f"{FORMAL_TEST_SIZE[0]}x{FORMAL_TEST_SIZE[1]}, got {len(test_ds)} at "
                f"{test_ds.W}x{test_ds.H}."
            )
        if not all(name.startswith("1_") for name in test_ds.filenames):
            raise ValueError("Formal test set filenames must all start with '1_'.")

    print(
        f"[Eval Compare] A/B/C formal comparison | test={len(test_ds)} imgs "
        f"({test_ds.W}x{test_ds.H}) | device={device} | code={code_version}"
    )

    results: list[GroupEvalResult] = []
    for g in ("a", "b", "c"):
        res = evaluate_checkpoint(
            ckpts[g],
            test_ds,
            group=g,
            device=device,
            max_views=args.max_views,
            warmup=not args.skip_warmup,
        )
        results.append(res)
        print(
            f"  [Group {g.upper()}] mean_psnr={res.mean_psnr:.4f} dB | "
            f"mean_ssim={res.mean_ssim:.4f} | train={res.train_elapsed_sec:.1f}s | "
            f"render={res.render_total_sec:.2f}s ({res.render_sec_per_view:.3f}s/view)"
        )

    expected_names = test_ds.filenames[: args.max_views] if args.max_views else test_ds.filenames
    verify_view_alignment(results, expected_filenames=expected_names)
    write_outputs(results, output_dir, code_version=code_version)
    print(f"[Finished] Saved comparison outputs to {output_dir}")


if __name__ == "__main__":
    main()
