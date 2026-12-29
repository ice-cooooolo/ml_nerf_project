"""RGB reconstruction and patch-local depth regularization for Tiny-NeRF."""

import torch
import torch.nn.functional as F


def depth_smoothness_loss(depth: torch.Tensor) -> torch.Tensor:
    """Sum the mean horizontal and vertical absolute depth differences.

    The leading dimension indexes independent patches. Never take differences
    along it: two successive patches may come from different cameras.
    """
    if depth.ndim != 3 or depth.numel() == 0 or min(depth.shape[-2:]) < 2:
        raise ValueError("Expected depth patches of shape (N, H, W) with N > 0 and H, W >= 2")
    dx = depth[:, :, 1:] - depth[:, :, :-1]
    dy = depth[:, 1:, :] - depth[:, :-1, :]
    return dx.abs().mean() + dy.abs().mean()


def nerf_loss(
    pred_rgb: torch.Tensor,
    target_rgb: torch.Tensor,
    depth: torch.Tensor,
    depth_smooth_weight: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return total loss, RGB MSE and the unweighted depth penalty (zero if disabled)."""
    rgb_loss = F.mse_loss(pred_rgb, target_rgb)
    if depth_smooth_weight == 0:
        return rgb_loss, rgb_loss, rgb_loss.new_zeros(())
    smooth_loss = depth_smoothness_loss(depth)
    return rgb_loss + depth_smooth_weight * smooth_loss, rgb_loss, smooth_loss
