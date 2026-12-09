"""Tiny-NeRF model: positional encoding, lightweight MLP, and volume rendering."""

from typing import Any
import torch
import torch.nn as nn
import torch.nn.functional as F


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding mapping R^D -> R^(D * (1 + 2 * num_freqs))."""

    def __init__(self, num_freqs: int, include_input: bool = True) -> None:
        super().__init__()
        self.num_freqs = num_freqs
        self.include_input = include_input
        freqs = 2.0 ** torch.arange(num_freqs, dtype=torch.float32)
        self.register_buffer("freqs", freqs, persistent=False)

    def out_dim(self, in_dim: int = 3) -> int:
        mult = (1 if self.include_input else 0) + 2 * self.num_freqs
        return in_dim * mult

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        outs = [x] if self.include_input else []
        for freq in self.freqs:
            outs.append(torch.sin(x * freq))
            outs.append(torch.cos(x * freq))
        return torch.cat(outs, dim=-1)


class TinyNeRF(nn.Module):
    """Lightweight NeRF MLP predicting RGB color and volume density (sigma)."""

    def __init__(
        self,
        pos_embed_L: int = 10,
        dir_embed_L: int = 4,
        hidden_dim: int = 128,
        num_layers: int = 4,
        use_viewdirs: bool = True,
    ) -> None:
        super().__init__()
        self.use_viewdirs = use_viewdirs
        self.pos_encoder = PositionalEncoding(pos_embed_L)
        pos_dim = self.pos_encoder.out_dim(3)

        self.skip_layer = num_layers // 2 if num_layers >= 4 else -1
        layers = []
        for idx in range(num_layers):
            in_ch = pos_dim if idx == 0 else (
                hidden_dim + pos_dim if idx == self.skip_layer else hidden_dim
            )
            layers.append(nn.Linear(in_ch, hidden_dim))
        self.pts_layers = nn.ModuleList(layers)

        if use_viewdirs:
            self.dir_encoder = PositionalEncoding(dir_embed_L)
            dir_dim = self.dir_encoder.out_dim(3)
            self.sigma_head = nn.Linear(hidden_dim, 1)
            self.feature_head = nn.Linear(hidden_dim, hidden_dim)
            self.rgb_net = nn.Sequential(
                nn.Linear(hidden_dim + dir_dim, hidden_dim // 2),
                nn.ReLU(inplace=True),
                nn.Linear(hidden_dim // 2, 3),
            )
        else:
            self.out_head = nn.Linear(hidden_dim, 4)

    def forward(
        self,
        pts: torch.Tensor,
        viewdirs: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict per-point color in [0, 1] and non-negative density sigma.

        Args:
            pts: (..., 3) 3D sample coordinates in world space.
            viewdirs: (..., 3) unit ray directions (required if use_viewdirs=True).

        Returns:
            rgb: (..., 3) predicted colors in [0, 1].
            sigma: (...,) predicted volume densities >= 0.
        """
        pos_enc = self.pos_encoder(pts)
        h = pos_enc
        for idx, layer in enumerate(self.pts_layers):
            if idx == self.skip_layer:
                h = torch.cat([h, pos_enc], dim=-1)
            h = F.relu(layer(h))

        if self.use_viewdirs:
            if viewdirs is None:
                raise ValueError("viewdirs must be provided when use_viewdirs=True")
            sigma = F.relu(self.sigma_head(h).squeeze(-1))
            feat = self.feature_head(h)
            dir_enc = self.dir_encoder(viewdirs)
            rgb = torch.sigmoid(self.rgb_net(torch.cat([feat, dir_enc], dim=-1)))
        else:
            raw = self.out_head(h)
            rgb = torch.sigmoid(raw[..., :3])
            sigma = F.relu(raw[..., 3])

        return rgb, sigma


def sample_points_along_rays(
    rays_o: torch.Tensor,
    rays_d: torch.Tensor,
    near: float,
    far: float,
    n_samples: int,
    perturb: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample `n_samples` 3D points along each ray in [near, far].

    Args:
        rays_o: (N, 3) ray origins.
        rays_d: (N, 3) ray directions.
        near, far: depth bounds in world units.
        n_samples: number of depth samples per ray.
        perturb: stratified jitter inside each depth bin during training.

    Returns:
        pts: (N, n_samples, 3) sampled 3D coordinates.
        z_vals: (N, n_samples) depth values along each ray.
    """
    num_rays = rays_o.shape[0]
    t_vals = torch.linspace(0.0, 1.0, steps=n_samples, device=rays_o.device)
    z_vals = near * (1.0 - t_vals) + far * t_vals
    z_vals = z_vals.expand(num_rays, n_samples).clone()

    if perturb:
        mids = 0.5 * (z_vals[:, :-1] + z_vals[:, 1:])
        upper = torch.cat([mids, z_vals[:, -1:]], dim=-1)
        lower = torch.cat([z_vals[:, :1], mids], dim=-1)
        z_vals = lower + (upper - lower) * torch.rand_like(z_vals)

    pts = rays_o[:, None, :] + rays_d[:, None, :] * z_vals[..., None]
    return pts, z_vals


def volume_render(
    rgb: torch.Tensor,
    sigma: torch.Tensor,
    z_vals: torch.Tensor,
    rays_d: torch.Tensor,
    white_bg: bool = True,
) -> dict[str, torch.Tensor]:
    """Differentiable volume rendering of per-point RGB and density along rays.

    Args:
        rgb: (N, S, 3) predicted colors.
        sigma: (N, S) predicted densities >= 0.
        z_vals: (N, S) sample depths along each ray.
        rays_d: (N, 3) ray directions.
        white_bg: composite remaining transmittance onto pure white background
            (matches NSVF Tanks and Temples white-masked RGB images).

    Returns:
        Dict with keys: 'rgb' (N, 3), 'depth' (N,), 'acc' (N,), 'weights' (N, S).
    """
    dists = z_vals[:, 1:] - z_vals[:, :-1]
    inf_dist = torch.full_like(dists[:, :1], 1e10)
    dists = torch.cat([dists, inf_dist], dim=-1)
    dists = dists * torch.linalg.norm(rays_d, dim=-1, keepdim=True)

    alpha = 1.0 - torch.exp(-sigma * dists)
    one_minus_alpha = torch.clamp(1.0 - alpha, min=1e-10)
    transmittance = torch.cumprod(
        torch.cat([torch.ones_like(alpha[:, :1]), one_minus_alpha[:, :-1]], dim=-1),
        dim=-1,
    )
    weights = transmittance * alpha  # (N, S)

    acc = weights.sum(dim=-1)  # (N,)
    rgb_map = (weights[..., None] * rgb).sum(dim=-2)  # (N, 3)
    if white_bg:
        rgb_map = rgb_map + (1.0 - acc[..., None])

    depth_map = (weights * z_vals).sum(dim=-1)  # (N,)
    return {
        "rgb": rgb_map,
        "depth": depth_map,
        "acc": acc,
        "weights": weights,
    }


def render_rays(
    model: TinyNeRF,
    rays_o: torch.Tensor,
    rays_d: torch.Tensor,
    near: float,
    far: float,
    n_samples: int,
    perturb: bool = True,
    white_bg: bool = True,
    chunk_size: int | None = None,
) -> dict[str, torch.Tensor]:
    """Render arbitrary-shape batches of rays with optional memory chunking."""
    orig_shape = rays_o.shape[:-1]
    flat_o = rays_o.reshape(-1, 3)
    flat_d = rays_d.reshape(-1, 3)
    num_rays = flat_o.shape[0]

    step = num_rays if chunk_size is None else chunk_size
    rgb_chunks, depth_chunks, acc_chunks = [], [], []

    for start in range(0, num_rays, step):
        ro = flat_o[start : start + step]
        rd = flat_d[start : start + step]
        pts, z_vals = sample_points_along_rays(
            ro, rd, near=near, far=far, n_samples=n_samples, perturb=perturb
        )
        viewdirs = rd[:, None, :].expand_as(pts) if model.use_viewdirs else None
        pts_rgb, pts_sigma = model(pts, viewdirs)
        out = volume_render(pts_rgb, pts_sigma, z_vals, rd, white_bg=white_bg)
        rgb_chunks.append(out["rgb"])
        depth_chunks.append(out["depth"])
        acc_chunks.append(out["acc"])

    rgb_map = torch.cat(rgb_chunks, dim=0).reshape(*orig_shape, 3)
    depth_map = torch.cat(depth_chunks, dim=0).reshape(*orig_shape)
    acc_map = torch.cat(acc_chunks, dim=0).reshape(*orig_shape)
    return {"rgb": rgb_map, "depth": depth_map, "acc": acc_map}


def build_model(cfg: dict[str, Any]) -> TinyNeRF:
    """Instantiate TinyNeRF from a parsed YAML config dict."""
    mcfg = cfg["model"]
    return TinyNeRF(
        pos_embed_L=int(mcfg.get("pos_embed_L", 10)),
        dir_embed_L=int(mcfg.get("dir_embed_L", 4)),
        hidden_dim=int(mcfg.get("hidden_dim", 128)),
        num_layers=int(mcfg.get("num_layers", 4)),
        use_viewdirs=bool(mcfg.get("use_viewdirs", True)),
    )


if __name__ == "__main__":
    from src.config import load_config

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = load_config("configs/exp_b.yaml")
    model = build_model(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[TinyNeRF Smoke Test] device={device}, params={n_params:,}")

    rays_o = torch.zeros(1024, 3, device=device)
    rays_d = F.normalize(torch.randn(1024, 3, device=device), dim=-1)
    out = render_rays(
        model,
        rays_o,
        rays_d,
        near=cfg["data"]["near"],
        far=cfg["data"]["far"],
        n_samples=cfg["model"]["n_samples"],
        perturb=cfg["model"]["perturb"],
        white_bg=True,
    )
    print(
        f"  random batch -> rgb={tuple(out['rgb'].shape)} "
        f"[{out['rgb'].min().item():.3f}, {out['rgb'].max().item():.3f}], "
        f"depth={tuple(out['depth'].shape)} "
        f"[{out['depth'].min().item():.3f}, {out['depth'].max().item():.3f}], "
        f"acc=[{out['acc'].min().item():.3f}, {out['acc'].max().item():.3f}]"
    )

    patch_o = torch.zeros(256, 2, 2, 3, device=device)
    patch_d = F.normalize(torch.randn(256, 2, 2, 3, device=device), dim=-1)
    pout = render_rays(
        model,
        patch_o,
        patch_d,
        near=cfg["data"]["near"],
        far=cfg["data"]["far"],
        n_samples=cfg["model"]["n_samples"],
        perturb=cfg["model"]["perturb"],
        white_bg=True,
    )
    print(
        f"  patch batch  -> rgb={tuple(pout['rgb'].shape)}, "
        f"depth={tuple(pout['depth'].shape)}"
    )
    if device.type == "cuda":
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        print(f"  peak GPU memory: {peak_mb:.1f} MB")
    print("[OK] src/model.py forward pass verified.")
