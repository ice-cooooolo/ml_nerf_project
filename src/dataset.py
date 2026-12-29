"""NSVF Truck dataset loader with disk caching and patch/ray sampling."""

from pathlib import Path
import numpy as np
from PIL import Image
import torch


def _load_matrix(path: Path) -> np.ndarray:
    """Load a 4x4 whitespace-delimited matrix from a text file."""
    return np.loadtxt(path, dtype=np.float32)


def get_rays(
    H: int,
    W: int,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    c2w: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute world-space ray origins and unit directions for an OpenCV camera.

    Args:
        H: Image height in pixels.
        W: Image width in pixels.
        fx, fy, cx, cy: Scaled camera intrinsics.
        c2w: (4, 4) camera-to-world transform matrix.

    Returns:
        rays_o: (H, W, 3) ray origins.
        rays_d: (H, W, 3) unit ray directions.
    """
    device = c2w.device
    j, i = torch.meshgrid(
        torch.arange(H, dtype=torch.float32, device=device),
        torch.arange(W, dtype=torch.float32, device=device),
        indexing="ij",
    )
    dirs = torch.stack(
        [(i + 0.5 - cx) / fx, (j + 0.5 - cy) / fy, torch.ones_like(i)],
        dim=-1,
    )
    rays_d = dirs @ c2w[:3, :3].T
    rays_d = rays_d / torch.linalg.norm(rays_d, dim=-1, keepdim=True)
    rays_o = c2w[:3, 3].expand_as(rays_d)
    return rays_o, rays_d


class TruckDataset:
    """NSVF-preprocessed Tanks and Temples Truck dataset with disk caching."""

    def __init__(
        self,
        data_dir: str | Path,
        split: str = "train",
        split_file: str | Path | None = None,
        img_scale: float = 0.25,
        cache_dir: str | Path | None = "cache",
        device: str | torch.device = "cpu",
    ) -> None:
        self.data_dir = Path(data_dir)
        self.split = split
        self.img_scale = img_scale
        self.device = torch.device(device)

        if split not in ("train", "test"):
            raise ValueError(f"split must be 'train' or 'test', got '{split}'")

        split_tag = "test" if split == "test" else (
            Path(split_file).stem if split_file else "train_full"
        )
        cache_path = None
        if cache_dir is not None:
            cache_root = Path(cache_dir)
            cache_root.mkdir(parents=True, exist_ok=True)
            cache_path = cache_root / f"truck_{split_tag}_s{img_scale:.4f}.pt"

        if cache_path is not None and cache_path.exists():
            payload = torch.load(cache_path, map_location="cpu", weights_only=True)
            self.images_u8: torch.Tensor = payload["images_u8"]
            self.poses: torch.Tensor = payload["poses"]
            self.H: int = int(payload["H"])
            self.W: int = int(payload["W"])
            self.fx: float = float(payload["fx"])
            self.fy: float = float(payload["fy"])
            self.cx: float = float(payload["cx"])
            self.cy: float = float(payload["cy"])
            self.filenames: list[str] = list(payload["filenames"])
        else:
            self._load_from_disk(split_file)
            if cache_path is not None:
                torch.save(
                    {
                        "images_u8": self.images_u8,
                        "poses": self.poses,
                        "H": self.H,
                        "W": self.W,
                        "fx": self.fx,
                        "fy": self.fy,
                        "cx": self.cx,
                        "cy": self.cy,
                        "filenames": self.filenames,
                    },
                    cache_path,
                )

        self.images = self.images_u8.to(device=self.device, dtype=torch.float32) / 255.0
        self.poses = self.poses.to(device=self.device, dtype=torch.float32)

        # Precompute all rays (N, H, W, 3) on target device for fast batch sampling
        rays_o_list, rays_d_list = [], []
        for idx in range(len(self.poses)):
            ro, rd = get_rays(
                self.H, self.W, self.fx, self.fy, self.cx, self.cy, self.poses[idx]
            )
            rays_o_list.append(ro)
            rays_d_list.append(rd)
        self.rays_o = torch.stack(rays_o_list, dim=0)  # (N, H, W, 3)
        self.rays_d = torch.stack(rays_d_list, dim=0)  # (N, H, W, 3)

        self.num_images = self.images.shape[0]
        self.flat_rays_o = self.rays_o.reshape(-1, 3)
        self.flat_rays_d = self.rays_d.reshape(-1, 3)
        self.flat_rgb = self.images.reshape(-1, 3)

    def _load_from_disk(self, split_file: str | Path | None) -> None:
        rgb_dir = self.data_dir / "rgb"
        pose_dir = self.data_dir / "pose"
        intrinsics_path = self.data_dir / "intrinsics.txt"

        if not rgb_dir.exists() or not intrinsics_path.exists():
            raise FileNotFoundError(
                f"Expected 'rgb/' and 'intrinsics.txt' under {self.data_dir}"
            )

        K = _load_matrix(intrinsics_path)
        prefix = "0_" if self.split == "train" else "1_"

        if split_file is not None and self.split == "train":
            with Path(split_file).open("r", encoding="utf-8") as f:
                stems = [line.strip() for line in f if line.strip()]
        else:
            stems = sorted(p.stem for p in rgb_dir.glob(f"{prefix}*.png"))

        if not stems:
            raise ValueError(f"No images found for split='{self.split}' in {rgb_dir}")

        imgs = []
        poses = []
        target_h = target_w = None

        for stem in stems:
            img_path = rgb_dir / f"{stem}.png"
            pose_path = pose_dir / f"{stem}.txt"
            with Image.open(img_path) as im:
                im = im.convert("RGB")
                if target_h is None:
                    orig_w, orig_h = im.size
                    target_w = max(1, int(round(orig_w * self.img_scale)))
                    target_h = max(1, int(round(orig_h * self.img_scale)))
                    scale_x = target_w / orig_w
                    scale_y = target_h / orig_h
                if (im.width, im.height) != (target_w, target_h):
                    im = im.resize((target_w, target_h), Image.Resampling.LANCZOS)
                imgs.append(np.asarray(im, dtype=np.uint8))

            poses.append(_load_matrix(pose_path))

        assert target_h is not None and target_w is not None
        self.H = target_h
        self.W = target_w
        self.fx = float(K[0, 0] * scale_x)
        self.fy = float(K[1, 1] * scale_y)
        self.cx = float(K[0, 2] * scale_x)
        self.cy = float(K[1, 2] * scale_y)
        self.images_u8 = torch.from_numpy(np.stack(imgs, axis=0))
        self.poses = torch.from_numpy(np.stack(poses, axis=0))
        self.filenames = stems

    def __len__(self) -> int:
        return self.num_images

    def sample_random_rays(
        self, batch_size: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample `batch_size` random rays across all images in the split."""
        total = self.flat_rgb.shape[0]
        idx = torch.randint(0, total, (batch_size,), device=self.device)
        return self.flat_rays_o[idx], self.flat_rays_d[idx], self.flat_rgb[idx]

    def sample_patch_rays(
        self, batch_size: int, patch_size: int = 2
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample `patch_size x patch_size` pixel patches for depth smoothness loss.

        Returns:
            rays_o: (num_patches, patch_size, patch_size, 3)
            rays_d: (num_patches, patch_size, patch_size, 3)
            rgb:    (num_patches, patch_size, patch_size, 3)
        """
        if not 1 <= patch_size <= min(self.H, self.W):
            raise ValueError(f"patch_size={patch_size} does not fit image {self.H}x{self.W}")
        if batch_size <= 0 or batch_size % (patch_size ** 2):
            raise ValueError("batch_rays must be a positive multiple of patch_size ** 2")
        num_patches = batch_size // (patch_size ** 2)
        img_idx = torch.randint(0, self.num_images, (num_patches,), device=self.device)
        y0 = torch.randint(0, self.H - patch_size + 1, (num_patches,), device=self.device)
        x0 = torch.randint(0, self.W - patch_size + 1, (num_patches,), device=self.device)

        dy, dx = torch.meshgrid(
            torch.arange(patch_size, device=self.device),
            torch.arange(patch_size, device=self.device),
            indexing="ij",
        )
        ys = y0[:, None, None] + dy[None, :, :]
        xs = x0[:, None, None] + dx[None, :, :]
        n_idx = img_idx[:, None, None].expand_as(ys)

        return (
            self.rays_o[n_idx, ys, xs],
            self.rays_d[n_idx, ys, xs],
            self.images[n_idx, ys, xs],
        )
