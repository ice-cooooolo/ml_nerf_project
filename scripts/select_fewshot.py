"""Select a fixed few-shot training subset uniformly by camera azimuth angle."""

import argparse
import math
from pathlib import Path


def load_camera_position(pose_path: Path) -> tuple[float, float, float]:
    """Read camera-to-world translation vector from a 4x4 pose text file."""
    rows = []
    with pose_path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if parts:
                rows.append([float(x) for x in parts])
    return (rows[0][3], rows[1][3], rows[2][3])


def load_bbox_center(bbox_path: Path) -> tuple[float, float, float]:
    """Read scene center from NSVF bbox.txt (xmin ymin zmin xmax ymax zmax ...)."""
    with bbox_path.open("r", encoding="utf-8") as f:
        vals = [float(x) for x in f.read().strip().split()]
    return (
        0.5 * (vals[0] + vals[3]),
        0.5 * (vals[1] + vals[4]),
        0.5 * (vals[2] + vals[5]),
    )


def select_uniform_azimuth(
    data_dir: Path, num_views: int = 8
) -> list[tuple[str, float]]:
    """Select `num_views` training frames (0_*) spaced uniformly in azimuth."""
    pose_dir = data_dir / "pose"
    bbox_path = data_dir / "bbox.txt"
    center = load_bbox_center(bbox_path)

    train_poses = sorted(p for p in pose_dir.glob("0_*.txt"))
    if len(train_poses) < num_views:
        raise ValueError(
            f"Found only {len(train_poses)} training poses, need {num_views}."
        )

    positions = [load_camera_position(p) for p in train_poses]
    # Identify the two horizontal axes with largest coordinate spread
    spreads = [
        max(pos[axis] for pos in positions) - min(pos[axis] for pos in positions)
        for axis in range(3)
    ]
    sorted_axes = sorted(range(3), key=lambda a: spreads[a], reverse=True)
    ax0, ax1 = sorted_axes[0], sorted_axes[1]

    items = []
    for p, pos in zip(train_poses, positions):
        dx = pos[ax0] - center[ax0]
        dy = pos[ax1] - center[ax1]
        angle = math.atan2(dy, dx)  # [-pi, pi]
        if angle < 0:
            angle += 2.0 * math.pi  # [0, 2*pi)
        items.append((p.stem, angle))

    items.sort(key=lambda x: x[1])

    selected: list[tuple[str, float]] = []
    used_indices: set[int] = set()
    start_angle = items[0][1]
    step = 2.0 * math.pi / num_views

    for k in range(num_views):
        target = (start_angle + k * step) % (2.0 * math.pi)
        best_idx = None
        best_diff = float("inf")
        for idx, (_, ang) in enumerate(items):
            if idx in used_indices:
                continue
            diff = abs(ang - target)
            diff = min(diff, 2.0 * math.pi - diff)
            if diff < best_diff:
                best_diff = diff
                best_idx = idx
        assert best_idx is not None
        used_indices.add(best_idx)
        selected.append(items[best_idx])

    selected.sort(key=lambda x: x[0])
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Select fixed few-shot views uniformly by camera azimuth."
    )
    parser.add_argument("--data_dir", type=Path, default=Path("data/Truck"))
    parser.add_argument("--num_views", type=int, default=8)
    parser.add_argument("--output", type=Path, default=Path("splits/fewshot_8.txt"))
    args = parser.parse_args()

    selected = select_uniform_azimuth(args.data_dir, args.num_views)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        for stem, angle in selected:
            f.write(f"{stem}\n")

    print(f"Saved {len(selected)} views to {args.output}:")
    for stem, angle in selected:
        deg = math.degrees(angle)
        print(f"  {stem} (azimuth={deg:6.1f} deg)")


if __name__ == "__main__":
    main()
