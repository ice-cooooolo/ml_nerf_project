"""Exercise the training CLI on a tiny synthetic Truck scene, entirely on CPU."""

import csv
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
import yaml

from src import train
from src.config import load_config


ROOT = Path(__file__).resolve().parents[1]


class TrainingTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        scene = self.root / "Truck"
        (scene / "rgb").mkdir(parents=True)
        (scene / "pose").mkdir()
        np.savetxt(scene / "intrinsics.txt", [[7, 0, 4], [0, 7, 3], [0, 0, 1]])
        views = (ROOT / "splits/fewshot_8.txt").read_text().split()
        for i, name in enumerate(views + ["0_extra", "1_test"]):
            pose = np.eye(4)
            pose[0, 3] = i / 10
            np.savetxt(scene / "pose" / f"{name}.txt", pose)
            Image.new("RGB", (8, 6), (20 * i, 100, 150)).save(scene / "rgb" / f"{name}.png")

    def run_group(self, group, steps=1, resume=False, out_name=None):
        cfg = load_config(ROOT / "configs" / f"exp_{group}.yaml")
        if cfg["data"]["split_file"]:
            cfg["data"]["split_file"] = str(ROOT / cfg["data"]["split_file"])
        cfg["data"]["img_scale"] = 1.0
        cfg["model"].update(
            hidden_dim=16, num_layers=2, pos_embed_L=2, dir_embed_L=1, n_samples=8
        )
        cfg["train"]["batch_rays"] = 16
        config = self.root / f"exp_{group}.yaml"
        config.write_text(yaml.safe_dump(cfg))
        out = self.root / (out_name or group)
        args = [
            "train", "--config", str(config), "--data_dir", str(self.root / "Truck"),
            "--cache_dir", str(self.root / "cache"), "--output_dir", str(out),
            "--num_iters", str(steps), "--save_every", "1", "--log_every", "1",
        ]
        if resume:
            args.append("--resume")
        with patch("sys.argv", args), patch("torch.cuda.is_available", return_value=False):
            train.main()
        with (out / "train_log.csv").open(newline="") as log:
            return list(csv.DictReader(log))

    def test_baselines_and_depth_regularization(self):
        a, b, c = [self.run_group(group)[0] for group in "abc"]
        for row in (a, b):
            self.assertEqual(float(row["depth_smooth_loss"]), 0.0)
            self.assertEqual(float(row["loss"]), float(row["rgb_loss"]))
        self.assertEqual(b["rgb_loss"], c["rgb_loss"])
        rgb = float(c["rgb_loss"])
        smooth = float(c["depth_smooth_loss"])
        self.assertGreater(smooth, 0.0)
        self.assertAlmostEqual(float(c["loss"]), rgb + 0.05 * smooth, delta=2e-6)
        self.assertAlmostEqual(float(c["train_psnr"]), -10 * math.log10(rgb), delta=0.001)

        # With identical first batches, a detached penalty would leave Adam's
        # gradient moments identical even if the logged losses differed.
        def moments(group):
            ckpt = torch.load(self.root / group / "latest.pt", weights_only=True)
            states = ckpt["optimizer_state_dict"]["state"]
            return torch.cat([state["exp_avg"].flatten() for state in states.values()])

        self.assertFalse(torch.allclose(moments("b"), moments("c")))

    def test_c_resumes_from_checkpoint_and_reuses_cache(self):
        uninterrupted = self.run_group("c", steps=2, out_name="continuous")
        self.run_group("c")
        # A log may be newer than latest.pt if interrupted between checkpoints.
        with (self.root / "c/train_log.csv").open("a") as log:
            log.write("2,0,0,,0,0,0,0\n")
        # A second run must work entirely from the cached train/test splits.
        (self.root / "Truck").rename(self.root / "offline")
        rows = self.run_group("c", steps=2, resume=True)
        self.assertEqual([row["step"] for row in rows], ["1", "2"])
        for field in ("rgb_loss", "depth_smooth_loss", "loss", "lr"):
            self.assertEqual(rows[-1][field], uninterrupted[-1][field])
        for name in ("latest.pt", "final.pt"):
            checkpoint = torch.load(self.root / "c" / name, map_location="cpu", weights_only=True)
            self.assertEqual(checkpoint["step"], 2)
            self.assertEqual(checkpoint["scheduler_state_dict"]["last_epoch"], 2)
        with Image.open(self.root / "c/previews/step_000002.png") as preview:
            self.assertEqual(preview.size, (16, 6))

    def test_old_rgb_only_checkpoint_cannot_resume_as_c(self):
        self.run_group("c")
        path = self.root / "c/latest.pt"
        ckpt = torch.load(path, weights_only=True)
        # Old C runs stored the same YAML without actually using the regularizer.
        del ckpt["sampling_config"]
        torch.save(ckpt, path)
        with self.assertRaisesRegex(ValueError, "new --output_dir"):
            self.run_group("c", steps=2, resume=True)

    def test_legacy_random_rgb_run_can_still_resume(self):
        first = self.run_group("a")[0]
        path = self.root / "a/latest.pt"
        ckpt = torch.load(path, weights_only=True)
        for key in ("sampling_config", "torch_rng", "cuda_rng"):
            del ckpt[key]
        torch.save(ckpt, path)
        with (self.root / "a/train_log.csv").open("w", newline="") as log:
            writer = csv.DictWriter(log, train.LEGACY_FIELDS, extrasaction="ignore")
            writer.writeheader()
            writer.writerow(first)
        rows = self.run_group("a", steps=2, resume=True)
        self.assertEqual([row["step"] for row in rows], ["1", "2"])
        for row in rows:
            self.assertEqual(row["rgb_loss"], row["loss"])
            self.assertEqual(float(row["depth_smooth_loss"]), 0.0)

    def test_configs_match_training_budget_and_fewshot_sampling(self):
        a, b, c = [load_config(ROOT / "configs" / f"exp_{g}.yaml") for g in "abc"]
        for cfg in (a, b, c):
            self.assertEqual(cfg["train"]["num_iters"], 10_000)
            self.assertEqual(cfg["train"]["lr_decay_steps"], cfg["train"]["num_iters"])
            for key in ("batch_rays", "lr", "lr_decay_factor", "save_every"):
                self.assertEqual(cfg["train"][key], b["train"][key])
        for key in ("seed", "model", "data"):
            self.assertEqual(b[key], c[key])
        self.assertEqual(b["data"]["split_file"], "splits/fewshot_8.txt")
        self.assertEqual(train.sampling_config(b), (2, 0.0))
        self.assertEqual(train.sampling_config(c), (2, 0.05))

    def test_invalid_sampling(self):
        for size, weight in [(0, 0), (1, 0.05), (2, -1), (2, float("nan"))]:
            with self.subTest(size=size, weight=weight), self.assertRaises(ValueError):
                config = {"patch_size": size, "depth_smooth_weight": weight}
                train.sampling_config({"train": config})
        dataset = train.TruckDataset(self.root / "Truck", img_scale=1, cache_dir=None)
        with self.assertRaisesRegex(ValueError, "multiple"):
            dataset.sample_patch_rays(6, 2)
        with self.assertRaisesRegex(ValueError, "does not fit"):
            dataset.sample_patch_rays(64, 8)
