"""CPU unit tests for src/eval.py metrics, alignment, validation, and CLI outputs."""

import copy
import csv
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from src import eval as eval_mod
from src.config import load_config
from src.model import build_model


ROOT = Path(__file__).resolve().parents[1]


def _make_dummy_group_result(group: str, views: list[tuple[str, float, float]]) -> eval_mod.GroupEvalResult:
    img = np.zeros((8, 8, 3), dtype=np.float32)
    items = [
        eval_mod.ViewResult(
            view_index=idx,
            filename=fname,
            psnr=psnr,
            ssim=ssim,
            render_sec=0.1,
            pred_rgb=img,
            gt_rgb=img,
        )
        for idx, (fname, psnr, ssim) in enumerate(views)
    ]
    return eval_mod.GroupEvalResult(
        group=group,
        exp_name=f"exp_{group}",
        step=10000,
        sampling_config=(1, 0.0),
        train_elapsed_sec=10.0,
        render_device="cpu",
        views=items,
    )


class EvalMetricsAndValidationTest(unittest.TestCase):
    def test_identical_images_have_ssim_one_and_high_psnr(self):
        rng = np.random.default_rng(0)
        img = rng.random((16, 16, 3), dtype=np.float32)
        self.assertAlmostEqual(eval_mod.compute_ssim(img, img), 1.0, places=6)
        self.assertAlmostEqual(eval_mod.compute_psnr(img, img), 100.0, places=6)

    def test_known_mse_matches_exact_psnr(self):
        gt = np.zeros((16, 16, 3), dtype=np.float32)
        pred_01 = np.full((16, 16, 3), 0.1, dtype=np.float32)   # MSE = 0.01 -> 20 dB
        pred_05 = np.full((16, 16, 3), 0.5, dtype=np.float32)   # MSE = 0.25 -> 6.0206 dB
        self.assertAlmostEqual(eval_mod.compute_psnr(gt, pred_01), 20.0, places=5)
        self.assertAlmostEqual(
            eval_mod.compute_psnr(gt, pred_05), -10.0 * math.log10(0.25), places=5
        )

    def test_per_view_arithmetic_mean(self):
        res = _make_dummy_group_result(
            "a", [("1_0000", 10.0, 0.5), ("1_0001", 20.0, 0.7), ("1_0002", 30.0, 0.9)]
        )
        self.assertAlmostEqual(res.mean_psnr, 20.0, places=6)
        self.assertAlmostEqual(res.mean_ssim, 0.7, places=6)

    def test_view_alignment_detects_missing_and_out_of_order(self):
        a = _make_dummy_group_result("a", [("1_0000", 15.0, 0.6), ("1_0001", 16.0, 0.7)])
        b_missing = _make_dummy_group_result("b", [("1_0000", 12.0, 0.5)])
        b_reordered = _make_dummy_group_result("b", [("1_0001", 12.0, 0.5), ("1_0000", 13.0, 0.6)])

        with self.assertRaisesRegex(ValueError, "missing"):
            eval_mod.verify_view_alignment([a, b_missing])
        with self.assertRaisesRegex(ValueError, "mismatch"):
            eval_mod.verify_view_alignment([a, b_reordered])

    def test_smoke_and_mismatched_checkpoints_rejected_from_formal_comparison(self):
        cfg_c = load_config(ROOT / "configs/exp_c.yaml")
        valid_c = {
            "step": 10000,
            "sampling_config": (2, 0.05),
            "config": cfg_c,
        }
        eval_mod.validate_formal_checkpoint(valid_c, "c")

        # 500-step smoke checkpoint must be rejected
        smoke_c = copy.deepcopy(valid_c)
        smoke_c["step"] = 500
        with self.assertRaisesRegex(ValueError, "step=500"):
            eval_mod.validate_formal_checkpoint(smoke_c, "c")

        # Wrong sampling_config must be rejected
        bad_samp = copy.deepcopy(valid_c)
        bad_samp["sampling_config"] = (1, 0.0)
        with self.assertRaisesRegex(ValueError, "sampling_config"):
            eval_mod.validate_formal_checkpoint(bad_samp, "c")

        # Wrong group passed into slot B must be rejected
        with self.assertRaisesRegex(ValueError, "exp_name"):
            eval_mod.validate_formal_checkpoint(valid_c, "b")


class EvalCLITest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.scene = self.root / "Truck"
        (self.scene / "rgb").mkdir(parents=True)
        (self.scene / "pose").mkdir()
        np.savetxt(self.scene / "intrinsics.txt", [[8, 0, 4], [0, 8, 4], [0, 0, 1]])

        self.test_views = ["1_0000_test", "1_0001_test"]
        for i, name in enumerate(self.test_views):
            pose = np.eye(4)
            pose[2, 3] = 2.0 + 0.1 * i
            np.savetxt(self.scene / "pose" / f"{name}.txt", pose)
            Image.new("RGB", (8, 8), (40 * (i + 1), 120, 200)).save(
                self.scene / "rgb" / f"{name}.png"
            )

    def _save_tiny_checkpoint(self, group: str, step: int, filename: str) -> Path:
        cfg = load_config(ROOT / "configs" / f"exp_{group}.yaml")
        cfg["data"]["img_scale"] = 1.0
        cfg["model"].update(
            hidden_dim=16, num_layers=2, pos_embed_L=2, dir_embed_L=1, n_samples=4
        )
        model = build_model(cfg)
        ckpt_path = self.root / filename
        torch.save(
            {
                "step": step,
                "model_state_dict": model.state_dict(),
                "elapsed_sec": 12.5,
                "config": cfg,
                "sampling_config": eval_mod.FORMAL_SPECS[group]["sampling_config"],
            },
            ckpt_path,
        )
        return ckpt_path

    def test_single_mode_allows_smoke_checkpoint(self):
        smoke_ckpt = self._save_tiny_checkpoint("c", step=500, filename="smoke_c.pt")
        out_dir = self.root / "out_single"
        args = [
            "eval",
            "--checkpoint", str(smoke_ckpt),
            "--data_dir", str(self.scene),
            "--output_dir", str(out_dir),
            "--max_views", "1",
            "--skip_warmup",
        ]
        with patch("sys.argv", args), patch("torch.cuda.is_available", return_value=False):
            eval_mod.main()

        with (out_dir / "per_view.csv").open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["filename"], self.test_views[0])
        self.assertEqual(rows[0]["step"], "500")

        with Image.open(out_dir / "side_by_side" / f"{self.test_views[0]}.png") as img:
            self.assertEqual(img.size, (16, 8))  # GT | Pred

    def test_compare_mode_writes_csv_and_four_panel_images(self):
        ckpt_a = self._save_tiny_checkpoint("a", step=10000, filename="a.pt")
        ckpt_b = self._save_tiny_checkpoint("b", step=10000, filename="b.pt")
        ckpt_c = self._save_tiny_checkpoint("c", step=10000, filename="c.pt")
        out_dir = self.root / "out_compare"

        args = [
            "eval",
            "--exp_a", str(ckpt_a),
            "--exp_b", str(ckpt_b),
            "--exp_c", str(ckpt_c),
            "--data_dir", str(self.scene),
            "--output_dir", str(out_dir),
            "--max_views", "2",
            "--skip_warmup",
        ]
        with (
            patch("sys.argv", args),
            patch("torch.cuda.is_available", return_value=False),
            patch.object(eval_mod, "FORMAL_IMG_SCALE", 1.0),
        ):
            eval_mod.main()

        with (out_dir / "per_view.csv").open(newline="", encoding="utf-8") as f:
            per_view_rows = list(csv.DictReader(f))
        self.assertEqual(len(per_view_rows), 6)  # 3 groups * 2 views

        with (out_dir / "summary.csv").open(newline="", encoding="utf-8") as f:
            summary_rows = list(csv.DictReader(f))
        self.assertEqual([r["group"] for r in summary_rows], ["a", "b", "c"])

        for name in self.test_views:
            with Image.open(out_dir / "side_by_side" / f"{name}.png") as img:
                self.assertEqual(img.size, (32, 8))  # GT | A | B | C

    def test_compare_mode_rejects_missing_group(self):
        ckpt_a = self._save_tiny_checkpoint("a", step=10000, filename="a.pt")
        args = [
            "eval",
            "--exp_a", str(ckpt_a),
            "--data_dir", str(self.scene),
            "--output_dir", str(self.root / "out_missing"),
        ]
        with patch("sys.argv", args), self.assertRaisesRegex(ValueError, "missing: B, C"):
            eval_mod.main()


if __name__ == "__main__":
    unittest.main()
