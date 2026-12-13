"""Exercise the installed CLI with a synthetic image and temporary raw weights."""
import csv
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest

from PIL import Image
import torch

from mscr_ferret import build_model


class InstalledCLITest(unittest.TestCase):
    def test_prediction_matches_model(self):
        torch.set_num_threads(4)
        model = build_model().eval()
        rgb = (32, 128, 224)
        values = torch.tensor(rgb, dtype=torch.float32) / 255
        mean = torch.tensor((0.485, 0.456, 0.406))
        std = torch.tensor((0.229, 0.224, 0.225))
        image = ((values - mean) / std).view(1, 3, 1, 1).expand(1, 3, 512, 512).contiguous()
        with torch.inference_mode():
            logit = model(image).flatten()

        with TemporaryDirectory() as directory:
            work = Path(directory)
            images = work / "images"
            images.mkdir()
            Image.new("RGB", (512, 512), color=rgb).save(images / "synthetic.png")
            checkpoint = work / "model.pt"
            torch.save({"kind": "raw", "model": model.state_dict()}, checkpoint)
            output = work / "predictions.csv"
            subprocess.run(
                ["mscr-predict", "--model", "mscr", "--checkpoint", str(checkpoint),
                 "--input", str(images), "--output", str(output), "--device", "cpu"],
                cwd=work, check=True,
            )
            with output.open(newline="", encoding="utf-8") as stream:
                row, = csv.DictReader(stream)
            self.assertEqual(row["image_id"], "synthetic.png")
            self.assertAlmostEqual(float(row["logit"]), logit.item(), delta=1e-5)
            self.assertAlmostEqual(float(row["probability"]), logit.sigmoid().item(), delta=1e-6)
            self.assertEqual(int(row["prediction"]), int(logit.item() >= 0))


if __name__ == "__main__":
    unittest.main()
