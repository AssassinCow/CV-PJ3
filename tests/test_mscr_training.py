"""CPU tests on synthetic inputs only. No competition images or experiment runs."""
from collections import Counter
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch
from torch import nn

from scripts import train_mscr as entry


class TrainingTests(unittest.TestCase):
    def test_protocol(self):
        roles = entry.read_roles()
        rows = roles['fit6800']
        sampler = entry.BalancedBatches(rows)
        self.assertEqual(len(sampler), 175)
        for block in (0, 1, 39):
            sampler.block = block
            tickets = next(iter(sampler))
            self.assertEqual(len({t.index for t in tickets}), 32)
            self.assertEqual([int(rows[t.index]['label']) for t in tickets], [0, 1] * 16)
            for label in range(2):
                group = tickets[label::2]
                self.assertEqual(Counter(t.chain for t in group), dict(raw=6, direct=4, pre=3, mid=3))
                self.assertEqual(Counter(t.quality for t in group), {0: 6, 75: 8, 95: 2})
        cfg = json.loads(entry.CONFIG.read_text())
        for step, rate in [(0, 3e-4 / 875), (874, 3e-4), (5250, 6.964962562405084e-05),
                           (6999, 6.476149554789964e-05)]:
            self.assertAlmostEqual(entry.learning_rate(step, cfg), rate, places=14)

    def test_split_membership(self):
        roles = entry.read_roles()
        def values(rows, key):
            return {row[key] for row in rows}

        for key in ('image_id', 'group_id', 'pixel_sha256'):
            fit, select, cal = (values(roles[name], key) for name in ('fit6800', 'select600', 'cal600'))
            self.assertTrue(fit.isdisjoint(select | cal), key)
            self.assertTrue(select.isdisjoint(cal), key)

    def test_resume_and_selection(self):
        # Two tiny synthetic steps on a toy classifier exercise optimizer, dropout and resume.
        def toy():
            torch.manual_seed(17)
            return nn.Sequential(nn.Flatten(), nn.Dropout(.2), nn.Linear(12, 1))

        class OneBatch:
            def __len__(self):
                return 1

        cfg = json.loads(entry.CONFIG.read_text())
        x = torch.linspace(0, 1, 32 * 12).view(32, 3, 2, 2)
        batches = [(x, torch.tensor([0, 1] * 16))]
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            run = Path(temp) / 'toy'
            args = SimpleNamespace(run=run, resume=False)
            def execute():
                entry.train(args, toy(), batches, OneBatch(), batches, batches,
                            dict(cfg, blocks=2, updates_per_block=1), torch.device('cpu'))
                return torch.load(entry.checkpoint(args.run, 2), weights_only=True)
            saved = execute()
            args.run = run.parent / 'resumed'
            args.run.mkdir()
            first = entry.checkpoint(run, 1)
            (args.run / first.name).write_bytes(first.read_bytes())
            args.resume = True
            restored = execute()
            self.assertEqual(saved['history'], restored['history'])
            for key, value in saved['model'].items():
                torch.testing.assert_close(value, restored['model'][key], rtol=0, atol=0)
            result = json.loads((args.run / 'result.json').read_text())
            self.assertEqual(result['cal600']['n'], 32)
            self.assertEqual(result['sha256'], entry.file_sha256(args.run / result['file']))
            with self.assertRaises(ValueError):
                execute()


if __name__ == '__main__':
    unittest.main()
