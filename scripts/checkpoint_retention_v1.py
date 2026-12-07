import math
from pathlib import Path

from audit_competition_update import require, save_json
from src.data import file_sha256


class CheckpointRetention:
    def __init__(self, directory, save_checkpoint, every=5):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.save_checkpoint = save_checkpoint
        self.every = every
        self.best = {}
        self.snapshots = []

    def record(self, epoch, payload, scores):
        require(epoch > 0 and all(math.isfinite(value) for value in scores.values()), 'Invalid checkpoint epoch or score')
        if epoch % self.every == 0:
            path = self.directory / f'epoch{epoch:03d}.pt'
            require(not path.exists(), 'Refusing to overwrite a fixed snapshot')
            self.save_checkpoint(path, payload)
            self.snapshots.append({'epoch': epoch, 'path': str(path), 'sha256': file_sha256(path)})
        for name, score in scores.items():
            require(name.replace('_', '').isalnum(), 'Invalid score identifier')
            current = self.best.get(name)
            if current is None or (score, epoch) < (current['score'], current['epoch']):
                path = self.directory / f'best_{name}.pt'
                self.save_checkpoint(path, payload)
                self.best[name] = {'epoch': epoch, 'score': score, 'path': str(path), 'sha256': file_sha256(path)}
        save_json(self.directory / 'retention.json', {'snapshot_every_epochs': self.every, 'snapshots': self.snapshots,
                  'global_best': self.best, 'scores_minimized': list(scores), 'ties_prefer_earlier': True,
                  'rolling_full_resume_checkpoint': 'Stored separately by the trainer as last.pt'})
