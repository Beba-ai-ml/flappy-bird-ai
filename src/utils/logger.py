import csv
from pathlib import Path


class CSVLogger:
    """CSV logger for training metrics."""

    FIELDNAMES = [
        'episode', 'score', 'reward', 'steps', 'loss',
        'mean_q', 'max_q', 'grad_norm', 'mean_score_100',
    ]

    def __init__(self, path: Path):
        self.path = Path(path)
        self._file = open(self.path, 'a', newline='')
        self._writer = csv.DictWriter(self._file, fieldnames=self.FIELDNAMES)
        if self.path.stat().st_size == 0:
            self._writer.writeheader()

    def write(self, row: dict) -> None:
        self._writer.writerow(row)
        self._file.flush()

    def close(self) -> None:
        self._file.close()
