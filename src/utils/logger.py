"""Lightweight CSV and JSON logging utilities for experiments."""

import csv
import json
from pathlib import Path
from typing import Any, Dict, List


class CSVLogger:
    """Append scalar metrics to a CSV file with automatic header creation."""

    def __init__(self, filepath: Path) -> None:
        self.filepath = Path(filepath)
        self.filepath.parent.mkdir(parents=True, exist_ok=True)
        self._fieldnames: List[str] | None = None

    def log(self, row: Dict[str, Any]) -> None:
        """Write one dictionary row to the CSV file."""
        file_exists = self.filepath.exists() and self.filepath.stat().st_size > 0
        if self._fieldnames is None:
            self._fieldnames = list(row.keys())

        with self.filepath.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self._fieldnames)
            if not file_exists:
                writer.writeheader()
            writer.writerow(row)


def save_json(data: Dict[str, Any], filepath: Path) -> None:
    """Save a dictionary as formatted JSON."""
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with filepath.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
