import json
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional


def setup_logger(name: str, log_dir: str = "results") -> logging.Logger:
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)

    formatter = logging.Formatter(
        "[%(asctime)s] %(name)s - %(levelname)s - %(message)s"
    )

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    file_handler = logging.FileHandler(
        Path(log_dir) / f"{name}_{datetime.now():%Y%m%d_%H%M%S}.log"
    )
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger


class MetricsLogger:
    def __init__(self, save_dir: str):
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.history: list = []

    def log(self, round_num: int, metrics: Dict[str, Any]):
        entry = {"round": round_num, **metrics}
        self.history.append(entry)

    def save(self, filename: str = "metrics.json"):
        with open(self.save_dir / filename, "w") as f:
            json.dump(self.history, f, indent=2)

    def get_latest(self) -> Optional[Dict]:
        return self.history[-1] if self.history else None
