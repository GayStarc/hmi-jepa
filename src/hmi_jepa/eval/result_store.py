"""Single Source of Truth structured metrics store (JSONL + CSV export)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any, Dict, List


@dataclass
class ResultRecord:
    run_id: str
    env_name: str
    regime: str
    encoder: str
    regularizer: str
    transport: str
    controller: str
    readout_mode: str  # "feat" or "readout"
    seed: int
    metrics: Dict[str, float] = field(default_factory=dict)
    meta: Dict[str, Any] = field(default_factory=dict)


class ResultStore:
    """Append-only JSONL metric ledger preventing manual copy/paste discrepancies."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, record: ResultRecord) -> None:
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(record), sort_keys=True, allow_nan=False) + "\n")

    def load_all(self) -> List[ResultRecord]:
        if not self.path.exists():
            return []
        records: List[ResultRecord] = []
        with self.path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                records.append(ResultRecord(**json.loads(line)))
        return records
