"""Your settings: defaults.json with your own changes on top, kept in ~/.so101-teleop/.

Only what you changed is stored, in settings.json, so it stays short enough to read and edit by hand.
Set SO101_TELEOP_HOME to keep the folder somewhere else.
"""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path

DEFAULTS = json.loads((Path(__file__).resolve().parent / "defaults.json").read_text(encoding="utf-8"))


def home() -> Path:
    return Path(os.environ.get("SO101_TELEOP_HOME") or Path.home() / ".so101-teleop")


def merge(base: dict, changes: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in changes.items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


class Settings:
    def __init__(self, folder: Path | None = None):
        self.folder = folder or home()
        self.file = self.folder / "settings.json"
        self.changes = {}
        if self.file.exists():
            try:
                self.changes = json.loads(self.file.read_text(encoding="utf-8"))
            except ValueError as e:
                raise SystemExit(f"{self.file} isn't valid JSON ({e}). Fix it, or delete it to start afresh.") from e

    @property
    def all(self) -> dict:
        return merge(DEFAULTS, self.changes)

    def get(self, *keys: str, default=None):
        node = self.all
        for k in keys:
            if not isinstance(node, dict) or k not in node:
                return default
            node = node[k]
        return node

    def set(self, *keys_and_value) -> None:
        """set("reach", "wrist", -1): change one setting and save."""
        *keys, value = keys_and_value
        node = self.changes
        for k in keys[:-1]:
            node = node.setdefault(k, {})
        node[keys[-1]] = value
        self.folder.mkdir(parents=True, exist_ok=True)
        part = self.file.with_suffix(".part")
        part.write_text(json.dumps(self.changes, indent=2) + "\n", encoding="utf-8")
        part.replace(self.file)

    # ---- the reach sweep (key r), one per mode ----
    def load_range(self, mode: str) -> dict | None:
        return self.changes.get("range", {}).get(mode)

    def save_range(self, mode: str, swept: dict) -> None:
        self.set("range", mode, {k: [round(a, 4), round(b, 4)] for k, (a, b) in sorted(swept.items())})

    @property
    def models(self) -> Path:
        return self.folder / "models"

    @property
    def band(self) -> Path:
        return self.folder / "reach_band.json"

    @property
    def calibration(self) -> Path:
        return self.folder / "calibration.json"
