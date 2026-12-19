"""Registry of every 3D model Jarvis builds — the memory behind the History panel.

One JSON file (models.json) beside the models folder, one card per build:
name, params, timestamp, thumbnail, parent version, paths. Design-agnostic:
the registry never knows geometry, it only points at files the workshop wrote.

Entry shape:
    {
      "id": "m_1702889912_ab12",
      "name": "cabin v1",
      "preset": "cabin",
      "version_tag": "v1",
      "params": {...},
      "created": "2025-12-18T10:11:52",
      "parent_id": "m_..." | null,
      "glb": "absolute/path.glb",
      "manifest": "absolute/path.json" | "",
      "thumbnail": "absolute/path.png" | "",
      "verdict": null,
      "source": "workshop" | "imported",
      "note": "",
      "missing": false
    }
"""
from __future__ import annotations

import json
import os
import random
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

MODEL_EXTS = {
    ".stl", ".obj", ".glb", ".gltf", ".fbx",
    ".3mf", ".ply", ".dae", ".step", ".stp", ".iges", ".igs", ".scad", ".blend"
}


def _new_id() -> str:
    return f"m_{int(time.time())}_{random.randint(1000, 9999):04d}"


class ModelRegistry:
    """Append-friendly JSON registry stored as <models_dir>/models.json."""

    def __init__(self, models_dir: Path | str):
        self.models_dir = Path(models_dir)
        self.path = self.models_dir / "models.json"
        self._lock = threading.Lock()
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self._entries: List[Dict[str, Any]] = []
        self._load()

    # ---- persistence -------------------------------------------------

    def _load(self) -> None:
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            if isinstance(raw, list):
                self._entries = [e for e in raw if isinstance(e, dict) and e.get("id")]
        except (OSError, ValueError):
            self._entries = []

    def save(self) -> None:
        with self._lock:
            tmp = self.path.with_suffix(".json.tmp")
            try:
                tmp.write_text(json.dumps(self._entries, indent=2), encoding="utf-8")
                os.replace(tmp, self.path)
            except OSError:
                try:
                    if tmp.exists():
                        tmp.unlink()
                except OSError:
                    pass

    def reload(self) -> None:
        """Re-read the file — the workshop thread may have added cards."""
        self._load()

    # ---- recording ---------------------------------------------------

    def record_build(self, name: str, preset: str, params: Dict[str, Any],
                     glb_path: str | Path, manifest_path: str | Path = "",
                     version_tag: str = "v1", parent_id: Optional[str] = None,
                     note: str = "") -> Dict[str, Any]:
        entry = {
            "id": _new_id(),
            "name": str(name),
            "preset": str(preset),
            "version_tag": str(version_tag),
            "params": dict(params or {}),
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "parent_id": parent_id,
            "glb": str(Path(glb_path).resolve()),
            "manifest": str(Path(manifest_path).resolve()) if manifest_path else "",
            "thumbnail": "",
            "verdict": None,
            "source": "workshop",
            "note": str(note or ""),
            "missing": False,
        }
        self._entries.append(entry)
        self.save()
        return entry

    def record_import(self, file_path: str | Path) -> Optional[Dict[str, Any]]:
        path = Path(file_path)
        if path.suffix.lower() not in MODEL_EXTS or not path.is_file():
            return None
        if self.find_by_glb(path):
            return None
        entry = {
            "id": _new_id(),
            "name": path.stem,
            "preset": "",
            "version_tag": "",
            "params": {},
            "created": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(path.stat().st_mtime)),
            "parent_id": None,
            "glb": str(path.resolve()),
            "manifest": "",
            "thumbnail": "",
            "verdict": None,
            "source": "imported",
            "note": "imported from models folder",
            "missing": False,
        }
        self._entries.append(entry)
        self.save()
        return entry

    def adopt_orphans(self) -> int:
        """Register model files on disk that have no card yet (old toys)."""
        added = 0
        for root, _dirs, files in os.walk(self.models_dir):
            for fname in files:
                if Path(fname).suffix.lower() in MODEL_EXTS:
                    if self.record_import(os.path.join(root, fname)):
                        added += 1
        return added

    # ---- lookups -----------------------------------------------------

    def all(self) -> List[Dict[str, Any]]:
        return list(self._entries)

    def get(self, entry_id: str) -> Optional[Dict[str, Any]]:
        for e in self._entries:
            if e.get("id") == entry_id:
                return e
        return None

    def find_by_glb(self, glb_path: str | Path) -> Optional[Dict[str, Any]]:
        try:
            target = str(Path(glb_path).resolve()).lower()
        except OSError:
            return None
        for e in self._entries:
            if str(e.get("glb", "")).lower() == target:
                return e
        return None

    def set_thumbnail(self, entry_id: str, thumbnail_path: str | Path) -> None:
        entry = self.get(entry_id)
        if entry is not None:
            entry["thumbnail"] = str(Path(thumbnail_path))
            self.save()

    def set_verdict(self, entry_id: str, verdict: Optional[str]) -> None:
        entry = self.get(entry_id)
        if entry is not None:
            entry["verdict"] = verdict
            self.save()

    def set_parent(self, entry_id: str, parent_id: Optional[str]) -> bool:
        entry = self.get(entry_id)
        if entry is None or entry_id == parent_id:
            return False
        if parent_id is not None and self.get(parent_id) is None:
            return False
        entry["parent_id"] = parent_id
        self.save()
        return True

    def mark_missing(self) -> None:
        """Flag cards whose file disappeared (rows gray out, nothing crashes)."""
        changed = False
        for e in self._entries:
            gone = not os.path.isfile(str(e.get("glb", "")))
            if bool(e.get("missing")) != gone:
                e["missing"] = gone
                changed = True
        if changed:
            self.save()

    # ---- views ---------------------------------------------------------

    def search(self, query: str = "") -> List[Dict[str, Any]]:
        q = (query or "").strip().lower()
        if not q:
            return sorted(
                self._entries,
                key=lambda e: str(e.get("created", "")),
                reverse=True,
            )
        matches = []
        for e in self._entries:
            haystack = " ".join([
                str(e.get("name", "")),
                str(e.get("preset", "")),
                str(e.get("note", "")),
                json.dumps(e.get("params") or {}, sort_keys=True),
            ]).lower()
            if q in haystack:
                matches.append(e)
        return sorted(matches, key=lambda e: str(e.get("created", "")), reverse=True)

    def lineage(self, entry_id: str) -> List[Dict[str, Any]]:
        """Chain from the family root down to this entry (v1, v2, ...)."""
        chain: List[Dict[str, Any]] = []
        current = self.get(entry_id)
        seen = set()
        while current is not None and current.get("id") not in seen:
            seen.add(current["id"])
            chain.append(current)
            current = self.get(current.get("parent_id")) if current.get("parent_id") else None
        chain.reverse()
        return chain

    def families(self) -> List[Dict[str, Any]]:
        """Nested family tree: roots newest-first, children oldest-first."""
        children: Dict[str, List[Dict[str, Any]]] = {}
        roots: List[Dict[str, Any]] = []
        for e in self._entries:
            parent = e.get("parent_id")
            if parent and self.get(parent) is not None:
                children.setdefault(parent, []).append(e)
            else:
                roots.append(e)
        for group in children.values():
            group.sort(key=lambda e: str(e.get("created", "")))
        roots.sort(key=lambda e: str(e.get("created", "")), reverse=True)

        def node(entry: Dict[str, Any]) -> Dict[str, Any]:
            return {
                "entry": entry,
                "children": [node(c) for c in children.get(entry["id"], [])],
            }

        return [node(r) for r in roots]

    def version_number(self, entry_id: str) -> int:
        return len(self.lineage(entry_id))
