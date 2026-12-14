import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, Optional, Tuple


def resolve_blender_exe(explicit_exe: Optional[str] = None) -> Optional[str]:
    candidate = explicit_exe or os.getenv("BLENDER_EXE") or shutil.which("blender")
    if candidate and Path(candidate).is_file():
        return str(Path(candidate).resolve())
    return None


def make_blender_external_builder(
    worker_script: Path,
    blender_exe: Optional[str] = None,
    timeout_sec: int = 45,
):
    """Return an external_builder(shape_type, safe_name, models_dir, spec) -> (glb_path, manifest_path)."""
    resolved_exe = resolve_blender_exe(blender_exe)

    def _builder(
        shape_type: str,
        safe_name: str,
        models_dir: Path,
        spec: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Optional[str], Optional[str]]:
        if not resolved_exe or not worker_script.is_file():
            return None, None

        out_dir = Path(models_dir).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        out_glb = out_dir / f"{safe_name}.glb"
        out_manifest = out_dir / f"{safe_name}.json"
        spec_file = out_dir / f"{safe_name}_blender_spec.json"

        payload = {
            "shape_type": shape_type,
            "name": safe_name,
            "spec": spec or {},
        }
        spec_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        try:
            proc = subprocess.run(
                [
                    resolved_exe,
                    "--background",
                    "--python-exit-code",
                    "1",
                    "--python",
                    str(worker_script.resolve()),
                    "--",
                    str(spec_file),
                    str(out_glb),
                    str(out_manifest),
                ],
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return None, None

        if proc.returncode != 0 or not out_glb.is_file() or out_glb.stat().st_size == 0:
            return None, None

        return str(out_glb), str(out_manifest) if out_manifest.is_file() else None

    return _builder