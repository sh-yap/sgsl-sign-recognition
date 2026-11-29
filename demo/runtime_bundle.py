"""Integrity checks for the portable website assets included with the source."""
from functools import lru_cache
import json
from pathlib import Path

from scripts.experiments.sgsl_adaptation_common import sha256_file

RUNTIME = Path(__file__).resolve().parents[1] / 'artifacts/runtime/sgsl_v3'


@lru_cache(maxsize=1)
def runtime_manifest():
    try:
        manifest = json.loads((RUNTIME / 'bundle.json').read_text(encoding='utf-8'))
        if manifest['format'] != 'sgsl_website_runtime_v1' or len(set(manifest['checkpoints'])) != 6:
            raise ValueError('Invalid website bundle format or ensemble membership')
        for rel, digest in manifest['files'].items():
            path = (RUNTIME / rel).resolve()
            if not path.is_relative_to(RUNTIME.resolve()) or not path.is_file() or sha256_file(path) != digest:
                raise ValueError(f'Missing or corrupt website artifact: {rel}')
        for rel in manifest['checkpoints']:
            if rel not in manifest['files'] or str(Path(rel).with_name('complete.json')).replace('\\', '/') not in manifest['files']:
                raise ValueError('Ensemble member is absent from bundle inventory')
        return manifest
    except (OSError, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError('Website bundle is missing or invalid. Restore artifacts/runtime/sgsl_v3 from the submission.') from exc
