"""Active crypt export and helpers for immutable, completed dataset versions."""
from pathlib import Path
import hashlib
import json


CAP_DATASET_NAME = 'degree_16_smoothed_repaired'


def default_cap_dataset(data_root=None):
    """Location shared by export scripts and inspection notebooks."""
    if data_root is None:
        data_root = Path(__file__).resolve().parents[4] / 'NicoleData'
    return Path(data_root) / 'CryptCaps' / CAP_DATASET_NAME


def file_sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def stored_reuse_source(output):
    """Retain the provenance of a resumed export, including partial exports."""
    path = Path(output) / 'settings.json'
    if not path.exists():
        return None
    return json.loads(path.read_text()).get('reused_export', {}).get('path')


def completed_export(output, expected, *, completion='complete.json'):
    """Validate requested inputs before reusing a finished export without writes.

    In particular, do not reorder a completed manifest: downstream sidecars and
    prepared arrays fingerprint its bytes. Changed inputs need a new version.
    """
    output = Path(output)
    if not (output / completion).exists():
        return None
    settings = json.loads((output / 'settings.json').read_text())
    expected = json.loads(json.dumps(expected))  # tuples and Paths supplied as strings
    changed = [key for key, value in expected.items() if settings.get(key) != value]
    if changed:
        raise ValueError(f'Export inputs changed ({", ".join(changed)}); use a new output directory')
    if not (output / ('conditions.csv' if completion == 'complete.json' and 'condition_sha256' in settings else 'manifest.csv')).exists():
        raise ValueError(f'Incomplete export: {output}')
    return json.loads((output / completion).read_text())
