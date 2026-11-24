import json

import pytest

from organograph.crypt_morphology.dataset_paths import completed_export, stored_reuse_source


def test_completed_export_preserves_manifest_and_checks_inputs(tmp_path):
    settings = dict(config={'offsets': [-.1, .1]}, source_manifest_sha256='repaired',
                    reused_export={'path': '/original'})
    (tmp_path/'settings.json').write_text(json.dumps(settings))
    (tmp_path/'manifest.csv').write_text('sample_id,status\na,ok\n')
    (tmp_path/'complete.json').write_text('{"samples": 1}')
    before = (tmp_path/'manifest.csv').stat().st_mtime_ns
    assert completed_export(tmp_path, dict(config={'offsets': (-.1, .1)},
                                          source_manifest_sha256='repaired')) == {'samples': 1}
    assert (tmp_path/'manifest.csv').stat().st_mtime_ns == before
    assert stored_reuse_source(tmp_path) == '/original'
    with pytest.raises(ValueError, match='inputs changed'):
        completed_export(tmp_path, dict(source_manifest_sha256='old'))
    (tmp_path/'manifest.csv').unlink()
    with pytest.raises(ValueError, match='Incomplete export'):
        completed_export(tmp_path, {})


def test_partial_export_remains_resumable(tmp_path):
    (tmp_path/'settings.json').write_text('{"reused_export": {"path": "/original"}}')
    assert completed_export(tmp_path, {}) is None
    assert stored_reuse_source(tmp_path) == '/original'
