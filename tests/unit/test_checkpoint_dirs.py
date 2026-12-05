import os
import stat

import pytest

from molt.trainer.fsdp import checkpoint_dirs as dirs


def test_new_nested_directories_preserve_shared_group(tmp_path):
    tmp_path.chmod(0o2775)
    target = tmp_path / 'state' / 'best0' / 'model'
    dirs.prepare_checkpoint_directories(target)
    for p in [target, target.parent, target.parent.parent]:
        assert p.stat().st_gid == tmp_path.stat().st_gid
        assert p.stat().st_mode & stat.S_ISGID
    dirs.prepare_checkpoint_directories(target)


def test_negative_stat_cache_after_eexist(tmp_path, monkeypatch):
    target = tmp_path / 'existing'
    target.mkdir()
    original = os.stat
    misses = []
    def delayed(path, *args, **kwargs):
        if os.fspath(path) == str(target) and len(misses) < 2:
            misses.append(True)
            raise FileNotFoundError(path)
        return original(path, *args, **kwargs)
    monkeypatch.setattr(dirs.os, 'stat', delayed)
    dirs.prepare_checkpoint_directories(target, timeout=1)
    assert len(misses) == 2


def test_regular_file_is_not_silently_accepted(tmp_path):
    target = tmp_path / 'file'
    target.write_text('keep')
    with pytest.raises(RuntimeError, match='NotADirectoryError'):
        dirs.prepare_checkpoint_directories(target)
    assert target.read_text() == 'keep'


def test_visibility_wait_is_bounded(tmp_path):
    with pytest.raises(TimeoutError):
        dirs._wait_directory(tmp_path / 'absent', 0)


def test_permission_failure_propagated(tmp_path, monkeypatch):
    def denied(*args):
        raise PermissionError('denied')
    monkeypatch.setattr(dirs, '_create_directory', denied)
    with pytest.raises(RuntimeError, match='PermissionError'):
        dirs.prepare_checkpoint_directories(tmp_path / 'new')


def test_file_visibility_retries_stale_negative_cache(tmp_path, monkeypatch):
    import builtins
    target = tmp_path / '.metadata'
    target.write_bytes(b'checkpoint metadata')
    original = builtins.open
    misses = []
    def delayed(path, *args, **kwargs):
        if path == target and not misses:
            misses.append(True)
            raise FileNotFoundError(path)
        return original(path, *args, **kwargs)
    monkeypatch.setattr(builtins, 'open', delayed)
    dirs.wait_checkpoint_files(target, timeout=1)
    assert misses


def test_missing_file_times_out(tmp_path):
    with pytest.raises(RuntimeError, match='TimeoutError'):
        dirs.wait_checkpoint_files(tmp_path / 'missing', timeout=0)
