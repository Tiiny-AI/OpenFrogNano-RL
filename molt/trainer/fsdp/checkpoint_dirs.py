"""Collective directory preparation for shared, metadata-cached filesystems."""

import os
import stat
import time

import torch.distributed as dist


def _wait_directory(path, deadline):
    while True:
        try:
            mode = os.stat(path).st_mode
        except FileNotFoundError:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Checkpoint directory not visible: {path}")
            time.sleep(0.05)
            continue
        if not stat.S_ISDIR(mode):
            raise NotADirectoryError(path)
        return


def _create_directory(path, deadline):
    parent = os.path.dirname(path)
    if parent != path:
        _create_directory(parent, deadline)
    try:
        os.mkdir(path)
    except FileExistsError:
        # EEXIST and a negative stat cache can coexist on fuse.pfs.
        _wait_directory(path, deadline)
        return
    parent_stat = os.stat(parent)
    if parent_stat.st_mode & stat.S_ISGID:
        # fuse.pfs does not reliably inherit setgid. Only adjust new dirs.
        os.chown(path, -1, parent_stat.st_gid)
        os.chmod(path, stat.S_IMODE(os.stat(path).st_mode) | stat.S_ISGID)


def prepare_checkpoint_directories(*paths, timeout=30.0):
    """One writer; all ranks confirm visibility before entering DCP collectives.

    All ranks must call with the same paths. Ordinary I/O failures are exchanged
    before any rank raises, so peers do not enter the next save collective alone.
    A process death is still handled by the process group's own timeout.
    """
    paths = tuple(os.path.abspath(os.fspath(p)) for p in paths)
    distributed = dist.is_initialized()
    rank = dist.get_rank() if distributed else 0
    error = None
    if rank == 0:
        try:
            deadline = time.monotonic() + timeout
            for path in paths:
                _create_directory(path, deadline)
        except Exception as exc:
            error = f"Checkpoint directory creation failed: {type(exc).__name__}: {exc}"
    if distributed:
        result = [error]
        dist.broadcast_object_list(result, src=0)
        error = result[0]
    if error:
        raise RuntimeError(error)
    try:
        deadline = time.monotonic() + timeout
        for path in paths:
            _wait_directory(path, deadline)
    except Exception as exc:
        error = f"rank {rank}: {type(exc).__name__}: {exc}"
    errors = [error]
    if distributed:
        errors = [None] * dist.get_world_size()
        dist.all_gather_object(errors, error)
    if any(errors):
        raise RuntimeError(f"Checkpoint directory visibility failed: {errors}")


def wait_checkpoint_files(*paths, timeout=30.0):
    """Publish control files on every rank before save returns or load begins."""
    error = None
    try:
        deadline = time.monotonic() + timeout
        for path in paths:
            while True:
                try:
                    with open(path, 'rb') as stream:
                        stream.read(1)
                    break
                except FileNotFoundError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"Checkpoint file not visible: {path}")
                    time.sleep(0.05)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    errors = [error]
    if dist.is_initialized():
        errors = [None] * dist.get_world_size()
        dist.all_gather_object(errors, error)
    if any(errors):
        raise RuntimeError(f"Checkpoint file visibility failed: {errors}")
