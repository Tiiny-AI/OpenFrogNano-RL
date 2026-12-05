"""Durable final-evaluation artifacts, independent of live Ray object references."""
import copy
import grp
import json
import os
from pathlib import Path
import tempfile

import torch


def atomic_write(path, writer):
    path = Path(path)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.' + path.name, delete=False) as stream:
            temporary = Path(stream.name)
            writer(stream)
        os.chown(temporary, -1, grp.getgrnam('users').gr_gid)
        temporary.chmod(0o664)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def write_json(path, document):
    atomic_write(path, lambda stream: stream.write(
        (json.dumps(document, ensure_ascii=False, allow_nan=False, indent=2) + '\n').encode()))


def write_samples(path, samples):
    # Runner-owned ObjectRefs expire after the run. Persist CPU tensors now.
    materialized = [copy.copy(sample).reload().to_device('cpu') for sample in samples]
    atomic_write(path, lambda stream: torch.save(materialized, stream))
