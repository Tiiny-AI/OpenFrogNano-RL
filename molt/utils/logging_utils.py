# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Adapted from SkyPilot
# https://github.com/skypilot-org/skypilot/blob/86dc0f6283a335e4aa37b3c10716f90999f48ab6/sky/sky_logging.py
# Copyright (c) SkyPilot authors, licensed under the Apache License, Version 2.0.
"""Logging configuration for molt."""

import logging
import os
import sys
from typing import Any, Dict

_FORMAT = "%(levelname)s %(asctime)s %(filename)s:%(lineno)d] %(message)s"
_DATE_FORMAT = "%m-%d %H:%M:%S"


class NewLineFormatter(logging.Formatter):
    """Adds logging prefix to newlines to align multi-line messages."""

    def format(self, record):
        msg = logging.Formatter.format(self, record)
        if record.message != "":
            parts = msg.split(record.message)
            msg = msg.replace("\n", "\r\n" + parts[0])
        return msg


_root_logger = logging.getLogger("molt")
_default_handler = None


def _setup_logger():
    _root_logger.setLevel(logging.DEBUG)
    global _default_handler
    if _default_handler is None:
        _default_handler = logging.StreamHandler(sys.stdout)
        _default_handler.flush = sys.stdout.flush  # type: ignore
        _default_handler.setLevel(logging.INFO)
        _root_logger.addHandler(_default_handler)
    fmt = NewLineFormatter(_FORMAT, datefmt=_DATE_FORMAT)
    _default_handler.setFormatter(fmt)
    # Setting this will avoid the message
    # being propagated to the parent logger.
    _root_logger.propagate = False


# The logger is initialized when the module is imported.
# This is thread-safe as the module is only imported once,
# guaranteed by the Python GIL.
_setup_logger()


def init_logger(name: str):
    # Use the same settings as above for root logger
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)
    logger.addHandler(_default_handler)
    logger.propagate = False
    return logger


def wandb_config(value):
    """Convert CLI namespaces to dicts and redact credentials before upload."""
    if hasattr(value, "__dict__"):
        value = vars(value)
    if isinstance(value, dict):
        return {
            k: "[REDACTED]" if k.lower() in {"key", "api_key", "token", "password", "secret"} else wandb_config(v)
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [wandb_config(v) for v in value]
    return value


def init_wandb(args):
    import wandb

    # The SDK reads WANDB_API_KEY/netrc itself. Retain legacy CLI keys, but
    # offline and disabled runs must never attempt authentication.
    if args.logger.wandb.key and os.environ.get("WANDB_MODE", "online") not in {"offline", "disabled"}:
        wandb.login(key=args.logger.wandb.key)
    wandb.init(
        entity=args.logger.wandb.org,
        project=args.logger.wandb.project,
        group=args.logger.wandb.group,
        name=args.logger.wandb.run_name,
        id=os.environ.get("WANDB_RUN_ID"),
        config=wandb_config(args),
        reinit=True,
    )
    for phase in ("train", "eval"):
        wandb.define_metric(f"{phase}/global_step")
        wandb.define_metric(f"{phase}/*", step_metric=f"{phase}/global_step", step_sync=True)
    return wandb


class WandbLogger:
    """Handle wandb setup and training-time logging."""

    def __init__(self, args) -> None:
        wandb = init_wandb(args)
        self.handle = wandb
        self.samples_table = wandb.Table(columns=["global_step", "text", "reward"])
        self._samples_upload_disabled = False
        self._samples_upload_failures = 0

    def log_train(self, global_step: int, logs_dict: Dict[str, Any]) -> None:
        logs_dict = dict(logs_dict)

        generated_samples = logs_dict.pop("generated_samples", None)
        if generated_samples and not self._samples_upload_disabled:
            try:
                # Copy rows so a failed upload cannot mutate the last successful table.
                new_table = self.handle.Table(
                    columns=self.samples_table.columns, data=list(self.samples_table.data)
                )
                new_table.add_data(global_step, *generated_samples)
                self.handle.log({"train/generated_samples": new_table})
                self.samples_table = new_table
                self._samples_upload_failures = 0
            except Exception as exc:
                # Sample artifacts are optional. Retry on subsequent training steps,
                # never in a blocking loop; stop after three consecutive failures.
                self._samples_upload_failures += 1
                self._samples_upload_disabled = self._samples_upload_failures >= 3
                logging.getLogger(__name__).warning(
                    "W&B sample table upload failed at training step %s (%s), consecutive failures %s/3; "
                    "%s. Training and scalar logging continue.",
                    global_step, type(exc).__name__, self._samples_upload_failures,
                    "disabling sample table uploads for this run" if self._samples_upload_disabled
                    else "will retry sample upload on a subsequent training step",
                )

        metrics = {k: v for k, v in logs_dict.items() if v is not None}
        logs = {"train/%s" % k: v for k, v in {**metrics, "global_step": global_step}.items()}
        self.handle.log(logs)

    def log_eval(self, global_step: int, logs_dict: Dict[str, Any]) -> None:
        logs_dict = dict(logs_dict)

        metrics = {k: v for k, v in logs_dict.items() if v is not None}
        logs = {"eval/%s" % k: v for k, v in {**metrics, "global_step": global_step}.items()}
        self.handle.log(logs)

    def close(self) -> None:
        self.handle.finish()


class TensorboardLogger:
    """Handle tensorboard setup and training-time logging."""

    def __init__(self, args) -> None:
        from torch.utils.tensorboard import SummaryWriter

        os.makedirs(args.logger.tensorboard_dir, exist_ok=True)
        log_dir = os.path.join(args.logger.tensorboard_dir, args.logger.wandb.run_name)
        self.writer = SummaryWriter(log_dir=log_dir)

    def log_train(self, global_step: int, logs_dict: Dict[str, Any]) -> None:
        generated_samples = logs_dict.get("generated_samples")
        for k, v in logs_dict.items():
            if k == "generated_samples" and v is not None:
                text, reward = generated_samples
                formatted_text = f"Sample:\n{text}\n\nReward: {reward:.4f}"
                self.writer.add_text("train/generated_samples", formatted_text, global_step)
            elif v is not None:
                self.writer.add_scalar(f"train/{k}", v, global_step)

    def log_eval(self, global_step: int, logs_dict: Dict[str, Any]) -> None:
        for k, v in logs_dict.items():
            if v is not None:
                self.writer.add_scalar(f"eval/{k}", v, global_step)

    def close(self) -> None:
        self.writer.close()
