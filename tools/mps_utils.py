#---------------------------------------------------------------------------------------#
# LaneSegNet: Map Learning with Lane Segment Perception for Autonomous Driving          #
# Source code: https://github.com/OpenDriveLab/LaneSegNet                               #
# Copyright (c) OpenDriveLab. All rights reserved.                                      #
#---------------------------------------------------------------------------------------#
"""Small helpers for single-device training on Apple Silicon (MPS).

``mmdet3d.apis.train_model`` wraps the model in ``MMDataParallel``, which is
CUDA-only. This module provides the two pieces that path needs:

* :class:`DeviceDataParallel`: unwraps ``DataContainer``, moves every tensor to
  the target device, and keeps the checkpoint keys identical to the wrapped
  model (``state_dict`` returns CPU tensors);
* :func:`batch_processor` / :func:`parse_losses`: the loss-dict aggregation that
  ``mmdet``'s ``train_detector`` normally supplies;
* :class:`GradAccumHook` and :class:`MpsEvalHook`: gradient accumulation and an
  evaluation hook that do not depend on CUDA.

``PYTORCH_ENABLE_MPS_FALLBACK=1`` is set before ``torch`` is imported, so an op
without an MPS kernel falls back to CPU instead of aborting. It is only a
safety net: the edge config (GridSample view transform, anchor decoder) is
designed to avoid the known gaps.
"""

import os

# Must be set before `import torch` to take effect.
os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')

import torch
import torch.nn as nn
from mmcv.parallel import DataContainer
from mmcv.runner import Hook


# --------------------------------------------------------------------------- #
# Device / data movement
# --------------------------------------------------------------------------- #
def resolve_device(requested=None):
    """Return ``mps`` when available, else ``cpu`` (or an explicit device)."""
    if requested:
        return torch.device(requested)
    if getattr(torch.backends, 'mps', None) is not None \
            and torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def move_to_device(obj, device):
    """Recursively unwrap ``DataContainer`` and move tensors to ``device``.

    ``img_metas`` is a list of dicts of numpy values; it is left untouched.
    """
    if isinstance(obj, DataContainer):
        obj = obj.data
    if torch.is_tensor(obj):
        return obj.to(device)
    if isinstance(obj, dict):
        return {k: move_to_device(v, device) for k, v in obj.items()}
    if isinstance(obj, list):
        return [move_to_device(v, device) for v in obj]
    if isinstance(obj, tuple):
        return tuple(move_to_device(v, device) for v in obj)
    return obj


class DeviceDataParallel(nn.Module):
    """Single-device replacement for ``MMDataParallel`` (MPS / CPU).

    The wrapper deliberately exposes the wrapped model's ``state_dict`` keys
    (no ``module.`` prefix) and converts tensors to CPU, so a checkpoint can be
    moved to CUDA later with ``map_location='cpu'``.
    """

    def __init__(self, module, device):
        super().__init__()
        self.module = module
        self.device = torch.device(device)

    def forward(self, *args, **kwargs):
        args = move_to_device(args, self.device)
        kwargs = move_to_device(kwargs, self.device)
        return self.module(*args, **kwargs)

    def state_dict(self, *args, **kwargs):
        state = self.module.state_dict(*args, **kwargs)
        return {k: (v.detach().cpu() if torch.is_tensor(v) else v)
                for k, v in state.items()}

    def load_state_dict(self, state_dict, strict=True):
        # Official mmcv checkpoints saved through MMDataParallel may carry a
        # ``module.`` prefix; strip it so the same file loads here and on CUDA.
        if state_dict and all(k.startswith('module.') for k in state_dict):
            state_dict = {k[len('module.'):]: v for k, v in state_dict.items()}
        return self.module.load_state_dict(state_dict, strict=strict)

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.module, name)


# --------------------------------------------------------------------------- #
# Loss aggregation (the part mmdet's train_detector normally provides)
# --------------------------------------------------------------------------- #
def parse_losses(losses):
    """Sum a dict of losses and return ``(total_loss, log_vars)``.

    Mirrors ``mmdet.apis.train.parse_losses`` for the single-device case:
    tensor losses are averaged, scalar losses are kept as-is, and the total is
    their sum. The model's ``forward_train`` returns a dict of named losses
    (``lane_head.loss_lane_cls`` etc.), not a single ``loss`` key.
    """
    log_vars = []
    for name, value in losses.items():
        if torch.is_tensor(value):
            log_vars.append((name, value.mean()))
        else:
            log_vars.append((name, value))
    if not log_vars:
        raise ValueError('the model returned no losses')
    loss = sum(v for _, v in log_vars)
    log_vars = {name: float(v) for name, v in log_vars}
    return loss, log_vars


def batch_processor(model, data, train_mode=True, **kwargs):
    """``mmcv`` batch processor: forward, aggregate losses, count samples."""
    losses = model(**data)
    loss, log_vars = parse_losses(losses)
    num_samples = 1
    img = data.get('img', None)
    if img is not None:
        x = img.data if isinstance(img, DataContainer) else img
        if torch.is_tensor(x):
            num_samples = int(x.size(0))
    return dict(loss=loss, log_vars=log_vars, num_samples=num_samples)


# --------------------------------------------------------------------------- #
# Hooks
# --------------------------------------------------------------------------- #
class GradAccumHook(Hook):
    """Gradient accumulation with optional clipping, device-agnostic.

    ``cumulative_iters=8`` with ``samples_per_gpu=1`` matches the official
    8-GPU x 1-sample recipe. The partial tail at epoch end is flushed so no
    gradients leak into the next epoch.
    """

    def __init__(self, cumulative_iters=1, grad_clip=None):
        if cumulative_iters < 1:
            raise ValueError('cumulative_iters must be >= 1')
        self.cumulative_iters = int(cumulative_iters)
        self.grad_clip = grad_clip
        self._count = 0

    def after_train_iter(self, runner):
        loss = runner.outputs['loss'] / self.cumulative_iters
        loss.backward()
        self._count += 1
        if self._count >= self.cumulative_iters:
            self._step(runner)
            self._count = 0

    def after_train_epoch(self, runner):
        if self._count:
            self._step(runner)
            self._count = 0

    def _step(self, runner):
        if self.grad_clip:
            torch.nn.utils.clip_grad_norm_(runner.model.parameters(),
                                           **self.grad_clip)
        runner.optimizer.step()
        runner.optimizer.zero_grad()


@torch.no_grad()
def inference(model, dataloader):
    """Run ``forward_test`` over a dataloader and return the result list."""
    was_training = model.training
    model.eval()
    results = []
    for data in dataloader:
        result = model(return_loss=False, **data)
        results.extend(result)
    if was_training:
        model.train()
    return results


class FreezeBNHook(Hook):
    """Keep every ``BatchNorm2d`` in eval mode during training.

    With ``samples_per_gpu=1`` the FPN/ConstantBEV batch statistics are noisy.
    The backbone is already ``norm_eval=True``; this hook extends the same
    treatment to the rest of the model. Call it only when doing small-batch
    local training and when the pretrained running stats are trustworthy.
    """

    def before_train_epoch(self, runner):
        for m in runner.model.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()


class MpsEvalHook(Hook):
    """Evaluate every ``interval`` epochs and log the metrics.

    Uses the dataset's own ``evaluate`` (OpenLane-V2 for this repo), so it does
    not depend on mmdet's ``single_gpu_test`` / ``MMDataParallel``.
    """

    def __init__(self, dataloader, interval=1, logger=None):
        self.dataloader = dataloader
        self.interval = int(interval)
        self.logger = logger

    def after_train_epoch(self, runner):
        if (runner.epoch + 1) % self.interval != 0:
            return
        try:
            results = inference(runner.model, self.dataloader)
            metrics = self.dataloader.dataset.evaluate(
                results, logger=runner.logger)
            runner.logger.info('Evaluation after epoch %d: %s'
                               % (runner.epoch + 1, metrics))
        except Exception as exc:  # evaluation must not kill a long run
            runner.logger.error('Evaluation failed after epoch %d: %s: %s'
                                % (runner.epoch + 1, type(exc).__name__, exc))
