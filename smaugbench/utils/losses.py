"""
Losses used by the custom trainers of smaugbench/trainers.

    DC_and_Focal_loss          Dice + lambda * focal loss (Lin et al., 2017), the DiceFocal loss of
                               "Loss odyssey in medical image segmentation" (Ma et al., MedIA 2021).
    size_based_class_weights   Cross-entropy class weights from the structure sizes of
                               dataset_statistics.json (written by smaugbench_dataset_stats).
    DC_SkelRecall_and_CE_loss  Dice + CE + Skeleton Recall (Kirchhoff et al., ECCV 2024) on a subset of
                               (tubular) classes.

All of them expect, like the nnU-Net losses, logits `net_output` [B, C, *spatial] and a label map
`target` [B, 1, *spatial], and are wrapped for deep supervision with `wrap_deep_supervision`.
"""

import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from nnunetv2.training.loss.deep_supervision import DeepSupervisionWrapper
from nnunetv2.training.loss.dice import MemoryEfficientSoftDiceLoss
from nnunetv2.training.loss.robust_ce_loss import RobustCrossEntropyLoss
from nnunetv2.utilities.helpers import softmax_helper_dim1
from torch import nn


def wrap_deep_supervision(trainer, loss):
    """Same deep-supervision weighting as nnUNetTrainer._build_loss."""
    if not trainer.enable_deep_supervision:
        return loss
    deep_supervision_scales = trainer._get_deep_supervision_scales()
    # Each output gets a weight that halves with the resolution; the lowest one is not used
    weights = np.array([1 / (2 ** i) for i in range(len(deep_supervision_scales))])
    # DDP complains about unused parameters with a zero weight (see nnUNetTrainer._build_loss)
    weights[-1] = 1e-6 if trainer.is_ddp else 0
    return DeepSupervisionWrapper(loss, weights / weights.sum())


def dice_kwargs(trainer):
    """Soft Dice settings of the default nnU-Net loss."""
    return {'batch_dice': trainer.configuration_manager.batch_dice, 'smooth': 1e-5, 'do_bg': False, 'ddp': trainer.is_ddp}


def _split_ignore(target, ignore_label):
    """(target for the Dice, loss mask, any labelled voxel) as in nnU-Net DC_and_CE_loss."""
    if ignore_label is None:
        return target, None, True
    assert target.shape[1] == 1, 'ignore label is not implemented for one hot encoded targets'
    mask = target != ignore_label
    return torch.where(mask, target, 0), mask, bool(mask.any())


# --- DiceFocal ----------------------------------------------------------------------


class FocalLoss(nn.Module):
    """Multi-class focal loss: mean over voxels of -(1 - p_t)^gamma * log(p_t) (no alpha)."""

    def __init__(self, gamma=2.0, ignore_index=None):
        super().__init__()
        self.gamma = gamma
        self.ignore_index = ignore_index

    def forward(self, logits, target):
        if target.ndim == logits.ndim:
            target = target[:, 0]
        target = target.long()
        valid = None if self.ignore_index is None else target != self.ignore_index
        if valid is not None:
            target = torch.where(valid, target, 0)
        # float32: log-probabilities of the true class only, the full log-softmax is not kept
        logpt = F.log_softmax(logits.float(), dim=1).gather(1, target[:, None])[:, 0]
        loss = -((1 - logpt.exp()).clamp_min(0) ** self.gamma) * logpt
        if valid is None:
            return loss.mean()
        return (loss * valid).sum() / valid.sum().clamp_min(1)


class DC_and_Focal_loss(nn.Module):
    """weight_dice * soft Dice + weight_focal * focal loss."""

    def __init__(self, soft_dice_kwargs, gamma=2.0, weight_focal=1.0, weight_dice=1.0, ignore_label=None):
        super().__init__()
        self.weight_focal = weight_focal
        self.weight_dice = weight_dice
        self.ignore_label = ignore_label
        self.focal = FocalLoss(gamma=gamma, ignore_index=ignore_label)
        self.dc = MemoryEfficientSoftDiceLoss(apply_nonlin=softmax_helper_dim1, **soft_dice_kwargs)

    def forward(self, net_output, target):
        target_dice, mask, has_labels = _split_ignore(target, self.ignore_label)
        dc_loss = self.dc(net_output, target_dice, loss_mask=mask) if self.weight_dice != 0 else 0
        focal_loss = self.focal(net_output, target) if self.weight_focal != 0 and has_labels else 0
        return self.weight_focal * focal_loss + self.weight_dice * dc_loss


# --- size-based class weights -------------------------------------------------------


def size_based_class_weights(stats_path, labels, split='TRAINING', exponent=0.5, clip=(0.2, 5.0)):
    """Cross-entropy weight of every class from dataset_statistics.json.

    The size of a class is its expected number of voxels per image, frequency x mean n_voxels,
    so that a large structure often out of the field of view still counts as rare:

        w_c = clip((median_c' E_c' / E_c) ** exponent, *clip)

    The median is taken over the foreground classes present in `split`. The background, larger
    than any structure, gets the lower bound; classes never present in `split` get 1 (they never
    appear in the target, so their weight has no effect). The clip bounds the weight of rare and
    tiny structures (e.g. kidney cysts), whose over-weighting causes false positives.

    labels: class values in the order of the network output channels (label_manager.all_labels).
    Returns (weights as a float32 numpy array, {label value: (name, E_c, w_c)}).
    """
    if not os.path.isfile(stats_path):
        raise FileNotFoundError(
            f'{stats_path} not found: run smaugbench_dataset_stats on the preprocessed dataset first '
            '(scripts/prepare_datasets.sh does it for newly prepared datasets).')
    with open(stats_path) as f:
        structures = json.load(f)['splits'][split]['structures']

    expected = {}
    for name, s in structures.items():
        freq, n_vox = s['frequency']['mean'], s['size']['n_voxels']['mean']
        expected[int(s['label'])] = (name, freq * n_vox if freq and n_vox else None)
    present = [e for _, e in expected.values() if e]
    if not present:
        raise ValueError(f'No structure present in the {split} split of {stats_path}')
    median = float(np.median(present))

    weights, info = np.ones(len(labels), dtype=np.float32), {}
    for i, value in enumerate(labels):
        if value == 0:
            weights[i] = clip[0]
            info[0] = ('background', None, clip[0])
            continue
        name, e = expected.get(int(value), (str(value), None))
        weights[i] = float(np.clip((median / e) ** exponent, *clip)) if e else 1.0
        info[int(value)] = (name, e, float(weights[i]))
    return weights, info


# --- Skeleton Recall ----------------------------------------------------------------


def _soft_erode(x):
    """Erosion with the 6-neighbourhood: minimum of three 1D pools (soft-skeleton of clDice)."""
    return -torch.stack([F.max_pool3d(-x, k, 1, p) for k, p in
                         (((3, 1, 1), (1, 0, 0)), ((1, 3, 1), (0, 1, 0)), ((1, 1, 3), (0, 0, 1)))]).amax(0)


def _soft_dilate(x):
    return F.max_pool3d(x, 3, 1, 1)


def _soft_open(x):
    return _soft_dilate(_soft_erode(x))


def soft_skeleton(x, iterations):
    """Morphological skeleton of binary masks [N, K, X, Y, Z] by iterative erosion/opening (Shit et al., clDice).

    On binary masks this is the union over the erosions of (erosion - its opening); `iterations`
    must exceed the radius in voxels of the thickest structure for its centre to be reached.
    """
    skel = F.relu(x - _soft_open(x))
    for _ in range(iterations):
        x = _soft_erode(x)
        delta = F.relu(x - _soft_open(x))
        skel = skel + F.relu(delta - skel * delta)
    return skel


@torch.no_grad()
def tubed_skeleton(target, classes, iterations=8, chunk=8):
    """Skeleton of each class of `classes`, dilated by one voxel and kept inside the class ("tubed").

    target [B, 1, X, Y, Z] label map -> [B, len(classes), X, Y, Z] in half precision. Classes are
    processed `chunk` at a time to bound the memory of the morphological operations.
    """
    seg = target[:, 0].round().long()
    out = torch.empty((seg.shape[0], len(classes), *seg.shape[1:]), dtype=torch.float16, device=seg.device)
    for start in range(0, len(classes), chunk):
        values = torch.as_tensor(classes[start:start + chunk], device=seg.device)
        masks = (seg[:, None] == values[None, :, None, None, None]).half()
        skel = soft_skeleton(masks, iterations)
        out[:, start:start + len(values)] = (_soft_dilate((skel > 0.5).half()) * masks)
    return out


class _SubsetSoftmax(torch.autograd.Function):
    """softmax(logits, dim=1)[:, channels] without keeping the softmax of every channel.

    Saves the logits (alive anyway for the other losses), their logsumexp and the probabilities of
    the selected channels; the full softmax is recomputed in backward, one batch element at a time.
    """

    @staticmethod
    def forward(ctx, logits, channels):
        # At least float32 (the logits are float16 under autocast)
        dtype = torch.promote_types(logits.dtype, torch.float32)
        lse = torch.cat([torch.logsumexp(logits[b:b + 1].to(dtype), dim=1, keepdim=True) for b in range(logits.shape[0])])
        probs = torch.exp(logits[:, channels].to(dtype) - lse)
        ctx.channels = channels
        ctx.save_for_backward(logits, lse, probs)
        return probs

    @staticmethod
    def backward(ctx, grad):
        logits, lse, probs = ctx.saved_tensors
        grad = grad.to(probs.dtype)
        # d p_k / d z_j = p_k (delta_kj - p_j)  =>  dL/dz_j = p_j (g_j [j in channels] - sum_k g_k p_k)
        weighted = (grad * probs).sum(1, keepdim=True)
        grad_logits = torch.empty_like(logits)
        for b in range(logits.shape[0]):
            grad_logits[b] = (-torch.exp(logits[b].to(probs.dtype) - lse[b]) * weighted[b]).to(logits.dtype)
        grad_logits[:, ctx.channels] += (grad * probs).to(logits.dtype)
        return grad_logits, None


class SoftSkeletonRecallLoss(nn.Module):
    """-mean over classes of sum(p * skeleton) / sum(skeleton) (Kirchhoff et al., ECCV 2024)."""

    def __init__(self, batch_dice=True, smooth=1.0):
        super().__init__()
        self.batch_dice = batch_dice
        self.smooth = smooth

    def forward(self, probs, skel):
        axes = tuple(range(2, probs.ndim))
        if self.batch_dice:
            axes = (0,) + axes
        skel = skel.float()
        inter = (probs * skel).sum(axes)
        total = skel.sum(axes)
        return -((inter + self.smooth) / (total + self.smooth).clamp_min(1e-8)).mean()


class DC_SkelRecall_and_CE_loss(nn.Module):
    """Default nnU-Net Dice + CE, plus weight_srec * Skeleton Recall on `skeleton_classes`.

    The skeleton is computed from the target given to the loss, i.e. after the GPU augmentations
    and at each deep-supervision resolution. Only the skeleton classes present in the batch are
    used (an absent class has no skeleton and a constant recall).
    """

    def __init__(self, soft_dice_kwargs, skeleton_classes, weight_srec=1.0, weight_ce=1.0, weight_dice=1.0,
                 skeleton_iterations=8, smooth_srec=1.0):
        super().__init__()
        self.weight_srec, self.weight_ce, self.weight_dice = weight_srec, weight_ce, weight_dice
        self.skeleton_classes = sorted(int(c) for c in skeleton_classes)
        self.skeleton_iterations = skeleton_iterations
        self.ce = RobustCrossEntropyLoss()
        self.dc = MemoryEfficientSoftDiceLoss(apply_nonlin=softmax_helper_dim1, **soft_dice_kwargs)
        self.srec = SoftSkeletonRecallLoss(batch_dice=soft_dice_kwargs.get('batch_dice', True), smooth=smooth_srec)

    def forward(self, net_output, target):
        dc_loss = self.dc(net_output, target) if self.weight_dice != 0 else 0
        ce_loss = self.ce(net_output, target[:, 0]) if self.weight_ce != 0 else 0
        srec_loss = 0
        if self.weight_srec != 0:
            with torch.no_grad():
                values = torch.as_tensor(self.skeleton_classes, device=target.device)
                present = torch.isin(values, target.round().long().unique())
                classes = values[present].tolist()
            if classes:
                skel = tubed_skeleton(target, classes, self.skeleton_iterations)
                # Label values are the output channels (contiguous labels, checked by the trainer)
                srec_loss = self.srec(_SubsetSoftmax.apply(net_output, classes), skel)
        return self.weight_ce * ce_loss + self.weight_dice * dc_loss + self.weight_srec * srec_loss
