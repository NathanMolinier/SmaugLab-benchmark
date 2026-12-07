import os

import torch
from nnunetv2.training.loss.compound_losses import DC_and_CE_loss
from nnunetv2.training.loss.dice import MemoryEfficientSoftDiceLoss
from smauglab.trainers.nnUNetTrainerDAExt import nnUNetTrainerDAExtGPU

from smaugbench.utils.losses import dice_kwargs, size_based_class_weights, wrap_deep_supervision


class nnUNetTrainerDAExtDiceCESizeWeightsLoss(nnUNetTrainerDAExtGPU):
    """Default Dice + CE, with CE class weights from the structure sizes (the Dice term is unchanged).

    The weights come from dataset_statistics.json in the preprocessed dataset folder (TRAINING split):
    w_c = clip((median E / E_c) ** 0.5, 0.2, 5), E_c = frequency x mean number of voxels, background
    at the lower bound (see smaugbench.utils.losses.size_based_class_weights).
    """
    weights_split = 'TRAINING'
    weights_exponent = 0.5
    weights_clip = (0.2, 5.0)

    def _build_loss(self):
        assert not self.label_manager.has_regions, "regions not supported by this trainer"
        stats_path = os.path.join(self.preprocessed_dataset_folder_base, 'dataset_statistics.json')
        weights, info = size_based_class_weights(stats_path, self.label_manager.all_labels, split=self.weights_split,
                                                 exponent=self.weights_exponent, clip=self.weights_clip)
        self.print_to_log_file(f'CE class weights from {stats_path} ({self.weights_split} split, exponent '
                               f'{self.weights_exponent}, clip {self.weights_clip}):')
        for value, (name, expected, weight) in info.items():
            size = 'n/a' if expected is None else f'{expected:.1f}'
            self.print_to_log_file(f'  {value:>3} {name:<32} expected voxels/image {size:>10}  weight {weight:.3f}')

        loss = DC_and_CE_loss(dice_kwargs(self), {'weight': torch.from_numpy(weights).to(self.device)},
                              weight_ce=1, weight_dice=1, ignore_label=self.label_manager.ignore_label,
                              dice_class=MemoryEfficientSoftDiceLoss)
        return wrap_deep_supervision(self, loss)
