from smauglab.trainers.nnUNetTrainerDAExt import nnUNetTrainerDAExtGPU

from smaugbench.utils.losses import DC_and_Focal_loss, dice_kwargs, wrap_deep_supervision


class nnUNetTrainerDAExtDiceFocal10Loss(nnUNetTrainerDAExtGPU):
    """Dice + 10 * focal loss (gamma = 2), in place of the default Dice + CE.

    With gamma = 2 the focal term of well-classified voxels is scaled by (1 - p)^2, so once the
    network is confident it is much smaller than the CE it replaces: the weight of 10 keeps it
    from vanishing next to the Dice term.
    """
    gamma = 2.0
    weight_focal = 10.0

    def _build_loss(self):
        assert not self.label_manager.has_regions, "regions not supported by this trainer"
        loss = DC_and_Focal_loss(dice_kwargs(self), gamma=self.gamma, weight_focal=self.weight_focal, weight_dice=1,
                                 ignore_label=self.label_manager.ignore_label)
        return wrap_deep_supervision(self, loss)
