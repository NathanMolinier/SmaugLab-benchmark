from smauglab.trainers.nnUNetTrainerDAExt import nnUNetTrainerDAExtGPU

from smaugbench.utils.losses import DC_SkelRecall_and_CE_loss, dice_kwargs, wrap_deep_supervision

# Thin tubular structures of TotalSegmentator CT given to the Skeleton Recall term
TUBULAR_STRUCTURES = (
    'aorta', 'brachiocephalic_trunk', 'brachiocephalic_vein_left', 'brachiocephalic_vein_right',
    'common_carotid_artery_left', 'common_carotid_artery_right', 'esophagus',
    'iliac_artery_left', 'iliac_artery_right', 'iliac_vena_left', 'iliac_vena_right', 'inferior_vena_cava',
    'portal_vein_and_splenic_vein', 'pulmonary_vein', 'spinal_cord', 'subclavian_artery_left',
    'subclavian_artery_right', 'superior_vena_cava', 'trachea',
)


class nnUNetTrainerDAExtDiceCESkelRecallLoss(nnUNetTrainerDAExtGPU):
    """Default Dice + CE + Skeleton Recall (Kirchhoff et al., ECCV 2024) on the tubular structures.

    Unlike the original implementation (skimage skeleton in the dataloader), the skeleton is computed
    on the GPU inside the loss, because the SmaugLab GPU augmentations of train_step change the target
    after the dataloader: soft-skeleton of clDice on each binary mask, dilated by one voxel and kept
    inside the structure. Structures of TUBULAR_STRUCTURES absent from the dataset are ignored.
    """
    tubular_structures = TUBULAR_STRUCTURES
    weight_srec = 1.0
    # Erosions of the soft skeleton: must exceed the radius in voxels of the thickest tubular structure
    skeleton_iterations = 8

    def _build_loss(self):
        assert not self.label_manager.has_regions, "regions not supported by this trainer"
        assert self.label_manager.ignore_label is None, "ignore label not supported by this trainer"
        labels = list(self.label_manager.all_labels)
        assert labels == list(range(len(labels))), "labels must be contiguous (label value = output channel)"
        names = {name: int(value) for name, value in self.dataset_json['labels'].items() if isinstance(value, int)}
        classes = [names[n] for n in self.tubular_structures if n in names]
        missing = [n for n in self.tubular_structures if n not in names]
        self.print_to_log_file(f'Skeleton Recall (weight {self.weight_srec}) on {len(classes)} structures: '
                               f'{[n for n in self.tubular_structures if n in names]}'
                               + (f' (not in the dataset: {missing})' if missing else ''))
        if not classes:
            raise ValueError('None of the tubular structures is a label of the dataset')

        loss = DC_SkelRecall_and_CE_loss(dice_kwargs(self), classes, weight_srec=self.weight_srec,
                                         skeleton_iterations=self.skeleton_iterations)
        return wrap_deep_supervision(self, loss)
