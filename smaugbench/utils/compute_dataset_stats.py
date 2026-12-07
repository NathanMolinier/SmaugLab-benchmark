"""
Summarize the structures of the training and validation data of a dataset in a JSON file.

Two kinds of input folder are supported (<stem> is the file name of the IMAGE entries of the
data JSON, without .nii.gz):

    - nnUNet preprocessed data (used by scripts/prepare_datasets.sh), when --plans is given:
          <nnUNet_preprocessed>/Dataset<id>_<name>/
              <plans>.json
              <data_identifier of --configuration>/<stem>.{b2nd,npz,npy,pkl}
      i.e. the data the network is trained on: cropped to the nonzero region, resampled to
      the spacing of the configuration and normalized (CTNormalization, ZScoreNormalization...).
      Intensities are therefore in normalized units.
    - nnUNet raw data, otherwise (after reorientation and resampling, raw intensities):
          <nnUNet_raw>/Dataset<id>_<name>/
              imagesTr/<stem>_0000.nii.gz
              labelsTr/<stem>.nii.gz

For every structure of the LABELS field of the data JSON, and for each split (TRAINING,
VALIDATION and ALL = both), the JSON gives:

    count                 number of images containing the structure
    frequency             presence of the structure in an image (mean = count / n_images)
    voxel_share           share of the labelled voxels of an image that belong to the structure
    size                  n_voxels, volume_mm3, equivalent_diameter_mm, bbox_max_extent_mm,
                          bbox_fill, boundary_fraction
    intensity             median intensity
    radiomics             first-order radiomics (pyradiomics / IBSI definitions)
    surroundings          contrast with the shell of `--shell-mm` around the structure and
                          overlap of the two intensity histograms (surround_overlap)

Each measurement is given as {"mean", "std", "n"}, computed over the images containing the
structure (std is the sample standard deviation, null when n < 2), except frequency which is
computed over all the images of the split. Measurements are defined as in
smaugbench/utils/compare_intensities.py (see README_compare_intensities.md).
"""

import argparse
import json
import multiprocessing as mp
import os
import textwrap
import warnings
from functools import partial
from pathlib import Path

import nibabel as nib
import numpy as np
from tqdm.contrib.concurrent import process_map

from smaugbench.utils.compare_intensities import (RADIOMICS_FEATURES, SIZE_FEATURES, SURROUND_FEATURES,
                                                  _load_plans_configuration, measure_structures)

SPLITS = ('TRAINING', 'VALIDATION')
GROUPS = {
    'size': SIZE_FEATURES,
    'intensity': ['median'],
    'radiomics': RADIOMICS_FEATURES,
    'surroundings': SURROUND_FEATURES,
}


def main():
    parser = argparse.ArgumentParser(
        description=textwrap.dedent(__doc__),
        epilog=textwrap.dedent('''
            Examples:
            smaugbench_dataset_stats -i data.json -d $nnUNet_preprocessed/Dataset001_name -p nnUNetPlans -c 3d_fullres -o stats.json
            smaugbench_dataset_stats -i data.json -d $nnUNet_raw/Dataset001_name -o stats.json
        '''),
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument('--input-json', '-i', type=Path, required=True,
                        help='The data JSON file with LABELS, TRAINING and VALIDATION (required).')
    parser.add_argument('--dataset-dir', '-d', type=Path, required=True,
                        help='The nnUNet preprocessed dataset folder (with --plans) or the nnUNet raw dataset folder '
                             'containing imagesTr and labelsTr (required).')
    parser.add_argument('--plans', '-p', type=str, default=None,
                        help='nnUNet plans name (e.g. nnUNetPlans): read the preprocessed data of --configuration in '
                             '--dataset-dir. Without it, --dataset-dir is read as a nnUNet raw folder.')
    parser.add_argument('--configuration', '-c', type=str, default='3d_fullres',
                        help='nnUNet configuration of the preprocessed data (default: 3d_fullres).')
    parser.add_argument('--output-json', '-o', type=Path, required=True, help='The output JSON file (required).')
    parser.add_argument('--shell-mm', type=float, default=5.0,
                        help='Thickness in mm of the shell around a structure used as its surroundings (default: 5).')
    parser.add_argument('--bin-width', type=float, default=None,
                        help='Bin width of the discretized intensities (entropy, uniformity, surround_overlap) '
                             '(default: 0.1 for preprocessed (normalized) data, 25 (pyradiomics default) for raw data).')
    parser.add_argument('--overwrite', '-r', action='store_true', default=False,
                        help='Overwrite existing output files, defaults to false (Do not overwrite).')
    parser.add_argument('--max-workers', '-w', type=int, default=mp.cpu_count(),
                        help='Max worker to run in parallel proccess, defaults to multiprocessing.cpu_count().')
    parser.add_argument('--quiet', '-q', action='store_true', default=False,
                        help='Do not display inputs and progress bar, defaults to false (display).')
    args = parser.parse_args()

    if not args.quiet:
        print(textwrap.dedent(f'''
            Running {Path(__file__).stem} with the following params:
            input_json = "{args.input_json}"
            dataset_dir = "{args.dataset_dir}"
            plans = {args.plans}
            configuration = "{args.configuration}"
            output_json = "{args.output_json}"
            shell_mm = {args.shell_mm}
            bin_width = {args.bin_width}
            overwrite = {args.overwrite}
            max_workers = {args.max_workers}
            quiet = {args.quiet}
        '''))

    compute_dataset_stats(**vars(args))


def _load_raw(stem, dataset_dir):
    """(image, label, spacing) of a case of a nnUNet raw folder."""
    nii = nib.load(dataset_dir / 'imagesTr' / f'{stem}_0000.nii.gz')
    image = np.asanyarray(nii.dataobj, dtype=np.float32)
    label = np.asanyarray(nib.load(dataset_dir / 'labelsTr' / f'{stem}.nii.gz').dataobj)
    return image, label, nii.header.get_zooms()[:3]


def _load_preprocessed(stem, data_folder, spacing):
    """(image, label, spacing) of a case of a nnUNet preprocessed folder (channel 0)."""
    try:  # nnUNet >= 2.5: blosc2 or numpy files, load_case -> data, seg, seg_prev, properties
        from nnunetv2.training.dataloading.nnunet_dataset import infer_dataset_class
        dataset = infer_dataset_class(str(data_folder))(str(data_folder), identifiers=[stem])
    except ImportError:  # older nnUNet: load_case -> data, seg, properties
        from nnunetv2.training.dataloading.nnunet_dataset import nnUNetDataset
        dataset = nnUNetDataset(str(data_folder), case_identifiers=[stem], num_images_properties_loading_threshold=0)
    case = dataset.load_case(stem)
    return np.asarray(case[0][0], dtype=np.float32), np.asarray(case[1][0]), spacing


def _measure_image(stem, loader, label_values, shell_mm, bin_width):
    """Measurements of every structure present in one image: {label value: features}."""
    image, label, spacing = loader(stem)
    if image.shape != label.shape:
        warnings.warn(f'Skipping {stem}: image shape {image.shape} != label shape {label.shape}')
        return None
    label = np.round(label).astype(np.int32)
    # Labels absent from LABELS are ignored, as is the -1 written by nnUNet outside the nonzero region
    label[(label < 0) | (label > label_values.max())] = 0
    structures = {value: features for value, features, _ in
                  measure_structures(image, label, label_values, spacing, shell_mm, bin_width, n_quantiles=256, with_size=True)}
    total = sum(f['n_voxels'] for f in structures.values())
    for features in structures.values():
        features['median'] = features['p50']
        features['voxel_share'] = features['n_voxels'] / total
    return structures


def _summary(values):
    """{"mean", "std", "n"} of a list of numbers, NaNs ignored (JSON-safe: no NaN)."""
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    return {
        'mean': float(v.mean()) if v.size else None,
        'std': float(v.std(ddof=1)) if v.size > 1 else None,
        'n': int(v.size),
    }


def _split_stats(measures, labels):
    """Statistics of every structure over the images of one split."""
    n_images = len(measures)
    out = {'n_images': n_images, 'structures': {}}
    for value, name in labels.items():
        present = [m[value] for m in measures if value in m]
        entry = {
            'label': value,
            'count': len(present),
            'frequency': _summary([float(value in m) for m in measures]),
            'voxel_share': _summary([f['voxel_share'] for f in present]),
        }
        for group, features in GROUPS.items():
            entry[group] = {feature: _summary([f[feature] for f in present]) for feature in features}
        out['structures'][name] = entry
    return out


def compute_dataset_stats(input_json, dataset_dir, output_json, plans=None, configuration='3d_fullres', shell_mm=5.0,
                          bin_width=None, overwrite=False, max_workers=mp.cpu_count(), quiet=False):
    input_json, dataset_dir, output_json = Path(input_json), Path(dataset_dir), Path(output_json)
    if output_json.exists() and not overwrite:
        print(f'WARNING: Output file {output_json} already exists. Use --overwrite to overwrite it.')
        return

    with open(input_json) as f:
        data = json.load(f)
    labels = {int(k): v for k, v in data.get('LABELS', {}).items() if int(k) != 0}
    if not labels:
        raise ValueError(f'No LABELS found in input JSON {input_json}.')
    label_values = np.array(sorted(labels))

    if plans is not None:
        plans_path = dataset_dir / f'{plans}.json'
        _, conf = _load_plans_configuration(plans_path, configuration)
        data_folder = dataset_dir / conf['data_identifier']
        if not data_folder.is_dir():
            raise FileNotFoundError(f'{data_folder} does not exist: run nnUNetv2_plan_and_preprocess first.')
        loader = partial(_load_preprocessed, data_folder=data_folder, spacing=tuple(conf['spacing']))
        source = {'data': 'nnUNet preprocessed', 'plans': str(plans_path.resolve()), 'configuration': configuration,
                  'data_folder': str(data_folder.resolve()), 'spacing': conf['spacing'],
                  'normalization_schemes': conf.get('normalization_schemes'),
                  'intensities': 'normalized as seen by the network (cropped to nonzero, resampled, normalized)'}
        bin_width = 0.1 if bin_width is None else bin_width
        missing = lambda stem: not any(data_folder.glob(f'{stem}.*'))
    else:
        loader = partial(_load_raw, dataset_dir=dataset_dir)
        source = {'data': 'nnUNet raw', 'dataset_dir': str(dataset_dir.resolve()),
                  'intensities': 'raw, after reorientation and resampling (no normalization)'}
        bin_width = 25.0 if bin_width is None else bin_width
        missing = lambda stem: not ((dataset_dir / 'imagesTr' / f'{stem}_0000.nii.gz').is_file()
                                    and (dataset_dir / 'labelsTr' / f'{stem}.nii.gz').is_file())

    # Same naming as scripts/prepare_datasets.sh
    split_stems = {}
    for split in SPLITS:
        split_stems[split] = []
        for entry in data.get(split, []):
            stem = os.path.basename(entry['IMAGE'])
            stem = stem[:-len('.nii.gz')] if stem.endswith('.nii.gz') else stem
            if missing(stem):
                raise FileNotFoundError(f'Missing case {stem} in {dataset_dir}')
            split_stems[split].append(stem)

    items = [stem for split in SPLITS for stem in split_stems[split]]
    results = process_map(
        partial(_measure_image, loader=loader, label_values=label_values, shell_mm=shell_mm, bin_width=bin_width),
        items,
        max_workers=max(1, max_workers),
        chunksize=1,
        disable=quiet,
        desc='Measuring structures',
    )
    measures = {stem: r for stem, r in zip(items, results) if r is not None}

    splits = {split: [measures[s] for s in split_stems[split] if s in measures] for split in SPLITS}
    splits['ALL'] = splits['TRAINING'] + splits['VALIDATION']

    stats = {
        'data_json': str(input_json.resolve()),
        'source': source,
        'settings': {
            'shell_mm': shell_mm,
            'bin_width': bin_width,
            'std': 'sample standard deviation (ddof=1), null when n < 2',
            'averaging': 'over the images containing the structure; frequency over all the images of the split',
        },
        'splits': {split: _split_stats(m, labels) for split, m in splits.items()},
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    with open(output_json, 'w') as f:
        json.dump(stats, f, indent=4)
    if not quiet:
        print(f'Saved {output_json}')


if __name__ == '__main__':
    main()
