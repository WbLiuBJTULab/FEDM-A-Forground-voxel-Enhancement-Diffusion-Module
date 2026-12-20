# FEDM: A Foreground-voxel Enhancement Diffusion Module for Lidar based 3D Object Detection

Implementation of the Foreground-voxel Enhancement Diffusion Module (FEDM) for LiDAR-based 3D object detection.

This project is based on [LION](https://github.com/happinesslz/LION) and [OpenPCDet](https://github.com/open-mmlab/OpenPCDet).

## Overview

FEDM models foreground voxel distributions with a diffusion module and integrates the enhanced features into a LiDAR 3D detection framework. The implementation includes the latent noise adapter (LNA), coordinate-guided inference network (CIN), and task-driven training strategy (TTP).

## Repository Structure

```text
FEDM/
├── pcdet/                    # detector, datasets, FEDM modules and operators
├── tools/                    # training/testing entry points, configs and scripts
├── results/                  # released outputs for comparison and baseline runs
├── docs/                     # installation and getting-started notes
├── data/                     # dataset split lists
├── assets/                   # figures used by the documentation
├── run_create.sh             # dataset info generation
├── requirements.txt          # base environment
├── FEDM_requirements.txt     # experiment environment snapshot
├── ori_README.md             # upstream LION README
└── README.md
```

## Released Results

The evaluation outputs of the main comparison experiments and baseline runs are provided under `results/`, following the run-output layout of this project:

```text
results/cfgs/<dataset>/<model>/<run_tag>/
```

Each run directory contains its configuration, training/evaluation logs and available evaluation results. See [results/README.md](results/README.md) for the run list, metrics and checkpoint mapping.

Model checkpoints are available on the [Releases](../../releases) page.

## Requirements

The code was tested on Ubuntu with NVIDIA GeForce RTX 4090 GPUs under PyTorch. The base environment is described by `requirements.txt`; `FEDM_requirements.txt` records the experiment environment. LION and linear RNN operator installation notes are in [docs/INSTALL.md](docs/INSTALL.md).

## Data

Dataset preparation follows OpenPCDet and LION. See `run_create.sh` for the info-generation commands and `tools/cfgs/dataset_configs/` for dataset configurations.

## Training

Run the scripts from the `tools/` directory:

```bash
cd tools
# FEDM-Mamba
bash ep80_FEDM_run_train_lion_manba_for_kitti.sh
bash bs8_pre-ep36_FEDM_run_train_lion_manba_for_nus.sh

# LION-Mamba baselines
bash ori_run_train_lion_manba_for_kitti.sh
bash bs2_ep36_ori_run_train_lion_manba_for_nus.sh
```

The exact configurations of the released runs are provided under `results/`.

## Testing

```bash
cd tools
python test.py --cfg_file ../results/cfgs/kitti_models/FEDM_second_with_lion_mamba_64dim/ep80_FEDM_second_with_lion_mamba_64dim/FEDM_second_with_lion_mamba_64dim.yaml \
    --ckpt ../results/cfgs/kitti_models/FEDM_second_with_lion_mamba_64dim/ep80_FEDM_second_with_lion_mamba_64dim/ckpt/checkpoint_epoch_80.pth \
    --launcher none
```

Released checkpoints can be downloaded from Releases and placed into the corresponding `results/.../ckpt/` directories. See [results/README.md](results/README.md) for exact commands.

## Reference and Acknowledgements

- [LION: Linear Group RNN for 3D Object Detection in Point Clouds](https://arxiv.org/abs/2407.18232) (NeurIPS 2024)
- [OpenPCDet](https://github.com/open-mmlab/OpenPCDet)

We thank the LION and OpenPCDet authors for their open-source work.

## License

This project is released under the Apache License 2.0; see [LICENSE](LICENSE).

