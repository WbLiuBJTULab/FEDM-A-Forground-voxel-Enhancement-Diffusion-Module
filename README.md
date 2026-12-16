# FEDM: A Foreground-voxel Enhancement Diffusion Module for Lidar based 3D Object Detection

Implementation of the Foreground-voxel Enhancement Diffusion Module (FEDM) for LiDAR-based 3D object detection.

Our project is based on [LION](https://github.com/happinesslz/LION) 


## Requirements:

Make sure the following environments are installed.

- Base environment: `requirements.txt` (see `docs/INSTALL.md` for LION and linear RNN operators).
- FEDM experiment environment: `FEDM_requirements.txt`.

The code was tested on Ubuntu with NVIDIA GeForce RTX 4090 GPUs under the PyTorch framework (4 GPUs for the experiments reported in the paper). 

## Main change

Our project integrate diffusion-model into the OpenPCD detection framework,
the modification location is as follows: 

```text
FEDM/
├── pcdet/
│   ├── datasets/
│   │   ├── dataset.py
│   │   └── processor/data_processor.py
│   ├── utils/box_utils.py
│   └── models/
│       ├── backbones_3d/
│       │   ├── FEDM_backbone_one_stride.py
│       │   └── vfe/FEDM_dynamic_voxel_vfe.py
│       ├── detectors/
│       │   ├── FEDM_second_net.py
│       │   └── FEDM_transfusion.py
│       └── model_utils/
│           └── diffusion_modules/
│               ├── cond_diffusion_denoise.py
│               ├── diffusion_utils.py
│               ├── inference_network.py
│               └── prepare_diffusion.py
└── tools/
    └── cfgs/
        ├── kitti_models/FEDM_second_with_lion_mamba_64dim.yaml
        ├── kitti_models/FEDM_second_with_lion_rwkv_64dim.yaml
        ├── lion_models/FEDM_lion_mamba_nusc_8x_1f_1x_one_stride_128dim.yaml
        └── lion_models/FEDM_lion_mamba_nusc_8x_1f_1x_one_stride_128dim_kitti_transfer.yaml
```

## Data

Dataset preparation follows [OpenPCDet](https://github.com/open-mmlab/OpenPCDet) and [LION](https://github.com/happinesslz/LION).
See `run_create.sh` for the info-generation commands and `tools/cfgs/dataset_configs/` for the dataset configurations.

## Pretrained models

Pretrained checkpoints are expected under `output/`; none are bundled in this repository.
LION pretrained models are listed in [ori_README.md](ori_README.md).

## Training:

Run the scripts from the `tools/` directory, e.g.:

```bash
cd tools
bash ep80_FEDM_run_train_lion_manba_for_kitti.sh
bash ep36_FEDM_run_train_lion_manba_for_nus.sh
bash ep80_FEDM_run_train_lion_rwkv_for_kitti.sh
```

Scripts with different batch sizes are also under `tools/` (`bs*_FEDM_*.sh`).
Please refer to the python file for optimal training parameters.

## Testing:

Run from the `tools/` directory, e.g.:

```bash
cd tools
python test.py --cfg_file ./cfgs/kitti_models/FEDM_second_with_lion_mamba_64dim.yaml \
    --ckpt ../output/cfgs/kitti_models/FEDM_second_with_lion_mamba_64dim/ep80_FEDM_second_with_lion_mamba_64dim/ckpt/checkpoint_epoch_80.pth \
    --launcher none
```

See `tools/test_bs16_ep80_FEDM_run_train_lion_manba_for_kitti.sh`, `tools/test_bs2_ep80_FEDM_run_train_lion_manba_for_kitti.sh`, and `tools/test_bs8_ep36_FEDM_run_train_lion_manba_for_nus.sh` for further example test commands.

## Results

Experiment results are reported in the paper *FEDM: A Foreground-voxel Enhancement Diffusion Module for Lidar based 3D Object Detection*; the corresponding experiment data are archived separately and are not included in this code repository.

## Reference

- [LION: Linear Group RNN for 3D Object Detection in Point Clouds](https://arxiv.org/abs/2407.18232) (NeurIPS 2024)
- [OpenPCDet](https://github.com/open-mmlab/OpenPCDet)

## Acknowledgement

We thank these great works: 
[LION](https://github.com/happinesslz/LION) 
