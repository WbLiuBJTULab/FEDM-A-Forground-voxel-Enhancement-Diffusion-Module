#! /bin/bash


## kitti mamba
CUDA_VISIBLE_DEVICES=0 python test.py \
    --cfg_file ./cfgs/kitti_models/FEDM_second_with_lion_mamba_64dim.yaml \
    --ckpt ../output/cfgs/kitti_models/FEDM_second_with_lion_mamba_64dim/ep80_FEDM_second_with_lion_mamba_64dim/ckpt/checkpoint_epoch_80.pth \
    --launcher none


