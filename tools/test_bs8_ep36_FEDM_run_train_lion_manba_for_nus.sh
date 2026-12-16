#! /bin/bash


## kitti mamba
CUDA_VISIBLE_DEVICES=0 python test.py \
    --cfg_file ../output/cfgs/lion_models/test/FEDM_lion_mamba_nusc_8x_1f_1x_one_stride_128dim.yaml \
    --ckpt ../output/cfgs/lion_models/test/ckpt/checkpoint_epoch_36.pth \
    --launcher none



