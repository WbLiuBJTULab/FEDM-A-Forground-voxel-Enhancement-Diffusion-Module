#! /bin/bash


## kitti mamba
CUDA_VISIBLE_DEVICES=0,1,2,3 python -m torch.distributed.launch \
--nproc_per_node=4 --master_port=29988 train.py  --tcp_port 29988  --launcher pytorch  \
--cfg_file ./cfgs/kitti_models/FEDM_second_with_lion_mamba_64dim.yaml \
--extra_tag ep80_FEDM_second_with_lion_mamba_64dim \
--batch_size 16  --epochs 80 --max_ckpt_save_num 80 --workers 4 --sync_bn



