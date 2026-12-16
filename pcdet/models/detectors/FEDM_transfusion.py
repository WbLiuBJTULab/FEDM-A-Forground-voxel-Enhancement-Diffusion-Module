import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint
from .detector3d_template import Detector3DTemplate


class TransFusion(Detector3DTemplate):
    def __init__(self, model_cfg, num_class, dataset):
        super().__init__(model_cfg=model_cfg, num_class=num_class, dataset=dataset)
        self.module_list = self.build_networks()

        # 扩散模型损失配置
        self.diff_cfg = self.model_cfg.BACKBONE_3D.DIFF_MODEL.DIFF_LOSS_CFG
        self.weight_mode = getattr(self.diff_cfg, 'weight_mode', 'uncertainty')

        # 同方差不确定性加权参数
        if self.diff_cfg.enable and self.weight_mode == 'uncertainty':
            self.log_sigma_rpn = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
            self.log_sigma_diff = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

        self.debug_prefix = False

    def forward(self, batch_dict):
        for cur_module in self.module_list:
            batch_dict = cur_module(batch_dict)

        if self.training:
            loss, tb_dict, disp_dict = self.get_training_loss(batch_dict)

            ret_dict = {
                'loss': loss
            }
            return ret_dict, tb_dict, disp_dict
        else:
            pred_dicts, recall_dicts = self.post_processing(batch_dict)
            return pred_dicts, recall_dicts

    def get_training_loss(self, batch_dict):
        disp_dict = {}

        loss_trans, tb_dict = batch_dict['loss'], batch_dict['tb_dict']
        tb_dict = {
            'loss_trans': loss_trans.item(),
            **tb_dict
        }

        loss = loss_trans

        if self.diff_cfg.enable:
            diffusion_loss = batch_dict.get('diffusion_loss', 0.0)

            # 扩散启用但未返回损失时回退为零张量
            if not isinstance(diffusion_loss, torch.Tensor):
                diffusion_loss = torch.tensor(0.0, device=loss_trans.device, dtype=loss_trans.dtype)

            if self.weight_mode == 'uncertainty':
                precision_rpn = torch.exp(-2 * self.log_sigma_rpn)
                precision_diff = torch.exp(-2 * self.log_sigma_diff)
                loss = (precision_rpn * loss_trans + self.log_sigma_rpn +
                        precision_diff * diffusion_loss + self.log_sigma_diff)
            else:
                loss = (self.diff_cfg.origin_weight * loss_trans +
                        self.diff_cfg.fuse_weight * diffusion_loss)

            if self.debug_prefix and diffusion_loss.item() != 0.0:
                print(f"  - loss计算最终统计: {loss.item()}")
                print(f"  - loss计算扩散模型损失: {diffusion_loss.item()}")
                print(f"  - 当前融合模式: {self.weight_mode}")

        return loss, tb_dict, disp_dict

    def post_processing(self, batch_dict):
        post_process_cfg = self.model_cfg.POST_PROCESSING
        batch_size = batch_dict['batch_size']
        final_pred_dict = batch_dict['final_box_dicts']
        recall_dict = {}
        for index in range(batch_size):
            pred_boxes = final_pred_dict[index]['pred_boxes']

            recall_dict = self.generate_recall_record(
                box_preds=pred_boxes,
                recall_dict=recall_dict, batch_index=index, data_dict=batch_dict,
                thresh_list=post_process_cfg.RECALL_THRESH_LIST
            )

        return final_pred_dict, recall_dict