import torch
import torch.nn as nn
from torchvision.models.vision_transformer import vit_b_16, ViT_B_16_Weights

class ViTBackboneFrozen(nn.Module):
    def __init__(self, out_dim=768, pool_type='cls'):
        super().__init__()
        self.vit = vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_V1)   # 替代 deprecated pretrained
        for p in self.vit.parameters():
            p.requires_grad = False
        self.pool_type = pool_type
        # 替换掉最后的分类头（1000类别），只保留特征
        self.vit.heads = nn.Identity()

    def forward(self, x):  # x: [B, T, 3, 224, 224]
        B, T, C, H, W = x.shape
        x = x.view(B * T, C, H, W)
        out = self.vit(x)   # [B*T, 768]
        return out.view(B, T, -1)  # [B, T, 768]
