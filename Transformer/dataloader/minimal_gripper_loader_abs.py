import os
import torch
from torch.utils.data import Dataset
import numpy as np
import random

class PTAbsoluteEpisodeDataset(Dataset):
    def __init__(self, pt_dir, seq_len=30, horizon=5, norm_path=None, max_ep=None, slowmo_aug=False):
        """
        pt_dir: 包含多个 episode .pt 文件的目录
        seq_len: 每个样本的观测长度
        horizon: 预测未来的步数（目标是 absolute pose）
        norm_path: 归一化参数文件路径（可选）
        max_ep: 最多加载多少个 episode（调试用）
        slowmo_aug: 是否开启 slow-motion 数据增强（训练用）
        """
        self.samples = []
        self.seq_len = seq_len
        self.horizon = horizon
        self.slowmo_aug = slowmo_aug

        pt_files = sorted([f for f in os.listdir(pt_dir) if f.endswith('.pt')])
        if max_ep is not None:
            pt_files = pt_files[:max_ep]

        for fname in pt_files:
            ep_path = os.path.join(pt_dir, fname)
            data = torch.load(ep_path)

            tcp = data['tcp_pose']
            grip = data['gripper_pos'].unsqueeze(-1)
            force = data['gripper_force'].unsqueeze(-1)
            states = torch.cat([tcp, grip, force], dim=-1)
            T = states.shape[0]

            for i in range(T - seq_len - horizon):
                self.samples.append({
                    'ep_path': ep_path,
                    'start_idx': i
                })

        # 归一化参数加载
        if norm_path is not None:
            norm = torch.load(norm_path)
            self.state_mean = norm['state_mean'].float()
            self.state_std = norm['state_std'].float()
            self.target_mean = norm['target_mean'].float()
            self.target_std = norm['target_std'].float()
        else:
            self.state_mean = self.state_std = self.target_mean = self.target_std = None

        print(f"✅ Loaded {len(self.samples)} samples from {len(pt_files)} episodes")

    def __len__(self):
        return len(self.samples)

    def slow_motion_augment(self, states, images):
        """
        插帧：状态线性插值，图像复用前一帧
        输入:
            states: [T, 9]
            images: [T, 3, 224, 224]
        输出:
            slow_states: [2T-1, 9]
            slow_images: [2T-1, 3, 224, 224]
        """
        slow_states, slow_images = [], []
        T = states.shape[0]
        for i in range(T - 1):
            s0, s1 = states[i], states[i+1]
            mid = 0.5 * (s0 + s1)
            slow_states.extend([s0, mid])
            slow_images.extend([images[i], images[i]])  # 插帧图像复用前一帧
        slow_states.append(states[-1])
        slow_images.append(images[-1])
        return torch.stack(slow_states), torch.stack(slow_images)

    def __getitem__(self, idx):
        try:
            sample = self.samples[idx]
            data = torch.load(sample['ep_path'])

            start = sample['start_idx']
            end_obs = start + self.seq_len
            end_target = end_obs + self.horizon

            # 提取图像和状态
            images = data['images'][start:end_obs]  # [seq_len, 3, 224, 224]
            tcp = data['tcp_pose']
            grip = data['gripper_pos'].unsqueeze(-1)
            force = data['gripper_force'].unsqueeze(-1)
            states = torch.cat([tcp, grip, force], dim=-1)
            state_seq = states[start:end_obs]
            target_seq = states[end_obs:end_target, :8]  # 目标是 absolute tcp+grip

            # ✅ slow motion 增强：50% 概率执行，插帧后裁掉多余帧（取前 seq_len 帧）
            if self.slowmo_aug and random.random() < 0.1:
                state_seq, images = self.slow_motion_augment(state_seq, images)
                state_seq = state_seq[:self.seq_len]
                images = images[:self.seq_len]

            # ✅ 归一化
            if self.state_mean is not None:
                state_seq = (state_seq - self.state_mean) / (self.state_std + 1e-8)
                target_seq = (target_seq - self.target_mean) / (self.target_std + 1e-8)
            
            # dataloader 里
            out = {
                'images': images.float(),        # [T, 3, 224, 224]
                'states': state_seq.float(),     # [T, 9]
                'targets': target_seq.float()    # [H, 8]
            }

            for k, v in out.items():
                if not torch.is_tensor(v):
                    raise RuntimeError(f"{k} is not tensor: {type(v)}")
                if v.isnan().any():
                    raise RuntimeError(f"{k} contains NaN")
                if v.shape[0] == 0:
                    raise RuntimeError(f"{k} has empty dimension: {v.shape}")
                if v.dtype != torch.float32:
                    raise RuntimeError(f"{k} has wrong dtype: {v.dtype}")
                if k == 'images' and v.shape[1:] != (3, 224, 224):
                    raise RuntimeError(f"{k} has wrong shape: {v.shape}")

            return out
        except Exception as e:
            print(f"❌ Error at sample index {idx} from file {sample['ep_path']}")
        raise e
