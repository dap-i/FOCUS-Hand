import os
import torch
from tqdm import tqdm

def recompute_normalization(pt_dir, seq_len=30, horizon=5, save_path='norm_stats.pt'):
    all_states = []
    all_targets = []

    pt_files = [f for f in os.listdir(pt_dir) if f.endswith('.pt')]
    pt_files.sort()

    for fname in tqdm(pt_files, desc="Computing stats"):
        data = torch.load(os.path.join(pt_dir, fname))

        # [T, 7] + [T, 1] + [T, 1] = [T, 9]
        tcp = data['tcp_pose']
        grip = data['gripper_pos'].unsqueeze(-1)
        force = data['gripper_force'].unsqueeze(-1)
        states = torch.cat([tcp, grip, force], dim=-1)  # [T, 9]

        T = states.shape[0]
        if T < seq_len + horizon:
            continue

        for i in range(T - seq_len - horizon):
            state_seq = states[i:i+seq_len]            # [seq_len, 9]
            all_states.append(state_seq)

            # 构造目标：预测 absolute pose
            future = states[i+seq_len:i+seq_len+horizon]
            target = future[:, :8]                     # 只取前8维（tcp+grip）
            all_targets.append(target)

    all_states = torch.cat(all_states, dim=0)      # [N, 9]
    all_targets = torch.cat(all_targets, dim=0)    # [N, 8]

    stats = {
        'state_mean': all_states.mean(dim=0),
        'state_std':  all_states.std(dim=0),
        'target_mean': all_targets.mean(dim=0),
        'target_std':  all_targets.std(dim=0)
    }

    torch.save(stats, save_path)
    print(f"✅ Norm stats saved to: {save_path}")
    print('State mean:', stats['state_mean'], 
          'State std:', stats['state_std'],
          'Target mean:', stats['target_mean'], 
          'Target std:', stats['target_std'])

if __name__ == "__main__":
    recompute_normalization(
        pt_dir='data/act_dataset_banana/full',        # 你的 .pt 文件目录
        save_path='data/act_dataset_banana/norm_stats.pt'
    )
