import os
import torch
import math
import wandb
from torch.utils.data import DataLoader
from tqdm import tqdm
import torch.nn.functional as F
from models.transformer_policy_decoder_vit import TransformerPolicy
from dataloader.minimal_gripper_loader_abs import PTAbsoluteEpisodeDataset
from utils.train_utils import save_checkpoint
from torchvision import transforms
from utils.input_debug import plot_states_and_images_fullparam


@torch.no_grad()
def eval_epoch(model, dataloader, device):
    model.eval()
    total_loss, total_tcp, total_grip, n = 0, 0, 0, 0
    for batch in dataloader:
        imgs = batch['images'].to(device)
        states = batch['states'].to(device)
        targets = batch['targets'].to(device)
        pred = model(imgs, states)
        tcp_loss = F.mse_loss(pred[:, :, :7], targets[:, :, :7])
        grip_loss = F.mse_loss(pred[:, :, 7:], targets[:, :, 7:])
        loss = tcp_loss + 1.0 * grip_loss
        bsz = imgs.size(0)
        total_loss += loss.item() * bsz
        total_tcp += tcp_loss.item() * bsz
        total_grip += grip_loss.item() * bsz
        n += bsz
    return total_loss / n, total_tcp / n, total_grip / n

# ==== 配置参数 ====
TRAIN_DIR = 'data/act_dataset_banana/train'
TEST_DIR = 'data/act_dataset_banana/test'
LOG_DIR = 'logs/checkpoints_act_dataset_banana'
os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs('logs/plots_img_tcp_gripper_abs', exist_ok=True)

NUM_EPOCHS = 50
BATCH_SIZE = 24
SEQ_LEN = 30
HORIZON = 5
LR = 5e-5
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

train_transform = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.95, 1.0)),
    transforms.ColorJitter(brightness=0.05, contrast=0.05, saturation=0.05, hue=0.01),
    transforms.ToTensor()
])

train_set = PTAbsoluteEpisodeDataset(
    pt_dir=TRAIN_DIR,
    seq_len=30,
    horizon=5,
    norm_path='data/act_dataset_banana/norm_stats.pt',
    slowmo_aug=True
)

test_set = PTAbsoluteEpisodeDataset(
    pt_dir=TEST_DIR,
    seq_len=30,
    horizon=5,
    norm_path='data/act_dataset_banana/norm_stats.pt',
    slowmo_aug=True
)

train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True, num_workers=8, pin_memory=True)
test_loader = DataLoader(test_set, batch_size=BATCH_SIZE, shuffle=True, num_workers=8, pin_memory=True)

model = TransformerPolicy(
    window=SEQ_LEN, 
    state_dim=9, 
    delta_dim=8, 
    d_model=768, 
    nhead=8, 
    nlayers=4, 
    pred_horizon=HORIZON).to(DEVICE)

optimizer = torch.optim.Adam(model.parameters(), lr=LR)

def get_cosine_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps, min_lr=1e-5):
    def lr_lambda(step):
        if step < num_warmup_steps:
            return float(step) / float(max(1, num_warmup_steps))
        progress = float(step - num_warmup_steps) / float(max(1, num_training_steps - num_warmup_steps))
        cosine_decay = 0.5 * (1 + math.cos(math.pi * progress))
        return max(min_lr / LR, cosine_decay)
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
scheduler = get_cosine_schedule_with_warmup(
    optimizer, num_warmup_steps=100, num_training_steps=NUM_EPOCHS * len(train_loader)
)

resume_path = 'logs/checkpoints_act_dataset_banana/model_epoch035.pth'  # 或None
#resume_path = None  # 设置为None表示不resume

# ==== 1. 自动判断是否resume ====
if resume_path is not None and os.path.exists(resume_path):
    print(f"Resuming from {resume_path}")
    ckpt = torch.load(resume_path, map_location=DEVICE)
    wandb_run_id = ckpt.get('wandb_run_id', None)
    model.load_state_dict(ckpt['model'])
    optimizer.load_state_dict(ckpt['optimizer'])
    scheduler.load_state_dict(ckpt['scheduler'])
    start_epoch = ckpt['epoch'] + 1
    global_step = ckpt['global_step']
    resume_mode = "must" if wandb_run_id is not None else None
else:
    ckpt = None
    wandb_run_id = None
    start_epoch = 1
    global_step = 0
    resume_mode = None

# ==== 2. 初始化wandb ====
wandb.init(
    project="ACT",
    id=wandb_run_id,
    resume=resume_mode,
    config={
        "epochs": NUM_EPOCHS,
        "batch_size": BATCH_SIZE,
        "seq_len": SEQ_LEN,
        "horizon": HORIZON,
        "lr": LR
    }
)
wandb.watch(model)

def save_ckpt_with_wandb(info, path):
    info['wandb_run_id'] = wandb.run.id
    save_checkpoint(info, path)

for epoch in range(start_epoch, NUM_EPOCHS + 1):
    model.train()
    epoch_loss = 0
    for batch in tqdm(train_loader, desc=f'Epoch {epoch}'):
        imgs = batch['images'].to(DEVICE)
        states = batch['states'].to(DEVICE)
        targets = batch['targets'].to(DEVICE)
        pred = model(imgs, states)
        loss = F.mse_loss(pred, targets)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        epoch_loss += loss.item()
        global_step += 1

        # 可选: batch级别实时wandb.log
        if global_step % 10 == 0:
            wandb.log({
                "step/loss": loss.item(),
                "step/lr": scheduler.get_last_lr()[0],
            }, step=global_step)

        plot_states_and_images_fullparam(
            input_states=states,          # torch tensor, shape [B, SEQ, 9]
            images=imgs,            # torch tensor, shape [B, SEQ, 3, 224, 224]
            save_path=f"debug/train_input_epoch{epoch}_step{global_step}.png",
            state_mean=train_set.state_mean.cpu().numpy(),   # 这通常在你的dataset里有
            state_std=train_set.state_std.cpu().numpy()
        )

    avg_loss = epoch_loss / len(train_loader)
    current_lr = scheduler.get_last_lr()[0]
    
    print(f"[Epoch {epoch}] Loss: {avg_loss:.6f} | LR: {current_lr:.8f}")

    eval_loss = 0
    eval_tcp= 0
    eval_grip = 0

    save_path = os.path.join(LOG_DIR, f"model_epoch{epoch:03d}.pth")
    save_ckpt_with_wandb({
            'model': model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'scheduler': scheduler.state_dict(),
            'epoch': epoch,
            'global_step': global_step
        }, save_path)
    print(f"Model saved to {save_path}")
    
    if epoch % 5 == 0:
        eval_loss, eval_tcp, eval_grip = eval_epoch(model, test_loader, DEVICE)
        print(f"[Epoch {epoch}] Eval Loss: {eval_loss:.6f} | tcp: {eval_tcp:.6f} | grip: {eval_grip:.6f}")

    wandb.log({
        "train/loss": avg_loss,
        "eval/loss": eval_loss,
        "eval/tcp_loss": eval_tcp,
        "eval/grip_loss": eval_grip,
        "lr": scheduler.get_last_lr()[0],
        "epoch": epoch,
        "global_step": global_step
    }, step=global_step)

