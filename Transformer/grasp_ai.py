#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
grasp_ai_tf.py
使用 Transformer（state-only）在 ROS 中实时输出抓取与Z命令。
订阅:
  /tcp_force (Float64)            -> Ftot
  /tcp_force_normal (Float64)     -> Fn
  /tcp_force_tangent (Float64)    -> Ft
  /hand_z_pos (Float64, 可选)     -> z (观测)
发布:
  /grasp_cmd (Float64)            -> 模型输出抓取命令
  /hand_z_cmd (Float64)           -> 模型输出Z命令
参数(rosparam，可覆盖):
  ~ckpt_path: checkpoints/state_only_gripz_tf.pt
  ~rate:      200
  ~alpha_cmd: 0.6   (抓取EMA平滑)
  ~alpha_z:   0.6   (Z EMA平滑)
  ~min_cmd:   0.0   (抓取下限)
  ~max_cmd:   1.0   (抓取上限)
  ~z_min:    -1.0   (Z下限, 按需改)
  ~z_max:     1.0   (Z上限, 按需改)
"""

import rospy, collections, numpy as np, torch, torch.nn as nn
from std_msgs.msg import Float64

# -------------------- 轻量位置编码 & 模型（需与训练时一致） --------------------
import math
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=4096):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0)/d_model))
        pe[:, 0::2] = torch.sin(pos * div); pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe)
    def forward(self, x):  # x: [B,T,D]
        return x + self.pe[:x.size(1)].unsqueeze(0)

class StateOnlyTransformer(nn.Module):
    def __init__(self, state_dim, target_dim, seq_len, pred_h, arch, dropout=0.0):
        super().__init__()
        d_model = arch["d_model"]; nhead = arch["nhead"]
        enc_layers = arch["enc_layers"]; dec_layers = arch["dec_layers"]
        mlp_ratio = arch.get("mlp_ratio", 4)
        self.state_proj = nn.Linear(state_dim, d_model)
        self.pe = PositionalEncoding(d_model, max_len=max(seq_len, pred_h)+64)
        enc = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead,
                                         dim_feedforward=d_model*mlp_ratio,
                                         dropout=dropout, batch_first=True, activation="gelu")
        dec = nn.TransformerDecoderLayer(d_model=d_model, nhead=nhead,
                                         dim_feedforward=d_model*mlp_ratio,
                                         dropout=dropout, batch_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(enc, num_layers=enc_layers)
        self.decoder = nn.TransformerDecoder(dec, num_layers=dec_layers)
        self.action_query = nn.Parameter(torch.randn(pred_h, d_model)*0.02)
        self.head = nn.Linear(d_model, target_dim)
        self.pred_h = pred_h
    def forward(self, s):      # s: [B,L,Ds]
        B = s.size(0)
        mem = self.encoder(self.pe(self.state_proj(s)))
        tgt = self.pe(self.action_query.unsqueeze(0).expand(B, -1, -1))
        out = self.decoder(tgt=tgt, memory=mem)
        return self.head(out)  # [B,H,Dt]

# -------------------- ROS 节点 --------------------
class GraspTFNode:
    def __init__(self):
        # 参数
        self.CKPT_PATH = rospy.get_param("~ckpt_path", "checkpoints/state_only_gripz_tf.pt")
        self.RATE_HZ   = float(rospy.get_param("~rate", 200))
        self.ALPHA_CMD = float(rospy.get_param("~alpha_cmd", 0.6))
        self.ALPHA_Z   = float(rospy.get_param("~alpha_z",   0.6))
        self.CMD_MIN   = float(rospy.get_param("~min_cmd", 0.0))
        self.CMD_MAX   = float(rospy.get_param("~max_cmd", 1.0))
        self.Z_MIN     = float(rospy.get_param("~z_min",   -1.0))
        self.Z_MAX     = float(rospy.get_param("~z_max",    1.0))

        # 载入 ckpt
        ck = torch.load(self.CKPT_PATH, map_location="cpu")
        self.seq_len  = int(ck["seq_len"])
        self.pred_h   = int(ck["pred_h"])
        self.state_dim= int(ck["state_dim"])
        self.target_dim=int(ck["target_dim"])
        self.arch     = ck.get("arch", {"d_model":256,"nhead":8,"enc_layers":3,"dec_layers":3,"mlp_ratio":4})

        # 统计量与通道名
        stats = ck["stats"]
        self.Smean = stats["state_mean"].float()
        self.Sstd  = stats["state_std"].float().clamp_min(1e-6)
        self.Tmean = stats["target_mean"].float()
        self.Tstd  = stats["target_std"].float().clamp_min(1e-6)
        self.state_names = stats.get("state_names", ["grip_cmd","z","Fn","Ft","Ftot"])
        self.target_names= stats.get("target_names", ["grip_cmd","z"])

        # 模型
        self.model = StateOnlyTransformer(self.state_dim, self.target_dim,
                                          self.seq_len, self.pred_h, self.arch, dropout=0.0)
        self.model.load_state_dict(ck["model"])
        self.model.eval()
        for p in self.model.parameters(): p.requires_grad_(False)

        # 滑窗缓存（按 state_names 顺序建 deque）
        self.buff = {name: collections.deque(maxlen=self.seq_len) for name in self.state_names}

        # 当前观测（来自订阅）
        self.f_total = 0.0  # Ftot
        self.f_n = 0.0      # Fn
        self.f_t = 0.0      # Ft
        self.hand_z_obs = None  # 观测到的 z（可为 None）

        # 历史输出（用于作为下一步 state 的 grip_cmd 分量）
        self.cmd_last = 0.0
        self.z_last   = 0.0
        self.ema_cmd  = None
        self.ema_z    = None

        # 订阅
        rospy.Subscriber("/tcp_force",          Float64, lambda m: setattr(self, "f_total", float(m.data)), queue_size=10)
        rospy.Subscriber("/tcp_force_normal",   Float64, lambda m: setattr(self, "f_n",     float(m.data)), queue_size=10)
        rospy.Subscriber("/tcp_force_tangent",  Float64, lambda m: setattr(self, "f_t",     float(m.data)), queue_size=10)
        try:
            rospy.Subscriber("/hand_z_pos", Float64, self.cb_z, queue_size=10)
        except Exception:
            pass

        # 发布
        self.pub_cmd = rospy.Publisher("/grasp_cmd",   Float64, queue_size=10)
        self.pub_z   = rospy.Publisher("/hand_z_cmd",  Float64, queue_size=10)

        rospy.loginfo(f"[ai-tf] ckpt={self.CKPT_PATH} L={self.seq_len} H={self.pred_h} "
                      f"state_names={self.state_names} target_names={self.target_names} rate={self.RATE_HZ}Hz")

    def cb_z(self, msg):
        self.hand_z_obs = float(msg.data)

    @staticmethod
    def _clamp(x, lo, hi):
        return lo if x < lo else (hi if x > hi else x)

    def _norm_s(self, x_tensor):
        # x: [1,L,Ds] -> 归一化
        return (x_tensor - self.Smean.to(x_tensor.device)) / self.Sstd.to(x_tensor.device)

    def _denorm_t(self, y_tensor):
        return y_tensor * self.Tstd.to(y_tensor.device) + self.Tmean.to(y_tensor.device)

    def _fill_default_if_needed(self):
        # 初始化阶段：如果某些通道队列为空，用当前可得值/0.0 填充
        now_map = {
            "grip_cmd": self.cmd_last,
            "z":        self.hand_z_obs if self.hand_z_obs is not None else self.z_last,
            "Fn":       self.f_n,
            "Ft":       self.f_t,
            "Ftot":     self.f_total,
        }
        for name in self.state_names:
            q = self.buff[name]
            if len(q) == 0:
                v = float(now_map.get(name, 0.0))
                for _ in range(self.seq_len):
                    q.append(v)

    def step_once(self):
        # 1) 更新最新观测到各通道队列（保持与 state_names 顺序一致）
        now_map = {
            "grip_cmd": self.cmd_last,  # 使用上一步输出作为当前抓取状态
            "z":        self.hand_z_obs if self.hand_z_obs is not None else self.z_last,
            "Fn":       self.f_n,
            "Ft":       self.f_t,
            "Ftot":     self.f_total,
        }
        for name in self.state_names:
            if name not in now_map:
                # 未知通道，填0
                now = 0.0
            else:
                now = float(now_map[name])
            self.buff[name].append(now)

        # 2) 启动阶段：若队列未满，先用默认值补满
        self._fill_default_if_needed()
        if any(len(self.buff[n]) < self.seq_len for n in self.state_names):
            return  # 等队列满 L 帧再推理

        # 3) 组装 [1,L,Ds]，按 state_names 顺序
        L = self.seq_len
        Ds = self.state_dim
        S = np.zeros((1, L, Ds), dtype=np.float32)
        for i, name in enumerate(self.state_names):
            S[0, :, i] = np.array(self.buff[name], dtype=np.float32)[-L:]
        S = torch.from_numpy(S)

        # 4) 前向推理（取第1步）
        with torch.no_grad():
            pred = self.model(self._norm_s(S))     # [1,H,Dt]
            y = self._denorm_t(pred[0,0]).cpu().numpy()  # [Dt]，Dt=2 -> [grip_cmd, z]

        # 5) 安全裁剪
        y_cmd = self._clamp(float(y[0]), self.CMD_MIN, self.CMD_MAX)
        y_z   = self._clamp(float(y[1]), self.Z_MIN,   self.Z_MAX)

        # 6) 指数平滑（可减少抖动）
        if self.ema_cmd is None: self.ema_cmd = y_cmd
        if self.ema_z   is None: self.ema_z   = y_z
        y_cmd = self.ALPHA_CMD * y_cmd + (1 - self.ALPHA_CMD) * self.ema_cmd
        y_z   = self.ALPHA_Z   * y_z   + (1 - self.ALPHA_Z)   * self.ema_z
        self.ema_cmd, self.ema_z = y_cmd, y_z

        # 7) 发布，并把输出写回状态（作为下一帧的 grip_cmd 与 z）
        self.pub_cmd.publish(y_cmd)
        self.pub_z.publish(y_z)
        self.cmd_last = y_cmd
        self.z_last   = y_z

    def run(self):
        rate = rospy.Rate(self.RATE_HZ)
        while not rospy.is_shutdown():
            self.step_once()
            rate.sleep()

if __name__ == "__main__":
    rospy.init_node("grasp_cmd_ai_tf", anonymous=True)
    GraspTFNode().run()
