import rclpy
from rclpy.node import Node
import numpy as np
import torch
from collections import deque
from sensor_msgs.msg import Image
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import Float32
import cv2
from cv_bridge import CvBridge
import time
import threading
import matplotlib.pyplot as plt
import os
from utils.input_debug import plot_states_and_images_fullparam

# ========== 参数 ==========
SEQ_LEN = 30  # 历史窗口长度
STATE_DIM = 9
IMG_SIZE = 224
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# ========== 加载norm参数 ==========
#norm = torch.load('data/act_dataset/episodes_tensor/norm_stats.pt')
#norm = torch.load('data/act_dataset_cola_mix/norm_stats.pt')
norm = torch.load('data/act_dataset_banana/norm_stats.pt')
state_mean = norm['state_mean'].cpu().numpy()
state_std = norm['state_std'].cpu().numpy()
target_mean = norm['target_mean'].cpu().numpy()
target_std = norm['target_std'].cpu().numpy()


def denorm_abs_pose(x):
    return x * (target_std + 1e-8) + target_mean

def norm_state(state):
    return (state - state_mean) / (state_std + 1e-8)

def plot_9d_states_8d_action_delta(window_states, output_action, save_path=None):
    window_states = np.array(window_states)
    if window_states.ndim == 3:
        window_states = window_states[0]
    output_action = np.array(output_action).squeeze()

    state_names = [
        'X', 'Y', 'Z', 'Quat X', 'Quat Y', 'Quat Z', 'Quat W', 'Gripper Width', 'Gripper Force'
    ]
    fig, axes = plt.subplots(9, 1, figsize=(10, 2*9), sharex=True)
    for i in range(9):
        axes[i].plot(window_states[:, i], marker='o', label=state_names[i])
        axes[i].set_ylabel(state_names[i])
        axes[i].grid(True)
        axes[i].legend(loc='upper right')
        # 强制普通小数格式
        axes[i].ticklabel_format(style='plain', useOffset=False)
    axes[-1].set_xlabel('Frame')
    fig.suptitle('Current 9D States Δ (relative to frame 0)')
    plt.tight_layout(rect=[0, 0, 1, 0.97])

    if save_path is not None:
        fig.savefig(save_path + '_states.png')
    plt.close(fig)

    action_names = [
        'ΔX', 'ΔY', 'ΔZ', 'ΔQuat X', 'ΔQuat Y', 'ΔQuat Z', 'ΔQuat W', 'ΔGripper Width'
    ]
    output_action = np.array(output_action)
    if output_action.ndim == 1:
        output_action = output_action[None, :]  # [1,8]
    fig2, axes2 = plt.subplots(8, 1, figsize=(10, 2*8), sharex=True)
    for i in range(8):
        axes2[i].plot(output_action[:, i], marker='*', markersize=10, color='r', label=action_names[i])
        axes2[i].set_ylabel(action_names[i])
        axes2[i].grid(True)
        axes2[i].legend(loc='upper right')
        axes2[i].ticklabel_format(style='plain', useOffset=False)
    axes2[-1].set_xlabel('Action Step')
    fig2.suptitle('Predicted 8D Action (5 Steps)')
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    if save_path is not None:
        fig2.savefig(save_path + '_action.png')
    plt.close(fig2)

def save_obs_images(img_queue, save_dir, prefix='obs_img'):
    """
    img_queue: list or deque, 30帧, 每帧[3, H, W] (float, 0~1 or 0~255)
    save_dir: 输出目录
    prefix: 文件名前缀
    """
    os.makedirs(save_dir, exist_ok=True)
    for idx, img in enumerate(img_queue):
        # 确保是numpy数组，且shape为[H, W, 3]，像素uint8
        if hasattr(img, 'cpu'):  # torch tensor
            img_np = img.cpu().numpy()
        else:
            img_np = np.array(img)
        # [3, H, W] -> [H, W, 3]
        if img_np.shape[0] == 3:
            img_np = np.transpose(img_np, (1, 2, 0))
        # 若是0~1归一化，转成0~255
        if img_np.max() <= 1.0:
            img_np = (img_np * 255).astype(np.uint8)
        else:
            img_np = img_np.astype(np.uint8)
        img_path = os.path.join(save_dir, f"{prefix}_{idx:02d}.png")
        plt.imsave(img_path, img_np)

def canonicalize_quaternion(q, ref_axis='y', desired_sign=+1):
    """
    将四元数 q 规范到与训练数据同一“半球”，避免等价符号导致的分布漂移。
    ref_axis: 选择依据哪个分量对齐符号：'x'/'y'/'z'/'w'
    desired_sign: 训练分布期望的符号（+1 或 -1）
    """
    q = np.asarray(q, dtype=np.float32)
    idx = {'x':0, 'y':1, 'z':2, 'w':3}[ref_axis]
    if np.sign(q[idx]) != desired_sign:
        q = -q
    return q

# ========== 模型加载 ==========
from models.transformer_policy_decoder_vit import TransformerPolicy
#MODEL_PATH = 'logs/checkpoints_abs_mix_cola/model_epoch050.pth'
MODEL_PATH = 'logs/checkpoints_abs_banana/model_epoch050.pth'
model = TransformerPolicy(
    window=SEQ_LEN,
    state_dim=9,
    delta_dim=8,
    d_model=768,
    nhead=8,
    nlayers=4,
    pred_horizon=5
)
ckpt = torch.load(MODEL_PATH, map_location=DEVICE)
model.load_state_dict(ckpt['model'])
model = model.to(DEVICE)
model.eval()

class PolicyDeployer(Node):
    def __init__(self):
        super().__init__('policy_deployer')
        self.bridge = CvBridge()
        self.state_queue = deque(maxlen=SEQ_LEN)
        self.img_queue = deque(maxlen=SEQ_LEN)
        self.latest_pose = None
        self.latest_grip = None
        self.latest_force = None
        # 订阅
        self.create_subscription(PoseStamped, '/tcp_pose_broadcaster/pose', self.pose_callback, 1)
        self.create_subscription(Float32, '/wsg50/position', self.grip_callback, 1)
        self.create_subscription(Float32, '/gripper_finger_force', self.force_callback, 1)
        self.create_subscription(Image, '/camera/camera/color/image_raw', self.image_callback, 1)
        self.get_logger().info('policy_deployer node started (ROS2)!')

        self.pose_first = True
        self.grip_first = True
        self.force_first = True
        self.image_first = True

        self.gripper_control_factor = 1.0 # 默认比例
        self.declare_parameter('gripper_control_factor', self.gripper_control_factor)

        self.tcp_position_control_factor = 1.0  # 默认比例
        self.declare_parameter('tcp_position_control_factor', self.tcp_position_control_factor)
        self.tcp_orientation_control_factor = 1.0  # 默认比例
        self.declare_parameter('tcp_orientation_control_factor', self.tcp_orientation_control_factor)

        # 控制命令 publisher
        self.pose_pub = self.create_publisher(PoseStamped, '/cartesian_compliance_controller/target_frame', 1)
        self.grip_pub = self.create_publisher(Float32, '/wsg50/command/move_deploy', 1)


        self.queue_lock = threading.Lock()
        self.plot_lock = threading.Lock()
        self.infer_thread = threading.Thread(target=self.inference_loop)
        self.infer_thread.daemon = True
        self.infer_thread.start()

        self.save_flag = False

        self.declare_parameter('save_obs_now', False)

        self.horizon = 5  # 和模型定义保持一致
        self.output_buffer = []  # 用于ACT ensemble

    def pose_callback(self, msg):
        self.latest_pose = msg

        # 原始四元数
        o = msg.pose.orientation
        new_ori = np.array([o.x, o.y, o.z, o.w], dtype=np.float32)

        # 第一步：半球规范（对齐训练分布；这里以 qy>0 为准）
        new_ori = canonicalize_quaternion(new_ori, ref_axis='y', desired_sign=+1)
        # 如你希望同时兼顾 qx≈负，也可以加一行（二选一即可，避免来回翻）：
        # new_ori = canonicalize_quaternion(new_ori, ref_axis='x', desired_sign=-1)

        # 第二步：相邻帧连续（避免小抖动时的符号翻转）
        if hasattr(self, 'prev_ori'):
            new_ori = self.quat_flip_if_needed(self.prev_ori, new_ori)
        self.prev_ori = new_ori

        # 回写 canonical 四元数
        self.latest_pose.pose.orientation.x = float(new_ori[0])
        self.latest_pose.pose.orientation.y = float(new_ori[1])
        self.latest_pose.pose.orientation.z = float(new_ori[2])
        self.latest_pose.pose.orientation.w = float(new_ori[3])

        if self.pose_first:
            self.get_logger().info(
                f'First time received /tcp_pose_broadcaster/pose. Type: {type(msg)}'
            )
            self.pose_first = False

    def grip_callback(self, msg):
        self.latest_grip = msg
        if self.grip_first:
            dtype = type(msg)
            shape = None
            # 只有是 numpy 数组时才有 shape
            if hasattr(msg, 'data'):
                try:
                    arr = np.array(msg.data)
                    shape = arr.shape
                except Exception:
                    shape = 'not array'
            self.get_logger().info(
                f'First time received /wsg50/position. '
                f'Type: {dtype}, shape: {shape}, Content: {msg.data}'
            )
            self.grip_first = False

    def force_callback(self, msg):
        self.latest_force = msg
        if self.force_first:
            dtype = type(msg)
            shape = None
            if hasattr(msg, 'data'):
                try:
                    arr = np.array(msg.data)
                    shape = arr.shape
                except Exception:
                    shape = 'not array'
            self.get_logger().info(
                f'First time received /gripper_finger_force. '
                f'Type: {dtype}, shape: {shape}, Content: {msg.data}'
            )
            self.force_first = False

    def image_callback(self, msg):
        # 首次收到打印一次
        if self.image_first:
            dtype = type(msg)
            try:
                info = f"height: {msg.height}, width: {msg.width}, encoding: {msg.encoding}"
            except Exception as e:
                info = f"Could not get shape info: {e}"
            self.get_logger().info(
                f"First time received /camera/camera/color/image_raw. "
                f"Type: {dtype}, {info}"
            )
            self.image_first = False
        # Debug: 每次进入都打
        #self.get_logger().info('image_callback triggered.')
        # 检查 pose
        if self.latest_pose is None:
            self.get_logger().warn("Waiting for /tcp_pose_broadcaster/pose")
            return
        # 检查 grip
        if self.latest_grip is None:
            self.get_logger().warn("Waiting for /wsg50/position")
            return
        # 检查 force
        if self.latest_force is None:
            self.get_logger().warn("Waiting for /gripper_finger_force")
            return
        #self.get_logger().info("All topics ready, assembling input state...")
        # 组装9D
        p = self.latest_pose.pose.position
        o = self.latest_pose.pose.orientation
        tcp = np.array([p.x, p.y, p.z, o.x, o.y, o.z, o.w], dtype=np.float32)
        grip = np.array([self.latest_grip.data], dtype=np.float32)
        force = np.array([self.latest_force.data], dtype=np.float32)
        state = np.concatenate([tcp, grip, force], axis=0)
        #self.get_logger().info(f"Appending state, queue before append: {len(self.state_queue)}")
        self.state_queue.append(state)
        # 图像处理
        try:
            cv_img = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            cv_img = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)   # 关键一步
            cv_img = cv2.resize(cv_img, (IMG_SIZE, IMG_SIZE))
            img_tensor = torch.from_numpy(cv_img.astype(np.float32) / 255.0).permute(2, 0, 1)
            #self.get_logger().info(f"Image decoded and resized, appending img, queue before append: {len(self.img_queue)}")
            self.img_queue.append(img_tensor)
        except Exception as e:
            self.get_logger().warn(f"image decode failed: {e}")
            return
        # 队列长度检查
        #self.get_logger().info(f"Current state_queue len: {len(self.state_queue)}, img_queue len: {len(self.img_queue)}")
            
    def run_policy_and_print(self):
        input_state = np.stack(self.state_queue, axis=0)
        norm_states = norm_state(input_state)
        images = torch.stack(list(self.img_queue))  # [SEQ_LEN, 3, 224, 224]
        input_states = torch.from_numpy(norm_states).unsqueeze(0).float().to(DEVICE)
        images = images.unsqueeze(0).float().to(DEVICE)
        try:
            with torch.no_grad():
                pred = model(images, input_states)  # [1, horizon, 8]
            pred_np = pred.cpu().numpy()[0]         # [horizon, 8]

            # =============== ACT Ensemble Logic ===================
            # 新预测插到buffer最前面
            self.output_buffer.insert(0, pred_np)
            if len(self.output_buffer) > self.horizon:
                self.output_buffer.pop()

            ensemble_outputs = []
            for i in range(len(self.output_buffer)):
                # 只要该buffer有第i步预测
                if self.output_buffer[i].shape[0] > i:
                    ensemble_outputs.append(self.output_buffer[i][i])
            if len(ensemble_outputs) == 0:
                # fallback：只用最新预测第0步
                abs_pose = pred_np[0]
            else:
                abs_pose = np.mean(ensemble_outputs, axis=0)  # [8]

            abs_pose = denorm_abs_pose(abs_pose)
            self.get_logger().info(f"Predicted (ensemble) action: {abs_pose}")
            self.send_control_command(abs_pose)
        except Exception as e:
            self.get_logger().error(f"Model inference failed: {e}")

        save_obs_now = self.get_parameter('save_obs_now').value
        if save_obs_now:
            with self.plot_lock:
                plot_states_and_images_fullparam(
                    input_states=input_states,          # torch tensor, shape [B, SEQ, 9]
                    images=images,            # torch tensor, shape [B, SEQ, 3, 224, 224]
                    save_path=f"debug/deploy_input.png",
                    state_mean=state_mean,   # 这通常在你的dataset里有
                    state_std=state_std
                )
                # 重置参数
                self.set_parameters([rclpy.parameter.Parameter('save_obs_now', rclpy.Parameter.Type.BOOL, False)])

    def quat_flip_if_needed(self, prev_quat, new_quat):
        """确保新四元数和上一次符号一致（输入都是长度4的np数组）"""
        if np.dot(prev_quat, new_quat) < 0:
            return -new_quat
        return new_quat

    def send_control_command(self, abs_pose):
        """
        abs_pose: [8]，即[x, y, z, qx, qy, qz, qw, gripper]
        让机器人慢慢靠近模型输出，而不是立刻跳到目标
        """
        # 慢动作参数
        alpha = 0.8  # 0<alpha<1，越小越慢

        # 当前实际pose
        p = self.latest_pose.pose.position
        o = self.latest_pose.pose.orientation

        current_pos = np.array([p.x, p.y, p.z])
        current_ori = np.array([o.x, o.y, o.z, o.w])
        current_grip = float(self.latest_grip.data)

        # 模型输出
        new_pos = abs_pose[:3]
        new_ori = abs_pose[3:7]
        new_grip = abs_pose[7]

        if new_ori[0] > 0 and new_ori[1] < 0:
            new_ori[0] = -1 * new_ori[0]
            new_ori[1] = -1 * new_ori[1]

        # 插值（让动作变慢/更平滑）
        target_pos = alpha * new_pos + (1 - alpha) * current_pos
        target_ori = alpha * new_ori + (1 - alpha) * current_ori
        target_grip = alpha * new_grip + (1 - alpha) * current_grip

        # 构造新的 PoseStamped
        tgt_pose = PoseStamped()
        tgt_pose.header = self.latest_pose.header  # 保持时间戳和frame_id
        tgt_pose.pose.position.x = float(target_pos[0])
        tgt_pose.pose.position.y = float(target_pos[1])
        tgt_pose.pose.position.z = float(target_pos[2])
        tgt_pose.pose.orientation.x = float(target_ori[0])
        tgt_pose.pose.orientation.y = float(target_ori[1])
        tgt_pose.pose.orientation.z = float(target_ori[2])
        tgt_pose.pose.orientation.w = float(target_ori[3])

        # 发布
        self.pose_pub.publish(tgt_pose)
        self.get_logger().info(f'Published new pose: {tgt_pose}')
        self.get_logger().info(f"Diff: {target_pos[0] - p.x}, {target_pos[1] - p.y}, {target_pos[2] - p.z}")

        # gripper 控制
        #self.get_logger().info(f'Published new gripper (before): {current_grip}')
        #self.get_logger().info(f'Published new gripper (target): {target_grip}')
        grip_cmd = Float32()
        grip_cmd.data = float(new_grip)
        self.grip_pub.publish(grip_cmd)
        self.get_logger().info(f'Published new gripper3: {current_grip}')
    
    def inference_loop(self):
        last_infer_time = 0
        while rclpy.ok():
            now = time.time()
            if now - last_infer_time > 0.05:
                with self.queue_lock:
                    if len(self.state_queue) == SEQ_LEN and len(self.img_queue) == SEQ_LEN:
                        self.get_logger().info(f"Pubed!::::::::: {now - last_infer_time}")
                        self.run_policy_and_print()
                        last_infer_time = now   # 放这里才对！
                    else:
                        self.get_logger().info("Waiting for buffer to fill up...")
            time.sleep(0.01)


def main(args=None):
    rclpy.init(args=args)
    node = PolicyDeployer()
    rclpy.spin(node)  # 主线程只spin
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
