#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
udp_to_ros_bridge_2.py (extended)
- 保留原有：
  * UDP <- ESP32 knob  → 发布 /grasp_cmd  (0.0~1.0)
  * 订阅 /tcp_force     → UDP -> ESP32 回传力值
- 新增：
  * 键盘控制 Z 目标：按 W/S 增减 z，发布 /hand_z_cmd
    - 参数（ROS）：~z_init, ~z_min, ~z_max, ~z_step, ~print_every
    - 默认：z_init=0.00, z_min=-1.00, z_max=1.00, z_step=0.001
  * 线程安全，不阻塞主循环

说明：
- 本节点只发布“原始 z 目标”（/hand_z_cmd）。你在 grasp_controller 中已实现“执行前 +0.03 补偿”，两者配合即可实现 pos≈target。
"""
import socket
import struct
import time
import threading

import rospy
from std_msgs.msg import Float64

# =============== UDP 初始化（监听 ESP32 knob 数据） ===============
sock_in = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock_in.bind(("0.0.0.0", 5001))
sock_in.settimeout(0.01)

# UDP 发送（反馈力值到 ESP32）
ESP32_IP   = "192.168.132.114"   # ← 替换为你 ESP32 的 IP
ESP32_PORT = 5000              # ← ESP32 用于接收力值的端口
sock_out = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

# =============== ROS 初始化 ===============
rospy.init_node("udp_to_ros_bridge", anonymous=True)

# 原有发布：抓取命令（来自旋钮）
grasp_pub = rospy.Publisher("/grasp_cmd", Float64, queue_size=10)

# 新增发布：Z 目标（来自键盘）
z_pub = rospy.Publisher("/hand_z_cmd", Float64, queue_size=10)

# =============== 旋钮映射参数 ===============
knob_init = None
knob_timeout_start = None
MAX_KNOB_DELTA = 1000
KNOB_LOWER_LIMIT = -10
KNOB_UPPER_LIMIT = 1000
KNOB_STATE_MAX_VALID = 20000  # 超过这个视为异常
last_valid_grasp = 1.0  # 初始张开

# =============== 键盘 Z 控制参数（可通过 ROS 参数改） ===============
z_init = float(rospy.get_param("~z_init", 0.00))
z_min  = float(rospy.get_param("~z_min",  -1.00))
z_max  = float(rospy.get_param("~z_max",  +1.00))
z_step = float(rospy.get_param("~z_step", 0.001))
print_every = int(rospy.get_param("~print_every", 50))  # 每多少次发布打印一次

_z_target = z_init
_z_lock = threading.Lock()
_z_publish_count = 0

# =============== 旋钮映射函数 ===============
def map_knob_to_grasp(knob_state):
    global knob_init, knob_timeout_start

    if knob_init is None:
        knob_init = knob_state  # 初始设为张开

    delta = knob_init - knob_state  # 数值越小 grasp 越大

    # 异常漂移检测
    if 0 <= delta <= MAX_KNOB_DELTA:
        knob_timeout_start = None
    else:
        if knob_timeout_start is None:
            knob_timeout_start = time.time()
        elif time.time() - knob_timeout_start > 10.0:
            knob_init = knob_state
            delta = 0
            knob_timeout_start = None

    delta = max(0, min(MAX_KNOB_DELTA, delta))
    grasp_val = delta / MAX_KNOB_DELTA  # 张开 0.0 → 闭合 1.0
    return grasp_val

# =============== 力回传 ===============
def force_callback(msg):
    force = msg.data
    try:
        id = 1
        fsr_value = 0
        force_filtered = force
        timestamp = int(time.time() * 1e9)

        packet = struct.pack("<ii f Q", id, fsr_value, force_filtered, timestamp)
        sock_out.sendto(packet, (ESP32_IP, ESP32_PORT))
    except Exception as e:
        rospy.logwarn(f"[UDP send error] {e}")

rospy.Subscriber("/tcp_force", Float64, force_callback)

# =============== 键盘监听（非阻塞线程） ===============
# 采用 pynput 捕获全局键盘。安装： pip install pynput
try:
    from pynput import keyboard
    _pynput_ok = True
except Exception as e:
    rospy.logwarn("pynput 未安装或不可用：%s; 键盘Z控制将被禁用" % e)
    _pynput_ok = False


def _kb_on_press(key):
    global _z_target
    try:
        ch = key.char.lower()
    except AttributeError:
        # 特殊键（如方向键）可按需扩展
        return

    if ch == 'w':
        with _z_lock:
            _z_target = min(z_max, _z_target + z_step)
    elif ch == 's':
        with _z_lock:
            _z_target = max(z_min, _z_target - z_step)


def _kb_on_release(key):
    # 这里不需要处理“松开”
    return


def start_keyboard_thread():
    if not _pynput_ok:
        return None
    t = threading.Thread(target=lambda: keyboard.Listener(on_press=_kb_on_press,
                                                          on_release=_kb_on_release).run(),
                         daemon=True)
    t.start()
    return t

# 启动键盘监听（如果可用）
_kb_thread = start_keyboard_thread()
if _kb_thread is None:
    rospy.logwarn("未启用键盘Z控制（pynput 不可用）")
else:
    rospy.loginfo("键盘Z控制已启用：W 上移，S 下移；发布到 /hand_z_cmd")

# =============== 主循环 ===============
MSG_FORMAT = "<ii f Q Q f i"  # knob 数据结构
rate = rospy.Rate(500)

while not rospy.is_shutdown():
    # 1) 读取 knob → /grasp_cmd
    try:
        data, _ = sock_in.recvfrom(64)
        if len(data) >= 36:
            unpacked = struct.unpack(MSG_FORMAT, data[:36])
            knob_state = unpacked[-1]

            if knob_state > KNOB_STATE_MAX_VALID:
                rospy.logwarn(f"knob_state = {knob_state} → [Invalid] → use last = {last_valid_grasp:.3f}")
                grasp_pub.publish(last_valid_grasp)
            else:
                grasp_val = map_knob_to_grasp(knob_state)
                last_valid_grasp = grasp_val
                grasp_pub.publish(grasp_val)
                #print(f"knob_state = {knob_state} → grasp = {grasp_val:.3f}")
    except socket.timeout:
        pass
    except Exception as e:
        rospy.logwarn(f"[UDP recv error] {e}")

    # 2) 发布键盘 Z 目标 → /hand_z_cmd（原始目标，控制器内会 +0.03）
    with _z_lock:
        z_now = _z_target
    z_pub.publish(z_now)

    _z_publish_count += 1
    if print_every > 0 and (_z_publish_count % print_every == 0):
        rospy.loginfo_throttle(0.5, f"[KB→/hand_z_cmd] z={z_now:.3f} (step={z_step})")

    rate.sleep()
