#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
logger4_zcmd.py
- Based on your logger4.py
-新增：订阅 /hand_z_cmd，并将其以最后一列写入 CSV，列名为 z_cmd
-作图：hand_z 与 z_cmd 放在同一张图里对比显示
"""

import os
import csv
import sys
import time
import signal
import threading

import rospy
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from std_msgs.msg import Float64

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUTPUT_DIR = os.path.join(SCRIPT_DIR, "logs")

class ForceLoggerWithZCmd:
    def __init__(self):
        # 参数
        output_dir_param = rospy.get_param('~output_dir', None)
        if output_dir_param:
            self.output_dir = os.path.abspath(os.path.expanduser(output_dir_param))
        else:
            self.output_dir = DEFAULT_OUTPUT_DIR
        self.basename = rospy.get_param('~basename', 'grasp_log')

        os.makedirs(self.output_dir, exist_ok=True)
        ts = time.strftime('%Y%m%d_%H%M%S')

        self.csv_path = os.path.join(self.output_dir, f"{self.basename}_{ts}.csv")
        self.fig_cmd_path = os.path.join(self.output_dir, f"{self.basename}_{ts}_cmd.png")
        self.fig_forces_path = os.path.join(self.output_dir, f"{self.basename}_{ts}_forces.png")
        self.fig_z_path = os.path.join(self.output_dir, f"{self.basename}_{ts}_z_and_zcmd.png")

        rospy.loginfo(f"[logger] Output dir: {self.output_dir}")
        rospy.loginfo(f"[logger] CSV: {self.csv_path}")

        # 话题订阅
        rospy.Subscriber('/grasp_cmd', Float64, self.cb_cmd, queue_size=50)
        rospy.Subscriber('/tcp_force', Float64, self.cb_total, queue_size=50)
        rospy.Subscriber('/tcp_force_normal', Float64, self.cb_normal, queue_size=50)
        rospy.Subscriber('/tcp_force_tangent', Float64, self.cb_tangent, queue_size=50)
        # hand_z 位置（若发布的是 hand_z_pos 也兼容）
        self.hand_z_topic = rospy.get_param('~hand_z_topic', '/hand_z_pos')
        rospy.Subscriber(self.hand_z_topic, Float64, self.cb_hand_z, queue_size=50)
        # 新增：hand_z_cmd
        self.hand_z_cmd_topic = rospy.get_param('~hand_z_cmd_topic', '/hand_z_cmd')
        rospy.Subscriber(self.hand_z_cmd_topic, Float64, self.cb_hand_z_cmd, queue_size=50)

        # 最新值缓存
        self.t0 = rospy.get_time()
        self.latest_cmd = 0.0
        self.latest_total = 0.0
        self.latest_normal = 0.0
        self.latest_tangent = 0.0
        self.latest_hand_z = 0.0
        self.latest_z_cmd = 0.0

        self.rows = []

        # CSV
        self.f = open(self.csv_path, 'w', newline='')
        self.writer = csv.writer(self.f)
        # 注意：最后一列是 z_cmd（按你的要求）
        self.writer.writerow(['time', 'cmd', 'hand_z', 'tcp_force', 'tcp_normal', 'tcp_tangent', 'z_cmd'])
        self.f.flush()

        # 输入线程与信号
        self._stop_event = threading.Event()
        self._input_thread = threading.Thread(target=self._keyboard_waiter, daemon=True)
        self._input_thread.start()

        signal.signal(signal.SIGINT, self._sigint_handler)
        rospy.on_shutdown(self._on_shutdown_ros)

    # 回调
    def cb_cmd(self, msg: Float64): self.latest_cmd = float(msg.data)
    def cb_total(self, msg: Float64): self.latest_total = float(msg.data)
    def cb_normal(self, msg: Float64): self.latest_normal = float(msg.data)
    def cb_tangent(self, msg: Float64): self.latest_tangent = float(msg.data)
    def cb_hand_z(self, msg: Float64): self.latest_hand_z = float(msg.data)
    def cb_hand_z_cmd(self, msg: Float64): self.latest_z_cmd = float(msg.data)

    # 键盘停止
    def _keyboard_waiter(self):
        try:
            print("[logger] Type 'q' + Enter to stop logging and generate plots.")
            for line in sys.stdin:
                if line.strip().lower() == 'q':
                    self._stop_event.set()
                    break
        except Exception:
            pass

    def _sigint_handler(self, signum, frame): self._stop_event.set()

    def _on_shutdown_ros(self):
        try:
            if not self.f.closed:
                self.f.flush()
        except Exception:
            pass

    # 绘图
    def _close_and_plot(self):
        try:
            if not self.f.closed:
                self.f.flush()
                self.f.close()
        except Exception:
            pass

        if len(self.rows) < 2:
            rospy.logwarn("[logger] Not enough samples to plot.")
            return

        t = [r[0] for r in self.rows]
        cmd = [r[1] for r in self.rows]
        z = [r[2] for r in self.rows]
        f_total = [r[3] for r in self.rows]
        f_n = [r[4] for r in self.rows]
        f_t = [r[5] for r in self.rows]
        zc = [r[6] for r in self.rows]

        # cmd 图
        plt.figure(figsize=(9, 4.5))
        plt.plot(t, cmd, label='grasp_cmd')
        plt.xlabel('time [s]')
        plt.ylabel('cmd')
        plt.title('Grasp Command')
        plt.grid(True, alpha=0.3)
        plt.legend(loc='best')
        plt.tight_layout()
        plt.savefig(self.fig_cmd_path, dpi=150)
        plt.close()

        # forces 图
        plt.figure(figsize=(9, 4.5))
        plt.plot(t, f_total, label='tcp_force (total)')
        plt.plot(t, f_n, label='tcp_force_normal')
        plt.plot(t, f_t, label='tcp_force_tangent')
        plt.xlabel('time [s]')
        plt.ylabel('force')
        plt.title('Forces')
        plt.grid(True, alpha=0.3)
        plt.legend(loc='best')
        plt.tight_layout()
        plt.savefig(self.fig_forces_path, dpi=150)
        plt.close()

        # hand_z 与 z_cmd 同图对比
        plt.figure(figsize=(9, 4.5))
        plt.plot(t, z, label='hand_z')
        plt.plot(t, zc, label='z_cmd', alpha=0.8)
        plt.xlabel('time [s]')
        plt.ylabel('z (position / command)')
        plt.title('Hand Z vs Z CMD')
        plt.grid(True, alpha=0.3)
        plt.legend(loc='best')
        plt.tight_layout()
        plt.savefig(self.fig_z_path, dpi=150)
        plt.close()

        rospy.loginfo(f"[logger] Saved plots:\n  {self.fig_cmd_path}\n  {self.fig_forces_path}\n  {self.fig_z_path}")

    # 主循环
    def run(self):
        rate_hz = int(rospy.get_param("~rate", 200))
        rate = rospy.Rate(rate_hz)
        rospy.sleep(0.3)
        self.t0 = rospy.get_time()

        try:
            while not rospy.is_shutdown() and not self._stop_event.is_set():
                now = rospy.get_time()
                row = (
                    now - self.t0,
                    self.latest_cmd,
                    self.latest_hand_z,
                    self.latest_total,
                    self.latest_normal,
                    self.latest_tangent,
                    self.latest_z_cmd,   # 最后一列 z_cmd
                )
                self.rows.append(row)
                self.writer.writerow([
                    f"{row[0]:.6f}", f"{row[1]:.6f}", f"{row[2]:.6f}",
                    f"{row[3]:.6f}", f"{row[4]:.6f}", f"{row[5]:.6f}",
                    f"{row[6]:.6f}"
                ])
                self.f.flush()
                rate.sleep()
        finally:
            self._close_and_plot()

def main():
    rospy.init_node('force_logger_with_zcmd', anonymous=True)
    ForceLoggerWithZCmd().run()

if __name__ == "__main__":
    main()
