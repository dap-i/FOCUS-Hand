#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
grasp_controller_3_5_zpub.py
- 发布手的 Z 遥测：/hand_z_pos, /hand_z_ctrl, /hand_z_target（Float64）
- 保持原有接口：/grasp_cmd, /hand_z_cmd, /tcp_force, /tcp_force_normal, /tcp_force_tangent
"""
from __future__ import annotations
import os, sys, math
from typing import Dict, Optional
import numpy as np
import mujoco, mujoco.viewer
import rospy
from std_msgs.msg import Float64


DEFAULT_MODEL_PATH = rospy.get_param('/grasp_controller_absz/model_path',
                                     '/home/dapi/Downloads/mujoco/wonik_allegro/left_hand_soft.xml')

FINGER_ACTUATORS = ["ffa1","ffa2","ffa3","mfa1","mfa2","mfa3","tha1","tha2","tha3"]
GRASP_RATIOS: Dict[str, tuple] = {
    "ffa1": (0.0,1.0),"ffa2": (0.0,1.0),"ffa3": (0.0,0.8),
    "mfa1": (0.0,1.0),"mfa2": (0.0,1.0),"mfa3": (0.0,0.8),
    "tha1": (0.0,0.9),"tha2": (0.0,0.8),"tha3": (0.0,0.7),
}
THUMB_BASE_JOINT, THUMB_BASE_ACT, THUMB_BASE_ANGLE = "thj0","tha0",1.6
THUMB_1_JOINT, THUMB_1_ACT, THUMB_1_ANGLE = "thj1","tha1",0

def clamp01(x: float) -> float: return 0.0 if x<0 else (1.0 if x>1 else x)

def resolve_ids(model, tip_body_name: str, tip_geom_name: str):
    tip_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, tip_body_name)
    tip_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, tip_geom_name)
    return tip_body_id, tip_geom_id

def is_relevant_contact(contact, tip_geom_id: int, target_geom_id: int = -1) -> bool:
    if contact.geom1 == tip_geom_id or contact.geom2 == tip_geom_id:
        if target_geom_id >= 0:
            other = contact.geom2 if contact.geom1 == tip_geom_id else contact.geom1
            return other == target_geom_id
        return True
    return False

class AbsZGraspController:
    def __init__(self):
        self.model_path = rospy.get_param("~model_path", DEFAULT_MODEL_PATH)
        self.tip_body_name = rospy.get_param("~tip_body_name", "ff_tip")
        self.tip_geom_name = rospy.get_param("~tip_geom_name", "ff_tip_geom")
        self.target_geom_name = rospy.get_param("~target_geom_name", "")
        self.rate_hz = int(rospy.get_param("~rate", 200))
        self.viewer_on = bool(rospy.get_param("~viewer", True))
        self.hand_z_init = rospy.get_param("~hand_z_init", None)
        self.hand_z_invert = bool(rospy.get_param("~hand_z_invert", False))
        self.startup_stabilize_steps = int(rospy.get_param("~startup_stabilize_steps", 40))

        self.model = mujoco.MjModel.from_xml_path(self.model_path)
        self.data = mujoco.MjData(self.model)

        # fingers
        self.actuator_ids: Dict[str, int] = {}
        for name in FINGER_ACTUATORS:
            try:
                aid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
                if aid >= 0: self.actuator_ids[name] = aid
            except Exception: pass

        # hand_z
        self.handz_act_id = -1
        self.handz_joint_id = -1
        self.handz_qpos_adr: Optional[int] = None
        try: self.handz_act_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "hand_z")
        except Exception: self.handz_act_id = -1
        try:
            self.handz_joint_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "hand_z")
            if self.handz_joint_id >= 0:
                self.handz_qpos_adr = int(self.model.jnt_qposadr[self.handz_joint_id])
        except Exception:
            self.handz_joint_id = -1; self.handz_qpos_adr = None

        # thumb base
        self.thj0_joint_id, self.thj0_qpos_adr, self.tha0_act_id = -1, None, -1
        try:
            self.thj0_joint_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, THUMB_BASE_JOINT)
            if self.thj0_joint_id >= 0:
                self.thj0_qpos_adr = int(self.model.jnt_qposadr[self.thj0_joint_id])
        except Exception: pass
        try: self.tha0_act_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, THUMB_BASE_ACT)
        except Exception: self.tha0_act_id = -1
        # thumb 1
        self.thj1_joint_id, self.thj1_qpos_adr, self.tha1_act_id = -1, None, -1
        try:
            self.thj1_joint_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, THUMB_1_JOINT)
            if self.thj1_joint_id >= 0:
                self.thj1_qpos_adr = int(self.model.jnt_qposadr[self.thj1_joint_id])
        except Exception: pass
        try: self.tha1_act_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, THUMB_1_ACT)
        except Exception: self.tha1_act_id = -1

        # contacts
        self.tip_body_id, self.tip_geom_id = resolve_ids(self.model, self.tip_body_name, self.tip_geom_name)
        self.target_geom_id = -1
        if self.target_geom_name:
            try: self.target_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, self.target_geom_name)
            except Exception: self.target_geom_id = -1

        # state
        self.gval = 0.0
        self._z_target: Optional[float] = None
        self._stabilize_left = max(0, self.startup_stabilize_steps)

        # ROS IO
        rospy.Subscriber("/grasp_cmd", Float64, self.cb_cmd, queue_size=1)
        rospy.Subscriber("/hand_z_cmd", Float64, self.cb_z, queue_size=1)
        self.pub_total   = rospy.Publisher("/tcp_force", Float64, queue_size=10)
        self.pub_normal  = rospy.Publisher("/tcp_force_normal", Float64, queue_size=10)
        self.pub_tangent = rospy.Publisher("/tcp_force_tangent", Float64, queue_size=10)
        # NEW: hand z telemetry
        self.pub_z_pos    = rospy.Publisher("/hand_z_pos", Float64, queue_size=10)
        self.pub_z_ctrl   = rospy.Publisher("/hand_z_ctrl", Float64, queue_size=10)
        self.pub_z_target = rospy.Publisher("/hand_z_target", Float64, queue_size=10)

        self.rate = rospy.Rate(self.rate_hz)
        self.init_hand_z_target()
        self.init_thumb_base()
        self.init_thumb_1() 
        
    def init_hand_z_target(self) -> None:
        if self.handz_act_id < 0 or self.handz_qpos_adr is None:
            rospy.logwarn("hand_z actuator/joint not found — absolute Z control disabled."); return
        lo, hi = self.model.actuator_ctrlrange[self.handz_act_id]
        z0 = float(self.data.qpos[self.handz_qpos_adr])
        if self.hand_z_init is not None:
            try: z0 = float(self.hand_z_init)
            except Exception: pass
        z0 = max(lo, min(hi, z0))
        self._z_target = z0
        self.data.qpos[self.handz_qpos_adr] = z0
        self.data.qvel[self.handz_qpos_adr] = 0.0
        z0_biased = max(lo, min(hi, z0 + 0.03))
        self.data.ctrl[self.handz_act_id] = (lo + hi) - z0_biased if self.hand_z_invert else z0_biased
        mujoco.mj_forward(self.model, self.data)

    def init_thumb_base(self) -> None:
        if self.tha0_act_id >= 0:
            lo, hi = self.model.actuator_ctrlrange[self.tha0_act_id]
            tgt = max(lo, min(hi, THUMB_BASE_ANGLE))
            self.data.ctrl[self.tha0_act_id] = tgt
        elif self.thj0_qpos_adr is not None:
            self.data.qpos[self.thj0_qpos_adr] = THUMB_BASE_ANGLE
            
    def init_thumb_1(self) -> None:
        if self.tha1_act_id >= 0:
            lo, hi = self.model.actuator_ctrlrange[self.tha1_act_id]
            tgt = max(lo, min(hi, THUMB_1_ANGLE))
            self.data.ctrl[self.tha1_act_id] = tgt
        elif self.thj1_qpos_adr is not None:
            self.data.qpos[self.thj1_qpos_adr] = THUMB_1_ANGLE

    def cb_cmd(self, msg: Float64): self.gval = clamp01(float(msg.data))
    def cb_z(self, msg: Float64):
        if self.handz_act_id < 0: return
        lo, hi = self.model.actuator_ctrlrange[self.handz_act_id]
        try: zt = float(msg.data)
        except Exception: return
        self._z_target = max(lo, min(hi, zt))

    def step_hand_z(self) -> None:
        if self.handz_act_id < 0: return
        lo, hi = self.model.actuator_ctrlrange[self.handz_act_id]
        if self._stabilize_left > 0 and self.handz_qpos_adr is not None and self._z_target is not None:
            self.data.qpos[self.handz_qpos_adr] = self._z_target
            self.data.qvel[self.handz_qpos_adr] = 0.0
            mujoco.mj_forward(self.model, self.data)
            self._stabilize_left -= 1
        if self._z_target is not None:
            zt_biased = max(lo, min(hi, self._z_target + 0.03))
            self.data.ctrl[self.handz_act_id] = (lo+hi)-zt_biased if self.hand_z_invert else zt_biased
    def step_fingers(self) -> None:
        for name, aid in self.actuator_ids.items():
            # 跳过拇指第二个关节，保持固定角度
            if name == "tha1":
                continue
            lo, hi = self.model.actuator_ctrlrange[aid]
            rlo, rhi = GRASP_RATIOS.get(name, (0.0, 1.0))
            g_eff = (rlo + self.gval * (rhi - rlo))
            self.data.ctrl[aid] = lo + g_eff * (hi - lo)    
   
    def compute_forces(self):
        Fx = Fy = Fz = 0.0
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            if not is_relevant_contact(c, self.tip_geom_id, self.target_geom_id): continue
            out = np.zeros(6, dtype=np.float64)
            mujoco.mj_contactForce(self.model, self.data, i, out)
            Fx += float(out[0]); Fy += float(out[1]); Fz += float(out[2])
        total = float(math.sqrt(Fx*Fx + Fy*Fy + Fz*Fz))
        normal = float(abs(Fz))
        tangent = float(math.sqrt(Fx*Fx + Fy*Fy))
        return total, normal, tangent

    def loop(self, viewer_ctx=None):
        while not rospy.is_shutdown():
            self.step_hand_z()
            self.step_fingers()
            mujoco.mj_step(self.model, self.data)

            total, normal, tangent = self.compute_forces()
            self.pub_total.publish(total)
            self.pub_normal.publish(normal)
            self.pub_tangent.publish(tangent)
            self.data.ctrl[self.tha0_act_id] = THUMB_BASE_ANGLE
            self.data.ctrl[self.tha1_act_id] = THUMB_1_ANGLE
            if self.handz_act_id >= 0 and self.handz_qpos_adr is not None:
                zq = float(self.data.qpos[self.handz_qpos_adr])
                zc = float(self.data.ctrl[self.handz_act_id])
                zt = float(self._z_target) if self._z_target is not None else float('nan')
                self.pub_z_pos.publish(zq)
                self.pub_z_ctrl.publish(zc)
                self.pub_z_target.publish(zt)
                rospy.loginfo_throttle(0.5, f"F=({total:.3f},{normal:.3f},{tangent:.3f}) grasp={self.gval:.2f} | z_pos={zq:.3f} z_ctrl={zc:.3f} z_target={zt:.3f}")
                

            if viewer_ctx is not None: viewer_ctx.sync()
            rospy.Rate(self.rate_hz).sleep()

    def run(self):
        if self.viewer_on:
            with mujoco.viewer.launch_passive(self.model, self.data) as viewer:
                self.loop(viewer_ctx=viewer)
        else:
            self.loop(viewer_ctx=None)

def main():
    rospy.init_node("grasp_controller_absz_zpub", anonymous=True)
    AbsZGraspController().run()

if __name__ == "__main__":
    main()
