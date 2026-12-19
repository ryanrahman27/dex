"""Joint encoder kinematics for a downward facing grasp on the Taku right arm."""

import mujoco as mj
import numpy as np

from .control import Controller


def rz(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


class VerticalArm(Controller):
    def __init__(self, m):
        super().__init__(m)
        self.body = m.body("right_wrist_roll_link").id
        self.point = m.site_pos[self.site] - np.array([0.0, 0.0, 0.159])
        self.seed = np.array([-0.4, -0.65, 0.8, -1.7, -1.6, 0.85, -0.95])

    def pose(self, q):
        m, d = self.m, self.fk
        d.qpos[self.q] = q
        mj.mj_kinematics(m, d)
        rot = d.xmat[self.body].reshape(3, 3)
        return d.xpos[self.body] + rot @ self.point, rot

    def solve(self, xyz, start=None, yaw=0.0):
        target = rz(yaw)
        m, d = self.m, self.fk
        lo, hi = self.limits[:7].T
        q = np.clip(self.seed if start is None else start, lo, hi)
        for _ in range(80):
            tip, r = self.pose(q)
            dr = target @ r.T
            diff = np.array([dr[2, 1] - dr[1, 2], dr[0, 2] - dr[2, 0], dr[1, 0] - dr[0, 1]]) * 0.5
            dx = xyz - tip
            if dx @ dx < 1.0e-9 and diff @ diff < 1.0e-7 and np.trace(dr) > 2:
                return q
            mj.mj_comPos(m, d)
            mj.mj_jac(m, d, self.jac[:3], self.jac[3:], tip, self.body)
            j = self.jac[:, self.v]
            j[3:] *= 0.22
            error = np.concatenate((dx, diff * 0.22))
            for _active in range(7):
                dq = j.T @ np.linalg.solve(j @ j.T + np.eye(6) * 0.00004, error)
                locked = ((q <= lo + 0.0021) & (dq < 0)) | ((q >= hi - 0.0021) & (dq > 0))
                if not locked.any():
                    break
                j[:, locked] = 0
            q = np.clip(q + np.clip(dq, -0.18, 0.18), lo + 0.002, hi - 0.002)
        raise ValueError(f"unreachable pose {xyz} at {yaw:.3f} rad")
