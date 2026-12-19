"""Bounded position references and differential kinematics in world coordinates."""

import mujoco as mj
import numpy as np

from .scene import ARM, GRIP

OPEN = 0.033
CLOSE = -0.004


class Controller:
    def __init__(self, model):
        self.m = model
        self.q = np.array([model.joint(n).qposadr[0] for n in ARM])
        self.v = np.array([model.joint(n).dofadr[0] for n in ARM])
        self.a = np.array([model.actuator(n).id for n in (*ARM, GRIP)])
        self.limits = model.actuator_ctrlrange[self.a]
        self.site = model.site("right_ee_fk_target_frame").id
        self.fk = mj.MjData(model)
        self.jac = np.empty((6, model.nv))

    def tip(self, d):
        return d.site_xpos[self.site] - 0.159 * d.site_xmat[self.site].reshape(3, 3)[:, 2]

    def solve(self, xyz, start):
        """Damped least squares with vertical fingers, identity wrist orientation."""
        m, d = self.m, self.fk
        goal = np.asarray(xyz) + [0, 0, 0.159]
        lo, hi = self.limits[:7].T
        q = np.clip(start, lo, hi)
        for _ in range(100):
            d.qpos[self.q] = q
            mj.mj_kinematics(m, d)
            mj.mj_comPos(m, d)
            rot = d.xmat[m.body("right_wrist_roll_link").id].reshape(3, 3)
            pos = d.xpos[m.body("right_wrist_roll_link").id] + rot @ m.site_pos[self.site]
            err = goal - pos
            r = (
                np.array([rot[1, 2] - rot[2, 1], rot[2, 0] - rot[0, 2], rot[0, 1] - rot[1, 0]])
                * 0.5
            )
            if np.linalg.norm(err) < 0.00015 and np.linalg.norm(r) < 0.001 and np.trace(rot) > 2:
                return q
            mj.mj_jac(m, d, self.jac[:3], self.jac[3:], pos, m.site_bodyid[self.site])
            j = self.jac[:, self.v]
            j[3:] *= 0.22
            dq = j.T @ np.linalg.solve(j @ j.T + 0.0001 * np.eye(6), np.r_[err, r * 0.22])
            q = np.clip(q + np.clip(dq, -0.19, 0.19), lo + 0.001, hi - 0.001)
        raise ValueError(
            f"Unreachable tip {xyz}. Residual {err.round(4)}, rotation {r.round(4)}, q {q.round(3)}"
        )
