#!/usr/bin/env python3
"""
Constant-velocity Kalman filtering for the mocap object state.
"""
import numpy as np


class ConstantVelocityKF(object):
    """
    6-state [p(3), v(3)] Kalman filter with a white-acceleration model.
    """

    def __init__(self, sigma_a, sigma_meas):
        self.sigma_a = float(sigma_a)
        self.sigma_meas = float(sigma_meas)
        self.x = None
        self.P = None

    def reset(self, z):
        self.x = np.concatenate([np.asarray(z, dtype=np.float64).reshape(3),
                                 np.zeros(3)])
        # Position is trusted (it is the measurement); velocity is unknown.
        self.P = np.diag([self.sigma_meas ** 2] * 3 + [1.0] * 3)

    def update(self, z, dt):
        z = np.asarray(z, dtype=np.float64).reshape(3)
        if self.x is None or dt <= 0.0:
            self.reset(z)
            return self.pos(), self.vel()

        I3 = np.eye(3)
        F = np.block([[I3, dt * I3], [np.zeros((3, 3)), I3]])
        Q = (self.sigma_a ** 2) * np.block(
            [[dt ** 4 / 4.0 * I3, dt ** 3 / 2.0 * I3],
             [dt ** 3 / 2.0 * I3, dt ** 2 * I3]])
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q

        H = np.hstack([I3, np.zeros((3, 3))])
        R = (self.sigma_meas ** 2) * I3
        y = z - H @ self.x
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(6) - K @ H) @ self.P
        return self.pos(), self.vel()

    def pos(self):
        return np.zeros(3) if self.x is None else self.x[:3].copy()

    def vel(self):
        return np.zeros(3) if self.x is None else self.x[3:].copy()


class AngularRateEstimator(object):
    """
    World-frame angular velocity from a stream of orientations.
    """

    def __init__(self, sigma_alpha, sigma_meas):
        self.kf = ConstantVelocityKF(sigma_alpha, sigma_meas)
        self.phi = np.zeros(3)
        self.prev_rot = None

    def reset(self, rot=None):
        self.phi = np.zeros(3)
        self.prev_rot = rot
        self.kf.reset(self.phi)

    def update(self, rot, dt):
        if self.prev_rot is None or dt <= 0.0:
            self.reset(rot)
            return np.zeros(3)
        self.phi = self.phi + (rot * self.prev_rot.inv()).as_rotvec()
        self.prev_rot = rot
        _phi, omega = self.kf.update(self.phi, dt)
        return omega
