import numpy as np
from filterpy.kalman import KalmanFilter


class RocketTracker3D:
    """
    9-state 3D Kalman Filter tracker.
    State: [x, y, z, vx, vy, vz, ax, ay, az]
    Measures: [x, y, z]
    """

    def __init__(self, initial_measurement):
        self.kf = KalmanFilter(dim_x=9, dim_z=3)
        dt = 0.1
        dt2 = 0.5 * dt**2

        # State transition
        self.kf.F = np.array([
            [1,0,0, dt,0,0,  dt2,0,  0  ],
            [0,1,0, 0,dt,0,  0,  dt2,0  ],
            [0,0,1, 0,0,dt,  0,  0,  dt2],
            [0,0,0, 1,0,0,   dt, 0,  0  ],
            [0,0,0, 0,1,0,   0,  dt, 0  ],
            [0,0,0, 0,0,1,   0,  0,  dt ],
            [0,0,0, 0,0,0,   1,  0,  0  ],
            [0,0,0, 0,0,0,   0,  1,  0  ],
            [0,0,0, 0,0,0,   0,  0,  1  ],
        ])

        # Measure x, y, z only
        self.kf.H = np.zeros((3, 9))
        self.kf.H[0, 0] = 1
        self.kf.H[1, 1] = 1
        self.kf.H[2, 2] = 1

        self.kf.R = np.eye(3) * 16.0
        self.kf.P = np.eye(9) * 500.0
        self.kf.Q = np.eye(9) * 0.3
        self.kf.Q[6:, 6:] *= 2.0   # more uncertainty on acceleration

        x0, y0, z0 = initial_measurement
        self.kf.x = np.array([[x0],[y0],[z0],
                               [60.],[300.],[0.],
                               [0.],[-9.81],[0.]])

        self.history     = [np.array([x0, y0, z0])]
        self.predictions = []
        self.initialized = False
        self._meas_buf   = [initial_measurement]

    def update(self, measurement):
        m = np.array(measurement).reshape(3,1)
        self.kf.predict()
        self.kf.update(m)
        pos = self.kf.x[:3, 0].copy()
        self.history.append(pos)
        self._meas_buf.append(measurement)
        if len(self._meas_buf) >= 5:
            self.initialized = True
        return pos

    def get_position(self):
        return self.kf.x[:3, 0].copy()

    def get_velocity(self):
        return self.kf.x[3:6, 0].copy()

    def get_acceleration(self):
        return self.kf.x[6:9, 0].copy()

    def predict_impact(self, steps=3000):
        """Project forward under gravity to find ground impact point."""
        p  = self.get_position().copy()
        v  = self.get_velocity().copy()
        g  = 9.81
        dt = 0.1
        path = []

        for _ in range(steps):
            v[1] -= g * dt
            p    += v * dt
            path.append(p.copy())
            if p[1] <= 0:
                break

        self.predictions = path
        return path[-1] if path else p

    def time_to_impact(self):
        """Estimate seconds until ground impact from current state."""
        y  = self.get_position()[1]
        vy = self.get_velocity()[1]
        disc = vy**2 + 2 * 9.81 * y
        if disc < 0:
            return 999.0
        t = (vy + np.sqrt(disc)) / 9.81
        return max(t, 0.1)
