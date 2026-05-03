import numpy as np
from filterpy.kalman import KalmanFilter


class RocketTracker:
    """
    Kalman Filter tracker — same algorithm used in real missile defense systems.
    State vector: [x, y, vx, vy, ax, ay]
    """

    def __init__(self, initial_measurement):
        self.kf = KalmanFilter(dim_x=6, dim_z=2)
        dt = 0.1

        # State transition matrix (physics model)
        self.kf.F = np.array([
            [1, 0, dt, 0,  0.5*dt**2, 0        ],
            [0, 1, 0,  dt, 0,         0.5*dt**2],
            [0, 0, 1,  0,  dt,        0        ],
            [0, 0, 0,  1,  0,         dt       ],
            [0, 0, 0,  0,  1,         0        ],
            [0, 0, 0,  0,  0,         1        ],
        ])

        # Measurement matrix (we measure x and y only)
        self.kf.H = np.array([
            [1, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0],
        ])

        self.kf.R = np.eye(2) * 9.0       # measurement noise
        self.kf.P = np.eye(6) * 500.0     # initial uncertainty
        self.kf.Q = np.eye(6) * 0.5       # process noise

        x0, y0 = initial_measurement
        self.kf.x = np.array([[x0], [y0], [100.], [300.], [0.], [-9.81]])

        self.history = [(x0, y0)]
        self.predictions = []

    def update(self, measurement):
        """Feed new radar measurement into the filter."""
        self.kf.predict()
        z = np.array([[measurement[0]], [measurement[1]]])
        self.kf.update(z)
        est_x = self.kf.x[0, 0]
        est_y = self.kf.x[1, 0]
        self.history.append((est_x, est_y))
        return est_x, est_y

    def predict_impact(self, steps=2000):
        """
        Predict where the rocket will hit the ground.
        Uses current state + physics to project forward.
        """
        x  = self.kf.x[0, 0]
        y  = self.kf.x[1, 0]
        vx = self.kf.x[2, 0]
        vy = self.kf.x[3, 0]
        dt = 0.1
        g  = 9.81
        path = []

        for _ in range(steps):
            vy -= g * dt
            x  += vx * dt
            y  += vy * dt
            path.append((x, y))
            if y <= 0:
                break

        self.predictions = path
        if path:
            return path[-1]  # predicted impact point
        return (x, 0)

    def get_velocity(self):
        return (self.kf.x[2, 0], self.kf.x[3, 0])

    def get_position(self):
        return (self.kf.x[0, 0], self.kf.x[1, 0])
