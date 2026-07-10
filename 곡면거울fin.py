from YDLidarX2_python.LidarX2 import LidarX2
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import numpy as np
import sys
from collections import defaultdict
from time import time

# ---------------- LiDAR 연결 ----------------
PORT = "/dev/tty.usbserial-0001"
lidar = LidarX2(PORT)

if not lidar.open():
    print("Cannot open lidar")
    sys.exit(1)

# ---------------- 설정값 ----------------
ACTUATOR_SPEED_MM_S = 8.0
MAX_RANGE = 1000
ANGLE_SECTOR_SIZE = 10
VELOCITY_THRESHOLD_MM_S = ACTUATOR_SPEED_MM_S * 1.6
TIME_WINDOW = 1.0
CURVATURE_THRESHOLD = 0.002


# ---------------- Object Tracker ----------------
class ObjectTracker:
    def __init__(self):
        self.sector_history = defaultdict(list)

    def update(self, angle, distance, timestamp):
        sector_id = int(angle // ANGLE_SECTOR_SIZE)

        self.sector_history[sector_id].append((distance, timestamp))

        self.sector_history[sector_id] = [
            (d, t)
            for d, t in self.sector_history[sector_id]
            if timestamp - t <= TIME_WINDOW
        ]

    def check_mirror(self, angle, distance):

        sector_id = int(angle // ANGLE_SECTOR_SIZE)
        history = self.sector_history[sector_id]

        if len(history) < 3:
            return False, 0

        distances = np.array(
            [d for d, t in history],
            dtype=float
        )

        times = np.array(
            [t for d, t in history],
            dtype=float
        )

        # NaN / Inf 제거
        mask = np.isfinite(distances) & np.isfinite(times)

        distances = distances[mask]
        times = times[mask]

        if len(times) < 3:
            return False, 0

        x = times - times[0]

        # 시간이 모두 같으면 polyfit 불가
        if np.allclose(x, 0):
            return False, 0

        try:
            slope, _ = np.polyfit(x, distances, 1)
        except np.linalg.LinAlgError:
            return False, 0
        except Exception:
            return False, 0

        velocity = -slope

        if velocity >= VELOCITY_THRESHOLD_MM_S:
            return True, velocity

        return False, velocity


# ---------------- 초기화 ----------------
tracker = ObjectTracker()

fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111)

ax.set_xlim(-MAX_RANGE, MAX_RANGE)
ax.set_ylim(-MAX_RANGE, MAX_RANGE)
ax.set_aspect("equal")


# ---------------- 업데이트 ----------------
def update(frame):

    measures = lidar.getMeasures()

    if not measures:
        return

    current_time = time()

    ghost_x = []
    ghost_y = []

    real_x = []
    real_y = []

    for m in measures:

        if not np.isfinite(m.distance):
            continue

        if m.distance <= 0:
            continue

        if m.distance > MAX_RANGE:
            continue

        tracker.update(
            m.angle,
            m.distance,
            current_time
        )

        try:
            is_mirror, velocity = tracker.check_mirror(
                m.angle,
                m.distance
            )
        except Exception as e:
            print(e)
            is_mirror = False

        rad = np.deg2rad(m.angle)

        x = m.distance * np.cos(rad)
        y = m.distance * np.sin(rad)

        if is_mirror:
            ghost_x.append(x)
            ghost_y.append(y)
        else:
            real_x.append(x)
            real_y.append(y)

    ax.clear()

    ax.set_xlim(-MAX_RANGE, MAX_RANGE)
    ax.set_ylim(-MAX_RANGE, MAX_RANGE)
    ax.set_aspect("equal")

    ax.grid(True)

    mirror_status = "Flat / None"

    ax.scatter(
        real_x,
        real_y,
        c="blue",
        s=5,
        label="Normal"
    )

    if len(ghost_x) > 10:

        ghost_x_np = np.array(ghost_x)
        ghost_y_np = np.array(ghost_y)

        mask = np.isfinite(ghost_x_np) & np.isfinite(ghost_y_np)

        ghost_x_np = ghost_x_np[mask]
        ghost_y_np = ghost_y_np[mask]

        if len(ghost_x_np) >= 10:

            try:

                coeffs = np.polyfit(
                    ghost_y_np,
                    ghost_x_np,
                    2
                )

                a = coeffs[0]

                if abs(a) > CURVATURE_THRESHOLD:
                    mirror_status = "Curved Mirror"
                else:
                    mirror_status = "Flat Mirror"

                ax.scatter(
                    ghost_x_np,
                    ghost_y_np,
                    c="red",
                    marker="x",
                    s=40,
                    label="Ghost"
                )

                y_fit = np.linspace(
                    np.min(ghost_y_np),
                    np.max(ghost_y_np),
                    100
                )

                x_fit = np.polyval(
                    coeffs,
                    y_fit
                )

                ax.plot(
                    x_fit,
                    y_fit,
                    color="green",
                    linewidth=3,
                    label="Curve Fit"
                )

            except np.linalg.LinAlgError:
                mirror_status = "Mirror"

    ax.set_title(f"Detection : {mirror_status}")

    ax.legend(loc="upper right")


# ---------------- Animation ----------------
ani = FuncAnimation(
    fig,
    update,
    interval=100,
    cache_frame_data=False
)

plt.show()
