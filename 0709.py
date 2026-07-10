from YDLidarX2_python.LidarX2 import LidarX2
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import numpy as np
import signal
import sys
from collections import defaultdict
from time import time

# ---------------- LiDAR 연결 ----------------
PORT = "/dev/tty.usbserial-0001"
lidar = LidarX2(PORT)

if not lidar.open():
    print("Cannot open lidar")
    sys.exit(1)

print("Lidar opened. Real-time polar plot with velocity detection.")

# ---------------- 설정값 ----------------
ACTUATOR_SPEED_MM_S = 8.0       # 리니어 액추에이터 속도 (mm/s)
MAX_RANGE = 1000                # 최대 감지 거리 (mm)
ANGLE_SECTOR_SIZE = 10          # 각도 섹터 크기 (도)

# 임계값은 mm/s 단위로 직접 다룬다 (m/s 변환 왕복하며 생기는 혼선 방지)
# 노이즈 마진을 고려해 액추에이터 속도의 1.5~2배 + 최소 바닥값(노이즈 플로어) 설정
NOISE_FLOOR_MM_S = 20.0         # 라이다 자체 노이즈로 인한 최소 오탐 방지 값 (환경에 맞게 조정 필요)
VELOCITY_THRESHOLD_MM_S = max(ACTUATOR_SPEED_MM_S * 1.6, NOISE_FLOOR_MM_S)

TIME_WINDOW = 1.0                # 속도 계산에 사용할 시간 윈도우 (초)
MIN_SAMPLES_FOR_VELOCITY = 3     # 최소 샘플 수 (노이즈 완화용, 기존 2 -> 3+)

# ---------------- 데이터 저장 구조 ----------------
class ObjectTracker:
    def __init__(self):
        self.sector_history = defaultdict(list)  # {sector_id: [(distance, timestamp), ...]}

    def get_sector_id(self, angle):
        angle = angle % 360  # 음수/360 초과 각도 정규화
        return int(angle // ANGLE_SECTOR_SIZE)

    def update(self, angle, distance, timestamp):
        sector_id = self.get_sector_id(angle)
        self.sector_history[sector_id].append((distance, timestamp))
        self.sector_history[sector_id] = [
            (d, t) for d, t in self.sector_history[sector_id]
            if timestamp - t <= TIME_WINDOW
        ]

    def calculate_velocity_mm_s(self, angle):
        """mm/s 단위로 직접 반환 (변환 왕복 없이)"""
        sector_id = self.get_sector_id(angle)
        history = self.sector_history[sector_id]

        if len(history) < MIN_SAMPLES_FOR_VELOCITY:
            return None

        # 여러 샘플을 선형회귀로 완만하게 -> 노이즈에 덜 민감
        distances = np.array([d for d, t in history])
        times = np.array([t for d, t in history])
        times = times - times[0]  # 수치 안정성

        if times[-1] == 0:
            return None

        # distance = a*t + b 형태로 fit, 기울기가 -velocity (다가올수록 거리 감소)
        slope, _ = np.polyfit(times, distances, 1)
        velocity_mm_s = -slope  # 양수: 다가옴, 음수: 멀어짐
        return velocity_mm_s

    def check_mirror(self, angle):
        velocity = self.calculate_velocity_mm_s(angle)
        if velocity is None:
            return False, None
        if velocity > 0 and velocity >= VELOCITY_THRESHOLD_MM_S:
            return True, velocity
        return False, velocity

# ---------------- 초기화 ----------------
tracker = ObjectTracker()
all_angles = []
all_distances = []
mirror_markers = []

# ---------------- 종료 처리 ----------------
def signal_handler(sig, frame):
    print("\nExiting...")
    lidar.close()
    sys.exit(0)

signal.signal(signal.SIGINT, signal_handler)

# ---------------- Matplotlib 설정 ----------------
fig = plt.figure(figsize=(12, 10))
ax = fig.add_subplot(111, polar=True)
ax.set_theta_zero_location('N')
ax.set_theta_direction(-1)
ax.set_ylim(0, MAX_RANGE)
ax.set_yticks(np.linspace(MAX_RANGE / 5, MAX_RANGE, 5))  # MAX_RANGE에 연동

info_text = ax.text(0.02, 0.98, '', transform=fig.transFigure,
                    verticalalignment='top', fontsize=10,
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

# ---------------- 업데이트 함수 ----------------
def update(frame):
    global all_angles, all_distances, mirror_markers

    measures = lidar.getMeasures()
    if len(measures) == 0:
        return

    current_time = time()

    for m in measures:
        if m.distance <= MAX_RANGE and m.distance > 0:
            all_angles.append(np.deg2rad(m.angle))
            all_distances.append(m.distance)
            tracker.update(m.angle, m.distance, current_time)

    mirror_markers = []
    warning_text = f"Actuator Speed: {ACTUATOR_SPEED_MM_S:.1f} mm/s\n"
    warning_text += f"Threshold: {VELOCITY_THRESHOLD_MM_S:.1f} mm/s\n"

    for m in measures:
        if m.distance <= MAX_RANGE and m.distance > 0:
            is_mirror, velocity = tracker.check_mirror(m.angle)
            if is_mirror:
                mirror_markers.append((np.deg2rad(m.angle), m.distance))
                warning_text += f"\n⚠️ 거울 주의! (각도: {m.angle:.1f}°, 속도: {velocity:.1f} mm/s)"

    ax.clear()
    ax.set_theta_zero_location('N')
    ax.set_theta_direction(-1)
    ax.set_ylim(0, MAX_RANGE)
    ax.set_yticks(np.linspace(MAX_RANGE / 5, MAX_RANGE, 5))
    ax.set_title('LiDAR Mirror Detection System', fontsize=14, pad=20)

    if all_angles:
        ax.scatter(all_angles, all_distances, c='blue', s=5, alpha=0.6, label='Normal')

    if mirror_markers:
        mirror_angles, mirror_dists = zip(*mirror_markers)
        ax.scatter(mirror_angles, mirror_dists, c='red', s=100,
                  marker='x', linewidths=3, label='Mirror Warning!')
        ax.legend(loc='upper right')

    info_text.set_text(warning_text)

    if len(all_angles) > 5000:
        all_angles = all_angles[-3000:]
        all_distances = all_distances[-3000:]

ani = FuncAnimation(fig, update, interval=100)
plt.show()

lidar.close()
