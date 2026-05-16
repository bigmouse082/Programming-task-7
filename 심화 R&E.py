import numpy as np
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC, OneClassSVM
from sklearn.calibration import CalibratedClassifierCV
from dataclasses import dataclass

DOF = 5
def dh_transform(a, alpha, d, theta):
    return np.array([
        [np.cos(theta), -np.sin(theta)*np.cos(alpha),  np.sin(theta)*np.sin(alpha), a*np.cos(theta)],
        [np.sin(theta),  np.cos(theta)*np.cos(alpha), -np.cos(theta)*np.sin(alpha), a*np.sin(theta)],
        [0,              np.sin(alpha),                np.cos(alpha),               d],
        [0,              0,                            0,                           1]
    ])
link_lengths = [0.3, 0.3, 0.2, 0.1, 0.15]   # 원하는 길이로 확장
joint_bounds = [
    (-np.deg2rad(135), np.deg2rad(135)),  # J1 (z축)
    (-np.deg2rad(45), np.deg2rad(225)),  # J2 (x축)
    (-np.deg2rad(135), np.deg2rad(135)),  # J3 (x축)
    (-np.deg2rad(135), np.deg2rad(135)),  # J4 (x축)
    (-np.deg2rad(45), np.deg2rad(225)),  # J5 (z축)
]
np.random.seed(42)

# ----------------- Cubic Polynomial -----------------
def cubic_poly(start,goal,steps=50):
    traj=[]
    for t in np.linspace(0,1,steps):
        s=3*t**2-2*t**3   # smoothstep
        traj.append(start+(goal-start)*s)
    return np.array(traj)

def dh_transform(a, alpha, d, theta):
    """
    Denavit-Hartenberg 변환행렬
    a: 링크 길이
    alpha: 링크 트위스트 (rad)
    d: 링크 offset (z축 이동)
    theta: 관절 회전각 (rad)
    """
    return np.array([
        [np.cos(theta), -np.sin(theta)*np.cos(alpha),  np.sin(theta)*np.sin(alpha), a*np.cos(theta)],
        [np.sin(theta),  np.cos(theta)*np.cos(alpha), -np.cos(theta)*np.sin(alpha), a*np.sin(theta)],
        [0,              np.sin(alpha),                np.cos(alpha),               d],
        [0,              0,                            0,                           1]
    ])
def forward_kinematics_3d(joint_angles):
    """
    joint_angles: [θ1, θ2, θ3, θ4, θ5]
    반환: 각 관절 좌표 (엔드이펙터까지)
    """
    T = np.eye(4)
    coords = [T[:3, 3]]

    # J1: z축 회전 (yaw)
    T = T @ dh_transform(0, np.pi/2, link_lengths[0], joint_angles[0])
    coords.append(T[:3, 3])

    # J2: x축 회전 (pitch)
    T = T @ dh_transform(link_lengths[1], 0, 0, joint_angles[1])
    coords.append(T[:3, 3])

    # J3: x축 회전 (pitch)
    T = T @ dh_transform(link_lengths[2], 0, 0, joint_angles[2])
    coords.append(T[:3, 3])

    # J4: x축 회전 (pitch)
    T = T @ dh_transform(link_lengths[3], 0, 0, joint_angles[3])
    coords.append(T[:3, 3])

    # J5: z축 회전 (roll) + 말단 오프셋
    T = T @ dh_transform(0, np.pi/2, link_lengths[4], joint_angles[4])
    coords.append(T[:3, 3])

    return np.array(coords)

def print_zero_pose_state_and_plot():
    """모든 관절각=0(rad)에서 좌표/EE 상태를 출력하고 3D로 시각화."""
    q0 = np.zeros(DOF)
    coords = forward_kinematics_3d(q0)
    ee = coords[-1]

    print("=== Zero-angle pose (all joints = 0 rad) ===")
    print(f"Joint angles q0: {q0}")
    for i, p in enumerate(coords):
        print(f"P{i}: {p}")  # P0=베이스, P1~P5=각 조인트 위치
    print(f"End-effector (EE): {ee}\n")

    # 간단 시각화(타깃은 EE와 같게 두어 별표가 같은 점에 찍히도록)
    visualize_3d_only(
        target=ee,
        joint_angles=q0,
        gbest_positions_history=[],
        iteration_count=0,
        current_error=0.0,
        total_evaluations=0,
        obstacles=None,
        block=True  # 초기 상태는 한 번 보여주고 닫으면 진행
    )
    return q0, coords, ee


# ✅ 장애물 좌표 랜덤 생성
def random_obstacles(n=3, radius=0.8, z_min=0.05, z_max=0.6):
    """
    n개의 장애물을 로봇팔 작업공간 내 (x>0, y>0, z>0)에 무작위로 생성
    """
    obs = []
    for _ in range(n):
        while True:
            # ✅ x>0, y>0, z>0 범위로 제한
            p = np.random.uniform(
                low=[0.0, 0.0, max(0.0, z_min)],
                high=[radius, radius, z_max]
            )

            # ✅ 작업반경 안쪽만 허용
            if np.linalg.norm(p) <= radius and p[2] > 0.0:
                obs.append(p)
                break
    return obs

def segment_point_distance(p0, p1, p):
    """선분 p0-p1와 점 p 사이의 최소 거리"""
    v = p1 - p0
    denom = np.dot(v, v) + 1e-9
    t = np.dot(p - p0, v) / denom
    t = np.clip(t, 0.0, 1.0)
    nearest = p0 + t * v
    return np.linalg.norm(nearest - p)
def segment_segment_distance(p1, p2, q1, q2):
    """
    선분 p1-p2 와 q1-q2 사이 최소 거리
    """
    u = p2 - p1
    v = q2 - q1
    w0 = p1 - q1

    a = np.dot(u, u) + 1e-12
    b = np.dot(u, v)
    c = np.dot(v, v) + 1e-12
    d = np.dot(u, w0)
    e = np.dot(v, w0)

    denom = a * c - b * b
    if denom < 1e-12:
        # 거의 평행한 경우: 끝점들 거리로 근사
        d1 = np.linalg.norm(p1 - q1)
        d2 = np.linalg.norm(p1 - q2)
        d3 = np.linalg.norm(p2 - q1)
        d4 = np.linalg.norm(p2 - q2)
        return min(d1, d2, d3, d4)

    sc = (b * e - c * d) / denom
    tc = (a * e - b * d) / denom

    sc = np.clip(sc, 0.0, 1.0)
    tc = np.clip(tc, 0.0, 1.0)

    pc = p1 + sc * u
    qc = q1 + tc * v

    return np.linalg.norm(pc - qc)
def self_collision_penalty(coords,
                           arm_radius=0.05,   # 링크 반경 (4cm)
                           hard=True,
                           w_self=10.0):
    """
    coords: forward_kinematics_3d 결과 (각 관절 좌표 배열, shape = [N,3])
    arm_radius: 각 링크를 캡슐로 봤을 때 반지름 (m 단위)
    hard=True 일 때:
        - 링크-링크 최소 거리가 2*arm_radius 미만이면 즉시 1e6 반환 (충돌)
    """
    n = len(coords)
    if n < 3:
        return 0.0

    min_d = np.inf
    hard_thresh = 2.0 * arm_radius      # 링크 중심 간 최소 거리
    soft_thresh = 3.0 * arm_radius      # soft 모드용 여유 구간

    # 인접 링크(i,i+1)는 같은 관절 공유 → 보통 자기충돌 허용
    for i in range(n - 1):
        p1, p2 = coords[i], coords[i + 1]
        for j in range(i + 2, n - 1):
            q1, q2 = coords[j], coords[j + 1]
            d = segment_segment_distance(p1, p2, q1, q2)
            min_d = min(min_d, d)

            if hard and d < hard_thresh:
                return 1e6  # 자기충돌

    if not hard and min_d < soft_thresh:
        # 부드러운 패널티를 쓰고 싶을 때용 (지금은 hard만 사용)
        return w_self * (soft_thresh - min_d)

    return 0.0

def compute_cost(joint_angles, target,
                 obstacles=None,
                 obs_radius=0.15,
                 w_obs=10.0,
                 arm_radius=0.05,
                 w_self=10.0):
    """
    주어진 관절각에 대한 비용:
    - 기본: EE-타깃 거리
    - 장애물:
        * 링크-장애물 거리 < arm_radius + obs_radius 이면 충돌 → 매우 큰 페널티
        * 너무 가까우면(2*obs_radius 이내) 부드러운 페널티
    - 자기충돌:
        * 링크-링크 거리 < 2*arm_radius 이면 충돌 → 매우 큰 페널티
    """
    # 기본: EE와 타깃 거리
    ee = forward_kinematics_3d(joint_angles)[-1]
    base = np.linalg.norm(ee - target)

    coords = forward_kinematics_3d(joint_angles)

    # --- 장애물 충돌 체크 ---
    if obstacles is not None and len(obstacles) > 0:
        min_d = np.inf
        collision = False
        for k in range(1, len(coords)):
            p0, p1 = coords[k-1], coords[k]
            for obs in obstacles:
                d = segment_point_distance(p0, p1, obs)
                min_d = min(min_d, d)
                # 링크 두께(arm_radius) + 장애물 반경(obs_radius) 고려
                if d < (arm_radius + obs_radius):
                    collision = True

        if collision:
            return 1e6 + base  # 하드 제약

        # 소프트 제약: 너무 가까우면 패널티
        safe_margin = 2.0 * obs_radius
        if min_d < safe_margin:
            base += w_obs * (safe_margin - min_d)

    # --- 자기충돌 체크 ---
    self_pen = self_collision_penalty(
        coords,
        arm_radius=arm_radius,
        hard=True,
        w_self=w_self
    )
    if self_pen >= 1e6:
        return 1e6 + base  # 자기충돌 시 바로 탈락

    # (soft 모드 쓰고 싶으면 base += self_pen 으로 합산 가능)

    return base

def random_reachable_target(link_lengths,
                            z_min=0.5, z_max=None,
                            positive_only=True,  # 양의 8분면 사용
                            eps=1e-3):
    """
    로봇팔이 실제 닿을 수 있는 작업 공간 내에서 목표 지점 생성
    x>0, y>0, z>0.5 영역에서만 생성 (positive_only=True, z_min>=0.5)
    """
    R_max = sum(link_lengths) * 0.7
    R_min = min(link_lengths) * 0.4
    if z_max is None:
        z_max = R_max  # z 상한을 작업반경과 맞춤

    # 양의 8분면 + z 하한 0.5 보장
    low  = np.array([eps, eps, max(z_min, 0.5 + eps)])
    high = np.array([R_max, R_max, min(z_max, R_max)])

    while True:
        point = np.random.uniform(low=low, high=high)
        r = np.linalg.norm(point)
        if (point[0] > 0.0 and point[1] > 0.0 and point[2] > 0.5) and (R_min < r <= R_max):
            return point

def visualize_3d_only(target, joint_angles, gbest_positions_history,
                      iteration_count, current_error, total_evaluations,
                      obstacles=None, block=True):
    arm_coords = forward_kinematics_3d(joint_angles)
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')

    # gbest EE 경로
    if len(gbest_positions_history) > 0:
        traj = np.array([forward_kinematics_3d(a)[-1] for a in gbest_positions_history])
        ax.plot(traj[:, 0], traj[:, 1], traj[:, 2],
                '--', color='gray', alpha=0.6, linewidth=1.5,
                label='End-effector Path (gbest)')

    # 로봇팔
    ax.plot(arm_coords[:, 0], arm_coords[:, 1], arm_coords[:, 2],
            '-o', linewidth=3.5, markersize=7, color='blue', label="Robot Arm")

    # 타깃 & EE
    ax.scatter(*target, color='red', s=150, label="Target", marker='*')
    ax.scatter(*arm_coords[-1], color='green', s=120, label="End Effector", marker='o')

    # 장애물
    if obstacles is not None:
        # label이 중복되지 않게 한 번만
        added = False
        for obs in obstacles:
            if not added:
                ax.scatter(*obs, color='black', s=80, marker='X', label="Obstacle")
                added = True
            else:
                ax.scatter(*obs, color='black', s=80, marker='X')

    ax.set_title(f"Iteration {iteration_count}\nBest Error: {current_error:.8f} | Total Evals: {total_evaluations}")
    ax.set_xlim([-1, 1]); ax.set_ylim([-1, 1]); ax.set_zlim([-1, 1])
    ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    if block:
        plt.show()
    else:
        # 애니메이션/중간상태용 (스크립트 계속 진행)
        plt.show(block=False)
        plt.pause(0.001)
        plt.close(fig)

def visualize_full_results(final_target, final_angles,
                           gbest_positions_history, gbest_fitness_history):
    final_coords = forward_kinematics_3d(final_angles)
    fig = plt.figure(figsize=(18, 5))

    # 1) 3D 최종 자세 + gbest EE 경로
    ax1 = fig.add_subplot(131, projection='3d')
    if len(gbest_positions_history) > 0:
        traj = np.array([forward_kinematics_3d(a)[-1] for a in gbest_positions_history])
        ax1.plot(traj[:, 0], traj[:, 1], traj[:, 2],
                 '--', color='gray', alpha=0.6, linewidth=1.5,
                 label='End-effector Path (gbest)')
    arm_coords = forward_kinematics_3d(final_angles)
    ax1.plot(arm_coords[:, 0], arm_coords[:, 1], arm_coords[:, 2],
             '-o', linewidth=3, markersize=6, color='blue',
             label="Final Arm (gbest)")
    ax1.scatter(*final_target, color='red', s=100, label="Final Target", marker='*')
    ax1.scatter(*final_coords[-1], color='green', s=80, label="End Effector", marker='o')
    ax1.set_title(f"Final Configuration\n({len(gbest_positions_history)} Iterations)",
                  fontsize=13, fontweight='bold')
    ax1.set_xlim([-1, 1]); ax1.set_ylim([-1, 1]); ax1.set_zlim([-1, 1])
    ax1.set_xlabel('X'); ax1.set_ylabel('Y'); ax1.set_zlabel('Z')
    ax1.legend()

    # 2) 상대 오차 수렴 곡선
    ax2 = fig.add_subplot(132)
    iters = np.arange(1, len(gbest_fitness_history) + 1)
    rel_errors = []
    # final_target 기준 상대오차 (혹은 필요하면 각 step의 target을 따로 넣어도 됨)
    denom = max(np.linalg.norm(final_target), 1e-9)
    for e in gbest_fitness_history:
        rel_errors.append(e / denom)
    if len(rel_errors) > 0:
        ax2.plot(iters, rel_errors, 'b-', linewidth=2, alpha=0.85)
    ax2.set_title(f'Convergence (Relative Error, {len(rel_errors)} iters)',
                  fontsize=13, fontweight='bold')
    ax2.set_xlabel('Iteration'); ax2.set_ylabel('Relative Error')
    ax2.set_yscale('log')
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim([1, max(1, len(rel_errors))])

    # 3) gbest 관절각 변화
    ax3 = fig.add_subplot(133)
    if len(gbest_positions_history) > 0:
        history_array = np.array(gbest_positions_history)
        iters_j = np.arange(1, history_array.shape[0] + 1)
        colors = ['red', 'blue', 'green', 'orange', 'purple']
        for i in range(DOF):
            ax3.plot(iters_j, history_array[:, i],
                     color=colors[i % len(colors)],
                     linewidth=2, label=f'Joint {i+1}', alpha=0.9)
        ax3.set_xlim([1, history_array.shape[0]])
    ax3.set_title(f'Joint Angles (gbest, {len(gbest_positions_history)} iters)',
                  fontsize=13, fontweight='bold')
    ax3.set_xlabel('Iteration'); ax3.set_ylabel('Angle (rad)')
    ax3.grid(True, alpha=0.3)
    ax3.legend(ncol=2)

    plt.tight_layout()
    plt.show()

#===================알고리즘==============================================================

def base_cost_wrapper(current_target):
    def g(Xb):
        ee = np.array([forward_kinematics_3d(x)[-1] for x in Xb])
        d = np.linalg.norm(ee - current_target[None, :], axis=1)
        return float(d.mean())
    return g

def fitness(base_cost, obstacles, obs_radius=0.15, reduction="mean"):
    """
    PSO fitness 함수 (Hard Constraint 적용)
    - 타깃 도달을 반드시 보장
    - 장애물 반경 내로 들어가면 무효 처리
    """
    def f(Xb):
        # --- 타깃 거리 (최우선) ---
        base = base_cost(Xb)

        # --- Hard Constraint: 장애물 체크 ---
        # --- Hard Constraint: 장애물 체크 (링크 전체 검사) ---
        if obstacles is not None and len(obstacles) > 0:
            for x in Xb:
                coords = forward_kinematics_3d(x)  # 모든 관절 좌표
                for k in range(1, len(coords)):
                    p0, p1 = coords[k-1], coords[k]
                    for obs in obstacles:
                        # 선분-점 최소 거리 계산
                        v = p1 - p0
                        t = np.dot(obs - p0, v) / (np.dot(v, v) + 1e-9)
                        t = np.clip(t, 0.0, 1.0)
                        nearest = p0 + t * v
                        d = np.linalg.norm(nearest - obs)
                        if d < obs_radius:   # 🚫 충돌
                            return 1e6

        # --- 최종 합산 ---
        return base

    return f
DIMENSIONS=DOF
POPULATION=20
V_MAX=10.0  # 각도 단위에 맞게 증가
c1=1.5
c2=1.5
CONVERGENCE=1e-7


def initialize_pso_swarm():
    swarm=[]
    for _ in range(POPULATION):
        pos=np.array([np.random.uniform(*joint_bounds[j]) for j in range(DOF)])
        vel=np.random.uniform(-V_MAX,V_MAX,DOF)
        swarm.append({'pos':pos,'vel':vel,'pbest_pos':pos.copy(),'pbest_fit':np.inf})
    return swarm


def pso_step(swarm, target, inertia,
             obstacles=None,
             obs_radius=0.10,
             w_obs=10.0,
             arm_radius=0.05,
             w_self=10.0):
    best_pos = None
    best_fit = np.inf
    evals = 0

    for p in swarm:
        fit = compute_cost(p['pos'], target,
                           obstacles=obstacles,
                           obs_radius=obs_radius,
                           w_obs=w_obs,
                           arm_radius=arm_radius,
                           w_self=w_self)
        evals += 1

        if fit < p['pbest_fit']:
            p['pbest_fit'] = fit
            p['pbest_pos'] = p['pos'].copy()

        if fit < best_fit:
            best_fit = fit
            best_pos = p['pos'].copy()

    for p in swarm:
        r1, r2 = np.random.rand(2)
        cog = c1 * r1 * (p['pbest_pos'] - p['pos'])
        soc = c2 * r2 * (best_pos - p['pos'])
        p['vel'] = inertia * p['vel'] + cog + soc
        p['vel'] = np.clip(p['vel'], -V_MAX, V_MAX)
        p['pos'] = p['pos'] + p['vel']

        for i in range(DOF):
            p['pos'][i] = np.clip(p['pos'][i], *joint_bounds[i])

    return best_pos, best_fit, evals

def pso(target, obstacles,
        max_iterations=100,
        inertia_init=0.5,
        inertia_decay=0.99,
        visualize_every=0,
        w_obs=10.0,
        obs_radius=0.10,
        arm_radius=0.05,
        w_self=10.0):
    gbest_positions_history = []
    gbest_fitness_history = []
    total_evaluations = 0

    swarm = initialize_pso_swarm()
    inertia = inertia_init

    # 🔥 전체 스웜 중에서 진짜로 제일 좋은 놈을 gbest로 선택
    gbest_pos = None
    gbest_fitness = np.inf
    for p in swarm:
        f = compute_cost(p['pos'], target,
                        obstacles=obstacles,
                        obs_radius=obs_radius,
                        w_obs=w_obs,
                        arm_radius=arm_radius,
                        w_self=w_self)
        if f < gbest_fitness:
            gbest_fitness = f
            gbest_pos = p['pos'].copy()


    visualize_3d_only(target, gbest_pos,
                      gbest_positions_history,
                      0, gbest_fitness,
                      total_evaluations,
                      obstacles=obstacles)

    for iteration in range(max_iterations):
        best_pos, best_fit, evals = pso_step(
            swarm, target, inertia,
            obstacles=obstacles,
            obs_radius=obs_radius,
            w_obs=w_obs,
            arm_radius=arm_radius,
            w_self=w_self
        )
        total_evaluations += evals

        if best_fit < gbest_fitness:
            gbest_fitness = best_fit
            gbest_pos = best_pos.copy()

        gbest_positions_history.append(gbest_pos.copy())
        gbest_fitness_history.append(gbest_fitness)

        if gbest_fitness < CONVERGENCE:
            print(f"Converged at iteration {iteration+1}")
            break

        inertia *= inertia_decay
    visualize_3d_only(target, gbest_pos,
                  gbest_positions_history,
                  iteration+1, gbest_fitness,
                  total_evaluations,
                  obstacles=obstacles)

    return gbest_pos, gbest_fitness, gbest_positions_history, gbest_fitness_history, total_evaluations
def angle_wrap_deg(angle):
    """
    각도를 -180 ~ 180 범위로 wrapping
    """
    wrapped = (angle + 180) % 360 - 180
    return wrapped
def run_pso(target, obstacles,
            target_margin=1.0,
            w_margin=0.5,
            reduction="mean"):
    return pso(target, obstacles,
               max_iterations=100,
               inertia_init=0.5,
               inertia_decay=0.99,
               visualize_every=50,
               w_obs=10.0,
               obs_radius=0.10)

if __name__ == "__main__":
    q0, coords0, ee0 = print_zero_pose_state_and_plot()

    # 🎯 목표 지점 5개
    targets = [
        np.array([0.085450, 0.448055, 0.532213]),
        np.array([0.314896, 0.084282, 0.551988]),
        np.array([0.057731, 0.327241, 0.611637]),
        np.array([0.334973, 0.373824, 0.520868]),
        np.array([0.182041, 0.188898, 0.506619]),
    ]

    # 🚧 장애물 5세트 (각 타깃마다 3개씩)
    obstacles_list = [
        [
            np.array([0.192472, 0.261711, 0.522526]),
            np.array([0.532872, 0.432930, 0.065958]),
            np.array([0.203537, 0.045508, 0.526657]),
        ],
        [
            np.array([0.111317, 0.366963, 0.530625]),
            np.array([0.517128, 0.171060, 0.400258]),
            np.array([0.206760, 0.531881, 0.524471]),
        ],
        [
            np.array([0.038818, 0.130660, 0.113773]),
            np.array([0.352425, 0.231750, 0.330335]),
            np.array([0.239926, 0.038123, 0.254716]),
        ],
        [
            np.array([0.258933, 0.083260, 0.491159]),
            np.array([0.315866, 0.502214, 0.069794]),
            np.array([0.239926, 0.038123, 0.254716]),
        ],
        [
            np.array([0.078981, 0.240349, 0.402471]),
            np.array([0.257766, 0.148395, 0.554456]),
            np.array([0.216737, 0.218838, 0.574927]),
        ],
    ]

    all_final_angles = []
    all_final_errors = []

    for idx, (target, obstacles) in enumerate(zip(targets, obstacles_list), start=1):
        print("\n" + "=" * 60)
        print(f"★ Target #{idx}: {target}")
        print(f"★ Obstacles #{idx}:")
        for i, obs in enumerate(obstacles, start=1):
            print(f"   Obs{i} = {obs}")
        print("=" * 60)

        (final_angles, final_error,
         gbest_positions_history, gbest_fitness_history, total_evaluations) = run_pso(
            target,
            obstacles
        )

        all_final_angles.append(final_angles.copy())
        all_final_errors.append(final_error)

        # — 각도 보정 & 출력 —
        angles_adj = final_angles.copy()
        angles_adj[1] += np.deg2rad(-90)
        angles_adj[4] += np.deg2rad(-90)
        angles_deg = np.degrees(angles_adj)
        angles_deg = np.array([angle_wrap_deg(a) for a in angles_deg])

        angles_str = ", ".join([f"{ang:7.2f}" for ang in angles_deg])

        print(f"[Target #{idx}] 최종 관절각(deg): {angles_str}")
        print(f"[Target #{idx}] 오차: {final_error:.10f} m")
        print(f"[Target #{idx}] 평가 횟수: {total_evaluations}")

    # 전체 요약 출력
    print("\n\n==================== 전체 요약 ====================")
    for idx, (target, q, err) in enumerate(zip(targets, all_final_angles, all_final_errors), start=1):
        angles_adj = q.copy()
        angles_adj[1] += np.deg2rad(-90)
        angles_adj[4] += np.deg2rad(-90)

        angles_deg = np.degrees(angles_adj)
        angles_deg = np.array([angle_wrap_deg(a) for a in angles_deg])
        angles_str = ", ".join([f"{ang:7.2f}" for ang in angles_deg])

        print(f"\n[Target #{idx}] 타깃: {target}")
        print(f"[Target #{idx}] 각도: {angles_str}")
        print(f"[Target #{idx}] 최종 오차: {err:.10f} m")
