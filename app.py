import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import gradio as gr

DOF = 5
link_lengths = [0.3, 0.3, 0.2, 0.1, 0.15]
joint_bounds = [
    (-np.deg2rad(135), np.deg2rad(135)),
    (-np.deg2rad(45), np.deg2rad(225)),
    (-np.deg2rad(135), np.deg2rad(135)),
    (-np.deg2rad(135), np.deg2rad(135)),
    (-np.deg2rad(45), np.deg2rad(225)),
]

POPULATION = 20
V_MAX = 0.25  # rad/update. Render에서 너무 크게 튀지 않게 제한
C1 = 1.5
C2 = 1.5
CONVERGENCE = 1e-7


def dh_transform(a, alpha, d, theta):
    return np.array([
        [np.cos(theta), -np.sin(theta) * np.cos(alpha),  np.sin(theta) * np.sin(alpha), a * np.cos(theta)],
        [np.sin(theta),  np.cos(theta) * np.cos(alpha), -np.cos(theta) * np.sin(alpha), a * np.sin(theta)],
        [0,              np.sin(alpha),                  np.cos(alpha),                 d],
        [0,              0,                              0,                             1],
    ])


def forward_kinematics_3d(joint_angles):
    T = np.eye(4)
    coords = [T[:3, 3]]

    T = T @ dh_transform(0, np.pi / 2, link_lengths[0], joint_angles[0])
    coords.append(T[:3, 3])

    T = T @ dh_transform(link_lengths[1], 0, 0, joint_angles[1])
    coords.append(T[:3, 3])

    T = T @ dh_transform(link_lengths[2], 0, 0, joint_angles[2])
    coords.append(T[:3, 3])

    T = T @ dh_transform(link_lengths[3], 0, 0, joint_angles[3])
    coords.append(T[:3, 3])

    T = T @ dh_transform(0, np.pi / 2, link_lengths[4], joint_angles[4])
    coords.append(T[:3, 3])

    return np.array(coords)


def segment_point_distance(p0, p1, p):
    v = p1 - p0
    t = np.dot(p - p0, v) / (np.dot(v, v) + 1e-9)
    t = np.clip(t, 0.0, 1.0)
    nearest = p0 + t * v
    return np.linalg.norm(nearest - p)


def segment_segment_distance(p1, p2, q1, q2):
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
        return min(
            np.linalg.norm(p1 - q1),
            np.linalg.norm(p1 - q2),
            np.linalg.norm(p2 - q1),
            np.linalg.norm(p2 - q2),
        )

    sc = np.clip((b * e - c * d) / denom, 0.0, 1.0)
    tc = np.clip((a * e - b * d) / denom, 0.0, 1.0)
    pc = p1 + sc * u
    qc = q1 + tc * v
    return np.linalg.norm(pc - qc)


def self_collision_penalty(coords, arm_radius=0.05):
    hard_thresh = 2.0 * arm_radius
    for i in range(len(coords) - 1):
        p1, p2 = coords[i], coords[i + 1]
        for j in range(i + 2, len(coords) - 1):
            q1, q2 = coords[j], coords[j + 1]
            if segment_segment_distance(p1, p2, q1, q2) < hard_thresh:
                return 1e6
    return 0.0


def compute_cost(joint_angles, target, obstacles=None, obs_radius=0.10, w_obs=10.0, arm_radius=0.05):
    coords = forward_kinematics_3d(joint_angles)
    ee = coords[-1]
    base = np.linalg.norm(ee - target)

    if obstacles is not None and len(obstacles) > 0:
        min_d = np.inf
        for k in range(1, len(coords)):
            p0, p1 = coords[k - 1], coords[k]
            for obs in obstacles:
                d = segment_point_distance(p0, p1, obs)
                min_d = min(min_d, d)
                if d < (arm_radius + obs_radius):
                    return 1e6 + base
        safe_margin = 2.0 * obs_radius
        if min_d < safe_margin:
            base += w_obs * (safe_margin - min_d)

    if self_collision_penalty(coords, arm_radius=arm_radius) >= 1e6:
        return 1e6 + base

    return base


def initialize_pso_swarm(rng, population):
    swarm = []
    for _ in range(population):
        pos = np.array([rng.uniform(*joint_bounds[j]) for j in range(DOF)])
        vel = rng.uniform(-V_MAX, V_MAX, DOF)
        swarm.append({"pos": pos, "vel": vel, "pbest_pos": pos.copy(), "pbest_fit": np.inf})
    return swarm


def pso_step(swarm, target, inertia, rng, obstacles=None, obs_radius=0.10, arm_radius=0.05):
    best_pos = None
    best_fit = np.inf
    evals = 0

    for p in swarm:
        fit = compute_cost(p["pos"], target, obstacles=obstacles, obs_radius=obs_radius, arm_radius=arm_radius)
        evals += 1

        if fit < p["pbest_fit"]:
            p["pbest_fit"] = fit
            p["pbest_pos"] = p["pos"].copy()

        if fit < best_fit:
            best_fit = fit
            best_pos = p["pos"].copy()

    if best_pos is None:
        return None, np.inf, evals

    for p in swarm:
        r1, r2 = rng.random(2)
        cognitive = C1 * r1 * (p["pbest_pos"] - p["pos"])
        social = C2 * r2 * (best_pos - p["pos"])
        p["vel"] = inertia * p["vel"] + cognitive + social
        p["vel"] = np.clip(p["vel"], -V_MAX, V_MAX)
        p["pos"] = p["pos"] + p["vel"]

        for i in range(DOF):
            p["pos"][i] = np.clip(p["pos"][i], *joint_bounds[i])

    return best_pos, best_fit, evals


def pso(target, obstacles, max_iterations=70, population=20, inertia_init=0.5, inertia_decay=0.99, seed=42):
    rng = np.random.default_rng(seed)
    swarm = initialize_pso_swarm(rng, population)
    inertia = inertia_init

    gbest_pos = None
    gbest_fitness = np.inf
    total_evaluations = 0
    gbest_positions_history = []
    gbest_fitness_history = []

    for p in swarm:
        fit = compute_cost(p["pos"], target, obstacles=obstacles)
        total_evaluations += 1
        if fit < gbest_fitness:
            gbest_fitness = fit
            gbest_pos = p["pos"].copy()

    for _ in range(max_iterations):
        best_pos, best_fit, evals = pso_step(swarm, target, inertia, rng, obstacles=obstacles)
        total_evaluations += evals

        if best_pos is not None and best_fit < gbest_fitness:
            gbest_fitness = best_fit
            gbest_pos = best_pos.copy()

        gbest_positions_history.append(gbest_pos.copy())
        gbest_fitness_history.append(gbest_fitness)

        if gbest_fitness < CONVERGENCE:
            break
        inertia *= inertia_decay

    return gbest_pos, gbest_fitness, gbest_positions_history, gbest_fitness_history, total_evaluations


def angle_wrap_deg(angle):
    return (angle + 180) % 360 - 180


def make_result_figure(target, obstacles, final_angles, gbest_positions_history, gbest_fitness_history):
    fig = plt.figure(figsize=(15, 5))

    ax1 = fig.add_subplot(131, projection="3d")
    arm_coords = forward_kinematics_3d(final_angles)
    ax1.plot(arm_coords[:, 0], arm_coords[:, 1], arm_coords[:, 2], "-o", linewidth=3, markersize=6, label="Robot Arm")
    ax1.scatter(*target, s=120, marker="*", label="Target")
    ax1.scatter(*arm_coords[-1], s=80, marker="o", label="End Effector")

    if obstacles is not None:
        for i, obs in enumerate(obstacles):
            ax1.scatter(*obs, s=80, marker="X", label="Obstacle" if i == 0 else None)

    if len(gbest_positions_history) > 0:
        traj = np.array([forward_kinematics_3d(q)[-1] for q in gbest_positions_history])
        ax1.plot(traj[:, 0], traj[:, 1], traj[:, 2], "--", alpha=0.7, label="EE Path")

    ax1.set_title("Final Robot Configuration")
    ax1.set_xlim([-1, 1]); ax1.set_ylim([-1, 1]); ax1.set_zlim([-1, 1])
    ax1.set_xlabel("X"); ax1.set_ylabel("Y"); ax1.set_zlabel("Z")
    ax1.legend(loc="upper left")
    ax1.grid(True, alpha=0.3)

    ax2 = fig.add_subplot(132)
    if len(gbest_fitness_history) > 0:
        ax2.plot(np.arange(1, len(gbest_fitness_history) + 1), gbest_fitness_history, linewidth=2)
    ax2.set_title("Convergence")
    ax2.set_xlabel("Iteration")
    ax2.set_ylabel("Best Fitness / Error")
    ax2.set_yscale("log")
    ax2.grid(True, alpha=0.3)

    ax3 = fig.add_subplot(133)
    if len(gbest_positions_history) > 0:
        history = np.array(gbest_positions_history)
        xs = np.arange(1, history.shape[0] + 1)
        for i in range(DOF):
            ax3.plot(xs, history[:, i], linewidth=2, label=f"Joint {i + 1}")
    ax3.set_title("Joint Angles")
    ax3.set_xlabel("Iteration")
    ax3.set_ylabel("Angle (rad)")
    ax3.legend(ncol=2)
    ax3.grid(True, alpha=0.3)

    plt.tight_layout()
    return fig


def run_web(target_choice, iterations, population, seed):
    targets = [
        np.array([0.085450, 0.448055, 0.532213]),
        np.array([0.314896, 0.084282, 0.551988]),
        np.array([0.057731, 0.327241, 0.611637]),
        np.array([0.334973, 0.373824, 0.520868]),
        np.array([0.182041, 0.188898, 0.506619]),
    ]

    obstacles_list = [
        [np.array([0.192472, 0.261711, 0.522526]), np.array([0.532872, 0.432930, 0.065958]), np.array([0.203537, 0.045508, 0.526657])],
        [np.array([0.111317, 0.366963, 0.530625]), np.array([0.517128, 0.171060, 0.400258]), np.array([0.206760, 0.531881, 0.524471])],
        [np.array([0.038818, 0.130660, 0.113773]), np.array([0.352425, 0.231750, 0.330335]), np.array([0.239926, 0.038123, 0.254716])],
        [np.array([0.258933, 0.083260, 0.491159]), np.array([0.315866, 0.502214, 0.069794]), np.array([0.239926, 0.038123, 0.254716])],
        [np.array([0.078981, 0.240349, 0.402471]), np.array([0.257766, 0.148395, 0.554456]), np.array([0.216737, 0.218838, 0.574927])],
    ]

    idx = int(target_choice.split("#")[-1]) - 1
    target = targets[idx]
    obstacles = obstacles_list[idx]

    final_angles, final_error, hist_pos, hist_fit, total_evals = pso(
        target=target,
        obstacles=obstacles,
        max_iterations=int(iterations),
        population=int(population),
        seed=int(seed),
    )

    angles_adj = final_angles.copy()
    angles_adj[1] += np.deg2rad(-90)
    angles_adj[4] += np.deg2rad(-90)
    angles_deg = np.array([angle_wrap_deg(a) for a in np.degrees(angles_adj)])
    ee = forward_kinematics_3d(final_angles)[-1]
    rel_err_pct = final_error / max(np.linalg.norm(target), 1e-9) * 100.0

    result_text = f"""
선택한 타깃: Target #{idx + 1}
타깃 좌표: {np.round(target, 6)}
최종 엔드이펙터 좌표: {np.round(ee, 6)}
최종 관절각(deg): {', '.join([f'{a:.2f}' for a in angles_deg])}
최종 오차: {final_error:.10f} m
상대 오차: {rel_err_pct:.6f}%
총 iteration: {len(hist_pos)}
총 평가 횟수: {total_evals}
""".strip()

    fig = make_result_figure(target, obstacles, final_angles, hist_pos, hist_fit)
    return result_text, fig


demo = gr.Interface(
    fn=run_web,
    inputs=[
        gr.Dropdown(["Target #1", "Target #2", "Target #3", "Target #4", "Target #5"], value="Target #3", label="목표 지점 선택"),
        gr.Slider(10, 150, value=70, step=10, label="반복 횟수"),
        gr.Slider(5, 40, value=20, step=5, label="입자 수"),
        gr.Number(value=42, precision=0, label="랜덤 시드"),
    ],
    outputs=[
        gr.Textbox(label="PSO 결과"),
        gr.Plot(label="결과 그래프"),
    ],
    title="5-DOF 로봇팔 PSO 경로 최적화",
    description="Render 배포용 Gradio 앱입니다. 목표 지점을 선택하면 PSO가 관절각을 탐색하고 결과를 그래프로 보여줍니다.",
)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", "10000"))
    demo.queue()
    demo.launch(
        server_name="0.0.0.0",
        server_port=port,
        share=False
    )
