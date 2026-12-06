"""双连杆 MuJoCo 实验。默认无窗口，python arm_lab.py --help 查看用法。"""
import argparse
import csv
import time
from contextlib import nullcontext
from pathlib import Path

import mujoco
import numpy as np

MODEL_PATH = Path(__file__).with_name("arm.xml")
L1, L2 = 0.30, 0.20                         # 单位 m，与 arm.xml 的肘部和 TCP 偏移一致
A = np.array([0.30, 0.20])                  # 世界坐标 (x, z)
B = np.array([0.40, 0.20])
DURATION = 2.0                             # 单位 s
KP = np.array([32.0, 20.0])                # N·m/rad
KD = np.array([1.4, 0.7])                  # N·m/(rad/s)
SPEED_MONITOR = 4.0                        # rad/s，教学用报警阈值
HEADERS = (
    "time_s", "line_x_m", "line_z_m", "ref_x_m", "ref_z_m", "actual_x_m", "actual_z_m",
    "ref_shoulder_rad", "ref_elbow_rad", "shoulder_rad", "elbow_rad",
    "shoulder_rad_s", "elbow_rad_s", "shoulder_cmd_Nm", "elbow_cmd_Nm",
    "tracking_error_m", "segment_distance_m", "torque_clipped", "timed_line_error_m",
)


def fk(q):
    """关节角 -> TCP 的世界 x,z 坐标。肘角相对于上臂。"""
    a, b = q
    return np.array([L1*np.cos(a) + L2*np.cos(a+b), L1*np.sin(a) + L2*np.sin(a+b)])


def ik(point):
    """选肘角为正的连续解；不可达目标直接报错。"""
    x, z = point
    cosine = (x*x + z*z - L1*L1 - L2*L2) / (2*L1*L2)
    if abs(cosine) > 1 + 1e-12:
        raise ValueError(f"目标 {point} 超出双连杆工作空间")
    b = np.arccos(np.clip(cosine, -1., 1.))
    a = np.arctan2(z, x) - np.arctan2(L2*np.sin(b), L1 + L2*np.cos(b))
    return np.array([a, b])


def jacobian(q):
    a, b = q
    return np.array([
        [-L1*np.sin(a) - L2*np.sin(a+b), -L2*np.sin(a+b)],
        [ L1*np.cos(a) + L2*np.cos(a+b),  L2*np.cos(a+b)],
    ])


def reference(t, mode, q_a, q_b):
    """相同时间标定、相同起终点；改变插值空间。"""
    u = np.clip(t / DURATION, 0., 1.)
    s = 10*u**3 - 15*u**4 + 6*u**5
    ds = 30*u**2 * (1-u)**2 / DURATION
    line_point = A + s*(B-A)
    if mode == "joint":
        q_ref = q_a + s*(q_b-q_a)
        dq_ref = ds*(q_b-q_a)
    else:
        q_ref = ik(line_point)
        dq_ref = np.linalg.solve(jacobian(q_ref), ds*(B-A))
    return line_point, q_ref, dq_ref


def check_fk(model):
    data = mujoco.MjData(model)
    for degrees in [(0, 0), (0, 90), (30, 60)]:
        q = np.deg2rad(degrees)
        data.qpos[:] = q
        mujoco.mj_forward(model, data)
        measured = data.site("tcp").xpos[[0, 2]]
        predicted = fk(q)
        np.testing.assert_allclose(predicted, measured, atol=1e-10, rtol=0)
        print(f"q={degrees} deg   FK={predicted.round(6)} m   MuJoCo={measured.round(6)} m")


def simulate(model, mode, viewer_on):
    data = mujoco.MjData(model)
    gravity_state = mujoco.MjData(model)    # 速度始终为零，用于单独求重力补偿
    q_a, q_b = ik(A), ik(B)
    data.qpos[:] = q_a                      # 只设实验初态，随后由力矩和动力学更新
    mujoco.mj_forward(model, data)
    dt = model.opt.timestep
    nsteps = round(DURATION / dt)
    if not np.isclose(nsteps * dt, DURATION):
        raise ValueError("本实验要求 2 s 是时间步长的整数倍")
    if viewer_on:
        import mujoco.viewer as viewer
        display = viewer.launch_passive(model, data)
    else:
        display = nullcontext(None)

    rows = []
    with display as window:
        if window is not None:
            window.sync()
            time.sleep(0.5)
        start = time.monotonic()
        for step in range(nsteps + 1):
            # mj_step 完成积分后，重新计算当前姿态的 site_xpos，对齐同一仿真时刻。
            mujoco.mj_forward(model, data)
            line_point, q_ref, dq_ref = reference(data.time, mode, q_a, q_b)
            gravity_state.qpos[:] = data.qpos
            mujoco.mj_forward(model, gravity_state)
            tau = KP*(q_ref-data.qpos) + KD*(dq_ref-data.qvel) + gravity_state.qfrc_bias
            cmd = np.clip(tau, model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1])
            data.ctrl[:] = cmd              # gear=1，每个 motor 的 ctrl 以 N·m 表示
            actual = data.site("tcp").xpos[[0, 2]]
            ref_tcp = fk(q_ref)
            tracking_error = np.linalg.norm(actual-ref_tcp)
            timed_line_error = np.linalg.norm(actual-line_point)
            closest_on_line = np.array([np.clip(actual[0], A[0], B[0]), A[1]])
            segment_distance = np.linalg.norm(actual-closest_on_line)
            rows.append((data.time, *line_point, *ref_tcp, *actual, *q_ref, *data.qpos,
                         *data.qvel, *cmd, tracking_error, segment_distance, int(np.any(tau != cmd)),
                         timed_line_error))
            if window is not None and (step % 8 == 0 or step == nsteps):
                if not window.is_running():
                    raise SystemExit("已提前关闭窗口。请重新运行以完成 2 s 实验。")
                time.sleep(max(0.0, start + data.time - time.monotonic()))
                window.sync()
            if step < nsteps:
                mujoco.mj_step(model, data)
        if window is not None:
            print("仿真结束。请关闭观察窗口以查看结果。", flush=True)
            while window.is_running():
                time.sleep(0.05)
    return rows


def summarize(rows):
    # 从 CSV 列名读取指标，单位由列名给出。
    data = dict(zip(HEADERS, np.asarray(rows).T))
    x, z = data["actual_x_m"], data["actual_z_m"]
    goal_error = np.hypot(x[-1]-B[0], z[-1]-B[1])
    print(f"仿真时长 {data['time_s'][-1]:.3f} s，水平位移 {(x[-1]-x[0])*100:.5f} cm")
    print(f"实际终点 x={x[-1]:.7f} m, z={z[-1]:.7f} m")
    print(f"到目标线段最大距离 {1000*max(data['segment_distance_m']):.5f} mm")
    print(f"与本模式同时刻参考的最大距离 {1000*max(data['tracking_error_m']):.5f} mm")
    print(f"与同时刻直线任务目标的最大距离 {1000*max(data['timed_line_error_m']):.5f} mm")
    print(f"终点误差 {1000*goal_error:.5f} mm")
    speed = np.array([max(abs(data["shoulder_rad_s"])), max(abs(data["elbow_rad_s"]))])
    torque = np.array([max(abs(data["shoulder_cmd_Nm"])), max(abs(data["elbow_cmd_Nm"]))])
    print(f"肩/肘峰值速度 {speed.round(4)} rad/s，超过 {SPEED_MONITOR:g} rad/s：{bool(np.any(speed > SPEED_MONITOR))}")
    print(f"肩/肘峰值命令力矩 {torque.round(4)} N·m，力矩被裁剪：{bool(np.any(data['torque_clipped']))}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fk", action="store_true", help="用三组关节角对照手算 FK 和 MuJoCo site")
    parser.add_argument("--mode", choices=["line", "joint"], default="line", help="笛卡尔直线或关节插值")
    parser.add_argument("--viewer", action="store_true", help="打开仿真窗口；macOS 下用 mjpython 启动")
    parser.add_argument("--csv", type=Path, metavar="FILE", help="把每个仿真采样写入指定 CSV")
    args = parser.parse_args()
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    if args.fk:
        check_fk(model)
        return
    rows = simulate(model, args.mode, args.viewer)
    summarize(rows)
    if args.csv is not None:
        with args.csv.open("w", newline="", encoding="utf-8") as output:
            writer = csv.writer(output)
            writer.writerow(HEADERS)
            writer.writerows(rows)
        print(f"已写入 {len(rows)} 个采样：{args.csv.resolve()}")


if __name__ == "__main__":
    main()
