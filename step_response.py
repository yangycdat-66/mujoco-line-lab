"""肩关节的 3° 阶跃实验。运行 python step_response.py --help 查看导出选项。"""
import argparse
import csv
from pathlib import Path

import mujoco
import numpy as np

from arm_lab import A, KD, KP, MODEL_PATH, ik


STEP_DEG = 3.0
DURATION = 1.0
TOLERANCE_DEG = 0.02 * STEP_DEG


def run_step(model, shoulder_kd):
    data = mujoco.MjData(model)
    gravity = mujoco.MjData(model)
    initial = ik(A)
    data.qpos[:] = initial
    target = initial.copy()
    target[0] += np.deg2rad(STEP_DEG)
    kd = KD.copy()
    kd[0] = shoulder_kd
    dt = model.opt.timestep
    n = round(DURATION / dt)
    if not np.isclose(n * dt, DURATION):
        raise ValueError("观察时长必须是仿真步长的整数倍")
    times = np.arange(n + 1) * dt
    angles = np.empty((len(times), 2))
    peak_torque = np.zeros(2)
    clipped = False
    for i in range(n):
        angles[i] = np.rad2deg(data.qpos)
        gravity.qpos[:] = data.qpos
        mujoco.mj_forward(model, gravity)  # 副本速度始终为零，提取当前姿态的重力项。
        torque = KP * (target - data.qpos) - kd * data.qvel + gravity.qfrc_bias
        command = np.clip(torque, model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1])
        clipped |= bool(np.any(torque != command))
        peak_torque = np.maximum(peak_torque, abs(command))
        data.ctrl[:] = command
        mujoco.mj_step(model, data)
    angles[-1] = np.rad2deg(data.qpos)
    return times, angles, peak_torque, clipped


def metrics(times, shoulder_deg):
    target_deg = shoulder_deg[0] + STEP_DEG
    error_deg = shoulder_deg - target_deg
    overshoot = 100 * max(error_deg.max(), 0.0) / STEP_DEG
    outside = np.flatnonzero(np.abs(error_deg) > TOLERANCE_DEG)
    first_settled = outside[-1] + 1 if outside.size else 0
    settled_time = times[first_settled] if first_settled < len(times) else None
    return overshoot, settled_time


def save_csv(path, runs):
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(["shoulder_kd", "time_s", "ref_shoulder_deg", "shoulder_deg",
                         "ref_elbow_deg", "elbow_deg"])
        for kd, times, angles in runs:
            target = angles[0, 0] + STEP_DEG
            for t, (shoulder, elbow) in zip(times, angles):
                writer.writerow([kd, f"{t:.6f}", target, shoulder, angles[0, 1], elbow])


def save_svg(path, runs):
    # 所有响应都在前半秒稳定时放大瞬态，否则画完整观测窗口。
    settled_times = [metrics(times, angles[:, 0])[1] for _, times, angles in runs]
    end = 0.5 if all(t is not None and t < 0.5 for t in settled_times) else DURATION
    top_deg = max(5, int(np.ceil(max(angles[:, 0].max() for _, _, angles in runs))))
    bottom_deg = min(0, int(np.floor(min(angles[:, 0].min() for _, _, angles in runs))))

    def x(t):
        return 42 + 413 * t / end

    def y(angle):
        return 262 - 173 * (angle - bottom_deg) / (top_deg - bottom_deg)

    target = runs[0][2][0, 0] + STEP_DEG
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="720" height="585" viewBox="0 0 480 390" role="img" aria-labelledby="title desc">',
             '<title id="title">肩关节 3° 阶跃响应</title>',
             f'<desc id="desc">肩关节的实际角度随时间变化。着色区域为阶跃幅度的正负百分之二容差带。圆点标出此后持续留在带内的时刻。横轴显示起始 {end:g} 秒。</desc>',
             '<style>text{font-family:"PingFang SC","Microsoft YaHei",sans-serif;fill:#20352b;font-size:17px}</style>',
             '<rect width="480" height="390" fill="#fffefa"/>',
             '<text x="16" y="32" style="font-size:22px;font-weight:600">肩关节怎样跟上 3° 的阶跃？</text>',
             '<text x="16" y="67">肩角 (°)</text>']
    tick_size = max(1, int(np.ceil((top_deg-bottom_deg)/6)))
    for angle in range(bottom_deg, top_deg + 1, tick_size):
        parts.append(f'<path d="M42 {y(angle):.2f}H455" stroke="#d2dcd4"/>')
        parts.append(f'<text x="34" y="{y(angle)+5:.2f}" text-anchor="end">{angle}</text>')
    for t in np.linspace(0, end, 6):
        parts.append(f'<text x="{x(t):.2f}" y="285" text-anchor="middle">{t:.1f}</text>')
        parts.append(f'<path d="M{x(t):.2f} 89V262" stroke="#e1e6df"/>')
    parts.append(f'<rect x="42" y="{y(target+TOLERANCE_DEG):.2f}" width="413" '
                 f'height="{y(target-TOLERANCE_DEG)-y(target+TOLERANCE_DEG):.2f}" fill="#b8cebb"/>')
    parts.append(f'<path d="M42 {y(target):.2f}H455" stroke="#526257" stroke-dasharray="2 5"/>')
    parts.append('<text x="455" y="67" text-anchor="end">目标 3°　容差带 2.94°～3.06°</text>')
    parts.append('<text x="248" y="311" text-anchor="middle">阶跃后的时间 (s)</text>')
    styles = [("#b74e18", ""), ("#176345", "7 3"), ("#46599c", "2 4")]
    markers = []
    for i, ((kd, times, angles), (color, dash)) in enumerate(zip(runs, styles)):
        points = " ".join(f"{x(t):.2f},{y(a):.2f}" for t, a in zip(times, angles[:, 0]) if t <= end)
        stroke = f'stroke="{color}" stroke-width="2.8" fill="none"'
        if dash:
            stroke += f' stroke-dasharray="{dash}"'
        parts.append(f'<polyline {stroke} points="{points}"/>')
        lx = 22 + 151 * i
        parts.append(f'<path d="M{lx} 342h22" {stroke}/>')
        parts.append(f'<text x="{lx+28}" y="348">Kd = {kd:.2f}</text>')
        settled = settled_times[i]
        label = "1 s 内未稳定"
        if settled is not None:
            sample = np.searchsorted(times, settled)
            markers.append(f'<circle cx="{x(settled):.2f}" cy="{y(angles[sample, 0]):.2f}" '
                           f'r="4" fill="{color}" stroke="#fffefa" stroke-width="1"/>')
            label = f"稳定于 {settled:.3f} s"
        parts.append(f'<text x="{lx+3}" y="376" style="font-size:15px">{label}</text>')
    parts.extend(markers)
    parts.append("</svg>")
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kd", type=float, nargs="+", default=[0.40, KD[0], 3.00],
                        help="肩关节微分增益，输入 1 至 3 个数值；默认 0.40、1.40、3.00")
    parser.add_argument("--csv", type=Path, help="导出每次运行的关节角采样")
    parser.add_argument("--svg", type=Path, help="导出可在浏览器打开的阶跃响应图")
    args = parser.parse_args()
    if not (1 <= len(args.kd) <= 3 and all(np.isfinite(k) and k >= 0 for k in args.kd)):
        parser.error("--kd 需要 1 至 3 个非负的有限数值")
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    runs = []
    print("肩目标 0° → 3°，肘目标保持 90°。在 1 s 内按 ±0.06° 带判定稳定时间。")
    for kd in args.kd:
        times, angles, torque, clipped = run_step(model, kd)
        overshoot, settled = metrics(times, angles[:, 0])
        when = "观察结束时仍在带外" if settled is None else f"{settled:.3f} s"
        print(f"肩 Kd={kd:.2f}　超调 {overshoot:.2f}%　稳定时间 {when}　"
              f"峰值力矩（肩/肘）{torque[0]:.4f}/{torque[1]:.4f} N·m　力矩裁剪 {clipped}")
        runs.append((kd, times, angles))
    if args.csv:
        save_csv(args.csv, runs)
    if args.svg:
        save_svg(args.svg, runs)


if __name__ == "__main__":
    main()
