# MuJoCo 双连杆机械臂直线跟踪实验

让两台关节电机在 2 秒内把夹爪水平向右移动 10 cm。两种规划方式使用相同的起点、终点和 PD 力矩控制器：一种在末端空间沿直线规划并逐点求逆运动学，另一种在关节空间分别插值肩角和肘角。

中文手册第 4 节用第 1 秒的数值走通 TCP 位置和速度、关节目标、反馈力矩这条计算链，并用示意图解释肘角和可达范围。第 5 节改变插值空间，第 6 节用两份 CSV 判断路径为何走弯。[打开分步手册](./实验手册.html)

![两种插值方式下的实际夹爪路径与跟踪误差](tracking.png)

## 在 Mac 上运行

实验环境为 Apple Silicon、Python 3.12 和 MuJoCo 4.1.0。在终端执行：

```bash
git clone https://github.com/yangycdat-66/mujoco-line-lab.git
cd mujoco-line-lab
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

先核对三个姿态的正运动学，再运行两组仿真并导出时间对齐的 CSV。

```bash
python arm_lab.py --fk
python arm_lab.py --mode line --csv line.csv
python arm_lab.py --mode joint --csv joint.csv
```

第 4 节还可以单独做肩关节 0° → 3° 的阶跃实验。下面的命令比较三组肩部 Kd，输出超调率、2% 稳定时间及响应曲线。

```bash
python step_response.py --csv step-response.csv --svg step-response.svg
open step-response.svg
```

在 macOS 上使用 `mjpython` 打开动画。青线标出目标线段，红点表示夹爪中心。

```bash
mjpython arm_lab.py --mode line --viewer
```

## 如何判断夹爪是否走直了

在 `line.csv` 和 `joint.csv` 中找到 `time_s` 约为 1.0 的那一行。此时直线任务要求末端位于 `(x, z) = (0.35, 0.20) m`。比较 `actual_x_m` 和 `actual_z_m`，再看整次实验中 `segment_distance_m` 的最大值。在参考运行里，末端直线规划的最大线段偏差为 **0.022 mm**，关节插值为 **6.80 mm**。

在 Mac 的项目目录中运行 `open 实验手册.html`，可以边读教程边运行命令。[机械臂模型](./arm.xml) · [控制程序](./arm_lab.py)
