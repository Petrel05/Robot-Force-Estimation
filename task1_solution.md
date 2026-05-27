# 任务 1：3 自由度平面机械臂末端外力估计

## 1. 论文启发

Iskandar 等人在 *Intrinsic sense of touch for intuitive physical human-robot interaction* 中的核心思想是：不额外铺设触觉皮肤，而是利用机器人本体的高分辨率关节力/力矩传感和动力学观测器，估计外部广义力，再结合接触雅可比把外力和接触信息解释出来。文中给出的基本映射关系是

```text
tau_ext = J_c(q)^T F_ext
```

即外部接触力/力矩通过接触点雅可比映射到关节广义力矩。本文任务 1 的红色外力作用点已经固定在末端，因此它是这篇论文中“内在触觉/接触力估计”的一个简化特例：不需要先定位接触点，只需要用末端雅可比反解二维外力。

Leng 等人在 *Preference-Conditioned Multi-Objective RL for Integrated Command Tracking and Force Compliance in Humanoid Locomotion* 中强调，外力不应只被看作需要抵抗的扰动，也可以作为人机交互中的柔顺引导信号。因此本任务中的外力估计结果不仅可以用于检测碰撞，还可以作为后续导纳控制、阻抗控制或柔顺策略的输入。本文只完成估计环节。

## 2. 建模假设

采用与题图一致的平面 3R 机械臂，三个转动关节角为

```text
q = [q1, q2, q3]^T
```

三段连杆长度为

```text
l1 = 0.55 m, l2 = 0.45 m, l3 = 0.25 m
```

为了突出外力估计原理，仿真中采用准静态、连杆质量忽略的简化模型。因此关节力矩全部来自末端外力和小测量噪声：

```text
tau = J(q)^T Fe + noise
```

在真实机器人上，若连杆质量、惯量和重力不可忽略，应先由动力学模型减去机器人自身运动产生的力矩：

```text
tau_res = tau_meas - [M(q) qdd + C(q, qd) qd + g(q)]
```

再用

```text
tau_res = J(q)^T Fe
```

估计外力。这里默认关节角 q 可由编码器获得，关节力矩 tau 已知。

## 3. 运动学与雅可比

令

```text
theta1 = q1
theta2 = q1 + q2
theta3 = q1 + q2 + q3
```

末端位置为

```text
x = l1 cos(theta1) + l2 cos(theta2) + l3 cos(theta3)
y = l1 sin(theta1) + l2 sin(theta2) + l3 sin(theta3)
```

末端平移雅可比 J(q) 为 2 x 3 矩阵：

```text
J(q) =
[ -l1 sin(theta1)-l2 sin(theta2)-l3 sin(theta3),  -l2 sin(theta2)-l3 sin(theta3),  -l3 sin(theta3) ]
[  l1 cos(theta1)+l2 cos(theta2)+l3 cos(theta3),   l2 cos(theta2)+l3 cos(theta3),   l3 cos(theta3) ]
```

若末端受到平面外力

```text
Fe = [Fx, Fy]^T
```

根据虚功原理：

```text
tau_ext = J(q)^T Fe
```

这里 tau_ext 是 3 维关节力矩，Fe 是 2 维力向量。3 个关节力矩约束 2 个未知外力分量，因此在非奇异构型下可用最小二乘稳健估计。

## 4. 估计算法

估计目标：

```text
min_Fe ||J(q)^T Fe - tau_res||^2 + lambda ||Fe||^2
```

闭式解为：

```text
Fe_hat = [J(q) J(q)^T + lambda I]^-1 J(q) tau_res
```

其中 lambda 是小的阻尼/正则化系数，用于抑制接近奇异位形或噪声导致的放大。本文仿真取

```text
lambda = 1e-6
```

算法步骤如下：

1. 读取关节角 q 和已知关节力矩 tau。
2. 由 q 计算末端雅可比 J(q)。
3. 若考虑动力学，计算 tau_res = tau_meas - tau_model；若采用本文简化模型，tau_res = tau。
4. 计算 Fe_hat = [J J^T + lambda I]^-1 J tau_res。
5. 输出外力大小和方向：

```text
|Fe_hat| = sqrt(Fx_hat^2 + Fy_hat^2)
alpha_hat = atan2(Fy_hat, Fx_hat)
```

可观测性条件：J(q) 需要满行秩，即 rank(J)=2。若机械臂处于完全伸直等奇异附近，某些方向的末端力会在关节力矩中表现得很弱或不可分辨，此时估计会变差，需要增大阻尼、换位形或降低对该时刻估计的置信度。

## 5. 仿真实现

实现文件：

```text
force_estimation_task1.py
```

仿真流程：

1. 随机采样 5000 个非奇异机械臂构型。
2. 随机生成末端外力，大小范围为 5 到 35 N，方向为 -pi 到 pi。
3. 根据 tau = J(q)^T Fe 生成关节力矩。
4. 加入标准差 0.03 N*m 的关节力矩测量噪声。
5. 用正则化最小二乘估计 Fe。
6. 统计力向量误差、大小误差、方向误差。

运行命令：

```bash
python3 force_estimation_task1.py
```

生成文件：

```text
task1_simulation_summary.txt
task1_force_estimation_example.png
task1_force_estimation_errors.png
```

## 6. 仿真结果

本次运行结果如下：

```text
Trials: 5000
Torque noise std: 0.03 N*m
Vector force RMSE: 0.1452 N
Fx RMSE: 0.1137 N
Fy RMSE: 0.0902 N
Magnitude MAE: 0.0674 N
Direction MAE: 0.2530 deg
Direction 95th percentile error: 0.9219 deg
Mean torque residual after fitting: 0.023664 N*m
Mean Jacobian condition number: 5.4687
95th percentile Jacobian condition number: 12.7930
```

在该噪声水平和非奇异构型采样下，末端力大小平均绝对误差约为 0.067 N，方向平均误差约为 0.253 度，说明当接触点已知为末端且雅可比条件数良好时，仅凭关节力矩即可准确恢复二维末端外力。

示例图中红色箭头为真实外力，绿色箭头为估计外力：

![末端外力估计示例](task1_force_estimation_example.png)

误差统计图：

![外力估计误差统计](task1_force_estimation_errors.png)

## 7. 结论

对于任务 1，外力作用点固定在末端，未知量只有 Fx 和 Fy 两个分量，而 3 个关节力矩提供了冗余约束。因此只要已知关节角 q、关节力矩 tau，并且机械臂不在奇异位形，就可以通过

```text
tau_res = J(q)^T Fe
```

和正则化最小二乘估计出 Fe 的大小和方向。该方法本质上是 Iskandar 等人“由关节力/力矩实现内在触觉”的末端接触特例；估计出的 Fe 可进一步作为 Leng 等人讨论的柔顺交互或力顺应控制输入。
