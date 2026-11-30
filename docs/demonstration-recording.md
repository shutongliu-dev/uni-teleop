# Franka＋SHARPA 示范采集

Isaac 刚体任务使用 `--deferred-recording --operator-view rear`。PICO＋MANUS
可选择不含 pedal 的 recipe，以仿真窗口空格键开始／暂停。暂停冻结物理与采集时钟。

1. **空格**开始／暂停遥操，可先练习和摆好位置，不自动开始采集。
2. **F6 / Record**开始一条示范，从随后实际执行的动作开始记录。
3. **F7 / Stop / Save**结束并保存本条，机械臂和场景保持当前状态，遥操可继续。
4. 不重置也可再次按 F6 开始新条，每条有独立编号。
5. **F8 / Save / Reset scene**保存正在采集的一条、重置场景并暂停；不会自动开始新采集。
6. 采集中按空格只暂停遥操，不分割片段；再次空格继续同一条，暂停期间不重复采样。
7. 退出时保存尚未封存的有效片段。空片段不保存。

窗口显示 READY、RECORDING、SAVED／EMPTY。键盘需要仿真窗口焦点，界面提供同样的按钮。
F6/F7 不切换机器人使能或遥操状态。运行诊断日志可连续保存；它不等于 F6/F7 划定的示范数据。

输出：`runs/isaac/<运行>/session/episodes/<编号>/`。

| 文件 | 内容 |
|---|---|
| `trajectory.npz` | 按名字排序的实测关节角、速度、下发目标、动作持续时间、仿真和主机时钟、根位姿 |
| `trajectory.json` | 单位、关节顺序、机械臂／手指分组、控制模式、模型、基座与仿真驱动配置 |
| `actions.jsonl` | 逐条完整的命名关节位置指令，可供驱动适配器读取 |
| `replay/` | 场景状态和采集相机信息，用于离线补渲染 |
| `scene.json` / `initial_state.json` | 场景配置与场景重置初态；中途开录的起点见轨迹首行与首份场景快照 |

轨迹来源是**仿真物理引擎读回**，不是实体机器人编码器，也不是手柄坐标。
实测关节轨迹和目标指令分开保存。只有 `env.step` 返回后的指令才记为已执行；
最终状态没有后续动作。`action_state_index` 将 N 条动作对应到 N+1 个状态。
主动关节与被动／mimic 关节使用各自名字，不按数字下标猜测。

重放执行用 `time_s` / `action_duration_s`，主机单调时间用于分析采集延迟和人工暂停。
仿真暂停时间不会变成机器人轨迹的停顿。源帧序号另存为 `source_sequence`。

## 视频

采完后用**该运行冻结的代码**和既有 Isaac 环境执行：

```bash
python -m scripts.teleop.render_recording /absolute/path/to/episode
```

`python` 指配置好的 Isaac Python 启动器，并设置该运行源码快照的 `PYTHONPATH`、
`ISAAC_BENCH_EXPERIENCE` 和原 `DEXBENCH_DATA`。相机图像输出到 `replay_images/`，
MP4 输出到 `replay_images/videos/`。需要 ffmpeg；缺少编码器时保留 PNG 和轨迹。
`--no-video` 只导出无损 PNG。

视频帧 i 对应轨迹状态 i，使用仿真控制频率编码，不插值、不混帧；末帧是终态。
`videos/videos.json` 与 `replay_images/frames.jsonl` 保存对应关系。
采集相机分辨率由 `--width` / `--height` 决定，头显预览可以用 `--preview-scale`
单独缩小。离线渲染不推进物理、不重新执行动作；单 GPU 建议采完后统一渲染。

## 机器人指令重放

```python
from uni_teleop.recording.trajectory import iter_actions

for action in iter_actions(episode):
    observation = env.step(action)
```

这是通过控制接口重新执行关节位置目标，与恢复场景物体状态的视觉回放分开。
真机需要 Franka＋SHARPA 驱动适配器，按 `command_joint_names` 映射关节，先到达
记录初态，再按硬件控制周期重定时；仿真增益仅作溯源，不直接当真机增益。
本次集成没有连接或验证真机，也不保证接触任务在真机上复现同一结果。

当前离线场景回放只支持所声明的 CPU 刚体场景；布料、粒子、软体和任务关节
仍按原规则拒绝。视频生成不代表评分成功，任务结果由人工单独标记。
