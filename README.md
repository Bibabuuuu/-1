# RUA 双臂装箱 · RoboDojo ARX X5

当前开发集中在 Isaac Sim 5.1 的双臂 ARX X5。2026 年 12 月 13 日，官方任务 `pack_objects_into_box_random` 在种子 2、布局 0 下两次得到 **100/100**。两次都在第 1,235 步通过，动作上限为 1,300 步。

第一局根据三路 RGB 和机械臂实测状态分段规划与核对，第二局重新启动仿真，执行相同动作并核查 29 个观测点。两次只覆盖一个布局。成绩来自官方仿真器本地结算，尚未提交排行榜。满分轨迹没有启用慢层自主规划。

## 重点创新方向

- **快慢层异步协作**　快层试抬和转运时，慢层提前复核放置条件。两次单鞋交接分别记录到 21 和 22 个动作与请求重叠。交接时仍须用新观测确认路径可用。
- **腕部纹理滑移感知**　利用鞋带、鞋舌和透气孔等内部纹理估计物体相对夹爪的运动。已有离线对照和旁路监测。逐帧 SAM 3 分割版本目前误报较多，多区域一致性改进待验证。

详见[策略与贡献第 4、5 节](docs/X5_STRATEGY.md)。这两组研究证据独立于四件满分实验。

## 从哪里开始

- [策略、改进与证据](docs/X5_STRATEGY.md) 解释先清障再移箱、双臂并行和最后一件入箱的取舍。
- [满分实验记录](benchmarks/robodojo-x5/runs.json) 包含两次结算以及指令和观测数据的 SHA-256。
- [原生环境与版本](docs/plans/02-robodojo-official.md) 记录 RoboDojo、XPolicyLab 和仿真资产的版本。
- [实施与验收](docs/plans/03-robodojo-operator-console.md) 保留阶段实验和失败记录。其中指向 `pack-results/` 的录像、原始日志和交互页仅在本地实验工作区可用。

## 离线核对

在仓库根目录使用 Python 3.11 运行下列命令。只需标准库，不启动仿真。

```bash
python benchmarks/robodojo-x5/check.py
```

脚本校验两轮记录的摘要、抓持开度范围、观测检查点和双臂同步移动步数。官方得分由仿真器给出，离线脚本只核对已有结果。轨迹仅用于固定布局的仿真回归，不可直接发送给真实机械臂。

## 代码入口

| 模块 | 职责 |
| --- | --- |
| [策略适配](robodojo_policy/rua_arx_x5/model.py) 和 [官方客户端入口](robodojo_policy/rua_arx_x5_console/deploy.py) | 同步三路 RGB、双臂状态和实测夹爪开度，传递动作与预演请求 |
| [操控台](robodojo_console.py) | 调度分段任务，处理暂停、改令、预演和观测交接 |
| [视觉几何](robodojo_shoe_vision.py) 和 [腕部跟踪](robodojo_wrist_tracking.py) | 从标定和图像观测估算位置，追踪物体相对运动 |
| [路径](robodojo_paths.py)、[抓持](robodojo_grip_control.py) 和 [释放](robodojo_release.py) | 分别检查转运路径、夹持和落放过程 |
| [满分动作](benchmarks/robodojo-x5/executedPlan.json) | 实际执行的双臂指令及分段保护条件，未设为操控台默认策略 |

在已安装项目依赖的环境中，可单独检查当前平台的测试。

```bash
python -m unittest discover -s tests -p "test_robodojo*.py"
node --test tests/test_robodojo_slip_risk.cjs
```

历史实验见 [架构记录](ARCHITECTURE.md)。当前只维护 ARX X5 路线，其他机械臂的适配留到迁移目标明确时再做。
