# RUA 双臂装箱 · RoboDojo ARX X5

**最新结果 · 2026-12-15**　在 RoboDojo 官方仿真任务 `pack_objects_into_box_random` 中，GPT-6.3 Astra 以高思考深度自主决定分工、顺序、抓点、落点和双臂配合。种子 2、布局 0，**第 1,201 步获得 100/100**，预算 1,300 步。12 次执行共 1,201 条指令，已按模型选择逐条核对。仿真在右臂回程中达到官方条件后结束，右臂与精确初始位仍差 32.6 mm。尚未提交排行榜。

[12 段交互复盘（本地）](pack-results/robodojo-official/console-logs/packing-20261215/X5-autonomous-replay.html) · [约 56 秒三视角回放（本地）](pack-results/robodojo-official/console-logs/packing-20261215/live09-X5.mp4) · [谁在规划及执行时间线](docs/plans/03-robodojo-operator-console.md#双手持物入箱与回位已完成) · [八次开发试验核验](benchmarks/robodojo-x5/packing-20261215.json) · [新增经验记录](benchmarks/robodojo-x5/packing-experience-20261215.json)

本次使用现有抓放和搬箱工具、同布局人工首帧标注、标定及可选历史经验。慢层有 7 段实际执行引用了既往经验，宿主按当前观测重新预演并检查。整局逐段等待慢层反馈。已验证这个已知布局上的一次自主成功，跨布局成功率与整局快慢层异步收益待测。

**早期对照**　当前开发集中在 Isaac Sim 5.1 的双臂 ARX X5。2026 年 12 月 13 日，官方任务 `pack_objects_into_box_random` 在种子 2、布局 0 下两次得到 **100/100**。两次都在第 1,235 步通过，动作上限为 1,300 步。

第一局根据三路 RGB 和机械臂实测状态分段规划与核对，第二局重新启动仿真，执行相同动作并核查 29 个观测点。两次只覆盖一个布局。成绩来自官方仿真器本地结算，尚未提交排行榜。这两次历史记录没有启用慢层自主规划。

2026 年 12 月 14 日，慢层在种子 0、布局 0 里根据新观测重新选择落点，分两次调用快层，完成一次 270 步的自主搬空箱。此轮只验证搬箱，未装入物品，整局得分为 0。[慢层决策](benchmarks/robodojo-x5/native-box-20261214/decision_trace.json) · [验证经过](docs/plans/03-robodojo-operator-console.md) · [核验摘要](benchmarks/robodojo-x5/native-box-20261214/summary.json)

在种子 2、布局 0 中，试验限定先持物避让再搬箱，慢层识别锤子占位，选用左手提锤、右手搬箱。第 392 步撤腕复测通过。[清障与搬箱的决策和核验](benchmarks/robodojo-x5/native-clear-20261214.json)。未执行装箱，整局得分 0。

## 当前计划

[操控台与慢层规划](docs/plans/03-robodojo-operator-console.md) **进行中**。第二阶段的统一预演、第三阶段的技能读写已在 X5 开局范围内完成一轮核验。慢层可以直接用已有技能、修改副本、从头写受限 Python 路径函数，或直接给出路点。第四阶段[跨场景经验与技能记忆](docs/plans/03-robodojo-operator-console.md#跨场景经验与技能记忆已完成)已完成开局范围核验。[双手持物、入箱与回位](docs/plans/03-robodojo-operator-console.md#双手持物入箱与回位已完成)已通过上述单布局官方验收。下一阶段的整局异步规划和滑移反馈待开始。当前只维护 X5，慢层默认 GPT-6.3 Astra，思考深度高。最终以无人代发动作的四件装箱成绩、干预记录和跨布局结果评价。

**2026-12-15 的跨场景复用**　慢层在种子 0 的官方仿真中引用了种子 2 的满分夹壁示范和一次占位拒绝。它自行把夹点改到近侧壁约 43.5% 处，用左手在 271 步内搬放空箱并撤腕。未装物，整局 0 分。复核后经验库从 13 份来源记录增至 14 份。下一局离线规划收到了新记录，未明确引用。尚未验证对整局成功率的影响。[37 秒回放（本地）](pack-results/robodojo-official/console-logs/memory-20261215/x5-experience.mp4) · [中文经验库（本地）](pack-results/robodojo-official/console-logs/experience/x5-memory/经验库.md) · [有无经验对照与核验](benchmarks/robodojo-x5/experience-20261215.json)

**2026-12-15 的两次自主开局**　在种子 2、布局 0，第一次只要求空箱就位，慢层调整落点后直接用右手搬箱，255 步完成。第二次还要求持稳一件物品，慢层自选左手提锤、右手搬箱，又把左手两段持锤路线与右手撤腕合并，394 步完成。两局都核对过指令与回读，共 649 步。两次目标不同，均未装入物品，官方整局为 0 分。独立的指定技能修改测试只做了离线预演。[两局同屏视频（本地）](pack-results/robodojo-official/console-logs/action-skills-20261215/x5-goal-choices.mp4) · [决策、失败和核验数据](benchmarks/robodojo-x5/action-skills-20261215.json) · [验收范围](docs/plans/03-robodojo-operator-console.md#动作组合和技能副本已完成)

## 重点创新方向

- **跨场景经验与技能记忆**　把相对抓点、适用条件、失败原因与受限路径函数提供给慢层选择。区分已发送、明确引用、仅预演和实际执行，保留反例。每局按当前观测重新检查。
- **自主选择和编写路径**　同一持锤快照下，慢层选过现有直达技能，也在碰撞拒绝后自行写出两段绕行代码。[四轮模型记录](benchmarks/robodojo-x5/carry-20261214) · [交互对照（本地）](pack-results/robodojo-official/console-logs/skill-carry-20261214/report.html)。随后在[官方仿真](benchmarks/robodojo-x5/native-carry-20261214.json)中，慢层在第 97 步接手，预演 6 次并执行自写路线 47 步，左腕终点误差 0.59 mm。准备段和目标指定，未装箱。[三视角与选路过程（本地）](pack-results/robodojo-official/console-logs/native-carry-20261214/report.html)。

- **快慢层异步协作**　快层试抬和转运时，慢层提前复核放置条件。两次单鞋交接分别记录到 21 和 22 个动作与请求重叠。12 月 15 日持锤避让时，慢层提前规划右手搬箱，成功局有 114 步与请求重叠。开局抓点沿用慢层的离线选择，右手夹点和落点由慢层当场选定。第 379 步完成搬空箱，未装入物品，整局得分 0。[五轮记录](benchmarks/robodojo-x5/native-opening-20261215.json) · [三视角回放（本地）](pack-results/robodojo-official/console-logs/free-opening-native-20261215/x5-opening.mp4)
- **双臂同时运动**　慢层根据松箱时的三路图像离线给出 5 条路线。快层检查同一时刻的两臂、锤子和箱沿，按慢层顺序采用第 3 条。左手在右手撤腕时顺时针转锤约 57°，省下 33 步。两组共用开局决策，均重新求逆解，未执行放锤。[同屏对照（本地）](pack-results/robodojo-official/console-logs/paired-withdraw-20261215/x5-paired-withdraw.mp4) · [动作与回读核验](benchmarks/robodojo-x5/native-withdraw-20261215.json)
- **腕部纹理滑移感知**　利用鞋带、鞋舌和透气孔等内部纹理估计物体相对夹爪的运动。已有离线对照和旁路监测。逐帧 SAM 3 分割版本目前误报较多，多区域一致性改进待验证。

详见[策略与贡献第 1、4、5 节](docs/X5_STRATEGY.md)。各项证据按试验单列，不能由一次整局满分推断单项收益。

## 从哪里开始

- [策略、改进与证据](docs/X5_STRATEGY.md) 解释何时先清障、如何选择落点、双臂并行和最后一件入箱的取舍。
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
| [整局自主装箱](benchmarks/robodojo-x5/pack_session.py) 和 [逐条核对](benchmarks/robodojo-x5/check_packing.py) | `native_actions.py --pack` 提供双手持物、交错抓放、回位和经验回写，`--no-history` 关闭经验读写 |
| [早期满分动作](benchmarks/robodojo-x5/executedPlan.json) | 实际执行的双臂指令及分段保护条件，未设为操控台默认策略 |

在已安装项目依赖的环境中，可单独检查当前平台的测试。

```bash
python -m unittest discover -s tests -p "test_robodojo*.py"
node --test tests/test_robodojo_slip_risk.cjs
```

历史实验见 [架构记录](ARCHITECTURE.md)。当前只维护 ARX X5 路线，其他机械臂的适配留到迁移目标明确时再做。
