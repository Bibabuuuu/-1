# RoboDojo 原生随机装箱与 ARX X5

仓库内可直接查阅[策略与贡献](../X5_STRATEGY.md)及[两次结算](../../benchmarks/robodojo-x5/runs.json)。下文指向 `pack-results/` 的链接依赖本地实验存档。

状态 **已完成**

实验分支 **experiment/robodojo-official**，基线 **3e1a8d6**

## 环境与权限边界

- 台式机通过 `ssh desktop-tailscale` 使用 `~/codex-work/rua-robodojo-official`。`isaac-venv` 用于模拟器，`policy-venv` 用于策略服务。台式机配备 RTX 4070 12 GiB 和 NVIDIA 580.178.04 驱动。
- [RoboDojo 源码](https://github.com/RoboDojo-Benchmark/RoboDojo/tree/a2bf7a7e640eea2d9df9e8d8b967c809d079ad13) 固定在 `a2bf7a7`。Isaac Lab、CuRobo 和 XPolicyLab 分别使用该版本记录的 `afca7b0`、`d17b54c` 和 `e17e8b0`。
- [官方资产](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo/tree/7289160159f99f9a65d3dc56921b053e14676326/Assets) 使用安装脚本固定的 `7289160`。资产下载工具逐文件核对 Hugging Face 清单的 SHA-256 或 Git 对象哈希。CuRobo 的 ARX X5 配置由官方工具从模板填入本机路径。
- [官方环境配置](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/a2bf7a7e640eea2d9df9e8d8b967c809d079ad13/env_cfg/arx_x5.yml) 提供两台 ARX X5、头部和双腕的 RGB、机器人关节和末端位置。公开夹爪字段保留上一条归一化开度指令。每个动作按 25 Hz 计算，随机装箱动作上限为 1300。
- 直接使用官方保存的桌面、箱子、物体、布局、尺度、接触参数和评分代码。[任务原文](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/a2bf7a7e640eea2d9df9e8d8b967c809d079ad13/task/RoboDojo/tasks/pack_objects_into_box_random.py#L233-L260) 允许物品由下方稳定物体支撑，规定物品统一正面朝左。联调选 seed 0 的第 0 局，正式评测采用官方的每个 seed 25 局。

## 快层接口

- `ArxX5FastLayer.observe()` 读取同一条官方消息中的三路 RGB、双臂关节、末端位姿和公开任务说明。
- `ArxX5FastLayer.action()` 生成一次双臂动作。腕部位姿为场景坐标中的米和 `wxyz` 四元数，关节模式使用弧度，夹爪命令范围为 0 到 1。未指定的机械臂保持观测中的关节或末端目标，未指定的夹爪保持上一次命令。每局重置时清空上局状态。
- [ARX X5 机型配置](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo/blob/7289160159f99f9a65d3dc56921b053e14676326/Assets/Robots/x5/robot_config.yml) 使用 `link6` 作为末端参考。抓持目标需要按新夹爪的实际几何从夹持中心变换到该参考点。末端动作在官方客户端里进入 CuRobo 逆解。
- 联调策略 `rua_arx_x5` 从当前观测生成保持动作，先声明策略使用的动作模式，再进入官方单环境评测循环。Astra 的阶段计划、交接和学习可以继续使用其任务接口。NERO 的深度抓取候选、预演和双指接触判断需要基于 ARX X5 几何与公开观测重新实现。

## 验收

1. 使用官方客户端加载 `arx_x5` 和随机装箱固定首局，记录三路相机帧和实际动作计数。
2. 通过官方 WebSocket 验证两种动作格式。仿真端执行实际命令后，以新观测核对关节或末端状态。
3. 确认首局写出官方 `_result.json` 和三路画面。装箱成功率需要在完整策略及正式多局配置下评价。

台式机日志位于 `~/codex-work/rua-robodojo-official/logs`。75 个官方布局共使用 2,397 个文件，已通过哈希核验。ARX X5、双臂、相机、物理步进、评分和评测客户端文件均逐一对照固定 Git 版本核验。PyTorch 2.7.0+cu128 已在台式机的 RTX 4070 执行 CUDA 运算，Isaac Sim 5.1 已通过无窗口启动和仿真更新测试。

已在台式机用官方 WebSocket 客户端和测试观测验证官方演示策略、RUA 关节模式和 RUA 末端位姿模式的请求与回复，两种 RUA 动作都包含双臂和双夹爪。

官方客户端已跑完 seed 0 第 0 局的 1300 个动作。联调策略将左臂第一个关节移动 0.008 弧度，实际关节读数到达该偏移，并在回程后恢复初值。夹爪的归一化命令从 1 到 0.9，再回到 1。头部与双腕各回传 1301 帧 640×480 的 RGB，录像为 25 fps。官方结果为 0/100，测试内容是机械臂原地小幅往返和夹爪指令。

[三路相机画面](../../pack-results/robodojo-official/evidence/cameras.png) · [官方评分](../../pack-results/robodojo-official/evidence/_result.json) · [动作与采集日志](../../pack-results/robodojo-official/evidence/native-joint-policy.log) · [客户端日志](../../pack-results/robodojo-official/evidence/native-probe.log)

末端短测首先发现 XPolicyLab 在缺少动作模式时默认校验关节字段。策略入口显式传递动作模式后，官方 CuRobo 完成逆解。指令抬高左臂末端 12 mm，回读抬高 12.00 mm，返回后距离初始位置约 0.03 mm。[末端实动日志](../../pack-results/robodojo-official/evidence/native-ee-policy.log)

在台式机复现首局联调，运行 `bash "$HOME/codex-work/rua-robodojo-official/run-native-probe.sh"`。末端短测使用同目录的 `run-native-ee-probe.sh`。Astra 装箱、基于 RGB 的持物检查、运动预演和浏览器操控台接入仍待完成。
