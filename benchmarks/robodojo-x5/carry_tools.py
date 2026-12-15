"""Shared planning tools. The host decides how approved commands are executed."""
from packing_ik_mcp import LocalPlanningTools
from offline_carry import read_skill


def tools_for(host, goal, *, native=False):
    """Bind the trial goal and observation outside of the submitted program."""
    def register(name, description, fields, callback):
        spec = dict(name=name, description=description,
                    inputSchema=dict(type="object", properties=fields, required=list(fields),
                                     additionalProperties=False))

        def invoke(args):
            start = host.sent_count
            try:
                if args.keys() != fields.keys():
                    raise ValueError("参数缺失或包含额外字段")
                return dict(ok=True, **callback(**args))
            except (TypeError, ValueError) as exc:
                host.invalidate()
                return dict(ok=False, reason=str(exc), sent=host.sent_count-start)
        return spec, invoke

    def observe():
        state = host.obs["state"]
        arm = host.obs["arm"]
        return dict(step=host.obs["step"], arm=arm, item=host.obs["held"].get(arm),
                    start=state[arm+"_ee_pose"][:3], goal=goal, stable=host.obs["stable"],
                    simulation="native_x5" if native else "offline_fk")

    def execute(plan_id):
        before = host.sent_count
        host.execute(plan_id)
        return dict(**observe(), sent=host.sent_count-before)

    def draft(source, parent):
        if type(source) is not str:
            raise ValueError("自拟路径需要源码")
        return host.preview(goal, source=source, parent=parent)

    action = ("execute_route", "执行一次已通过官方逆解和扫掠检查的最新预案。返回当前观测。") if native else (
        "simulate_route", "只模拟一次最近通过的预案，返回新观测。只接受 plan_id，不接受动作。")
    return LocalPlanningTools([
        register("observe_carry", ("当前观测。" if native else "离线快照。") + "start 和 goal 是 link6 世界坐标 xyz，单位米。", {}, observe),
        register("read_route", "返回可选的直达技能源码和版本，可修改副本。", {}, read_skill),
        register("preview_direct", "只读预演现有直达技能。", {}, lambda: host.preview(goal)),
        register("preview_route",
                 "只读预演自拟代码。修改副本时 parent 填原版本，从零编写填 null。"
                 "只接受 def 名称(start, goal) 函数。可在新局部变量中用数字、xyz 三元组、下标 0/1/2、"
                 "加减乘除计算。最后 return 包含 1–16 个 xyz 的列表，终点为 goal。保持朝向和夹持。"
                 "不能调用函数、导入库或访问控制器。每次新预演替换旧许可。",
                 {"source": {"type": "string", "maxLength": 4096}, "parent": {"type": ["string", "null"]}}, draft),
        register(*action,
                 {"plan_id": {"type": "string"}}, execute),
    ])
