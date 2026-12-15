"""One planning vocabulary for preflight snapshots and live X5 simulation."""

from action_workspace import fields
from packing_ik_mcp import LocalPlanningTools


def vector(n):
    return dict(type="array", items={"type": "number"}, minItems=n, maxItems=n)


def array(spec, lo, hi):
    return dict(type="array", items=spec, minItems=lo, maxItems=hi)


STRING = {"type": "string"}
ACTION = dict(
    type="object",
    required=["op"],
    additionalProperties=False,
    properties=dict(
        op={"type": "string", "enum": ["pick", "move", "box_lift", "carry_box", "withdraw"]},
        arm={"type": "string", "enum": ["left", "right"]},
        item={"type": "string", "enum": ["shoe", "hammer", "car", "electric_toothbrush"]},
        grasp_px=vector(2),
        length_axis_px=array(vector(2), 2, 2),
        wall_grasp_px=vector(2),
        target_xy_mm=vector(2),
        yaw_deg={"type": "number"},
        via_xy_mm=vector(2),
        points=array(vector(4), 1, 16),
        skill=STRING,
        goal=vector(4),
        delay={"type": "integer", "minimum": 0, "maximum": 100},
    ),
)

PREVIEW = """只读预演。每次新预演废弃上一许可。actions 给一种接触动作或一到两臂的移动动作。只填对应字段。
pick 夹物试抬，给 arm,item,grasp_px 和夹持部位长轴 length_axis_px 两点。须双手空闲。
box_lift 空手夹壁试抬，给 arm，近侧长壁内沿 wall_grasp_px，箱底中心世界 target_xy_mm，选填 yaw_deg、绕障 via_xy_mm。预演整段，只授权至试抬。
carry_box 只有 op，在 phase=lifted 时把已试抬箱体送到预演目标并松开箱壁。
withdraw 给 arm，仅用于 phase=released 已松箱的手，撤腕并张爪。可单独执行，也可和另一臂 move 一同预演。
move 给 arm，可选 delay 迟几步出发。保持夹持与倾角，任选一种方式：直接给完整 points 路点列表，或给 skill 名和自定 goal。可以连续多次移动。每臂至多一个动作，至少一个立即开始。
路点和 goal 均为 [x,y,z,yaw]。xyz 为夹持中心 TCP 的绝对世界毫米，偏航角为相对本次起点绕世界 +Z 的累计度数。+X 向右、+Y 远离相机、+Z 向上。空中移动 z 890–1100，每步上限 5 mm 和 2.5 度，单臂至多 100 步。"""
WRITE = """保存本次会话的 Python 路线副本，不会执行。修改已读版本传 parent 版本摘要，从零编写不传 parent。
一个 def 名称(start, goal) 函数，start、goal 均为 [x,y,z,yaw]，start[3]=0。可用新的局部变量、四元组、下标0–3、数字和加减乘除。
最后 return 1–16 个路点的列表，终点为 goal。不得导入、调用函数或访问控制器。只经受限表达式解析，用之前须以实际目标预演。"""


class ActionTools(LocalPlanningTools):
    def __init__(self, workspace, *, execute=None, report=None, memory=None, action=ACTION, preview_text=PREVIEW):
        self.workspace = workspace
        self.report = report
        specs = []

        def add(name, description, params, fn, optional=()):
            keys = tuple(k for k in params if k not in optional)
            schema = dict(type="object", properties=params, required=list(keys), additionalProperties=False)

            def call(args):
                fields(args, keys, optional)
                return fn(**args)

            specs.append((dict(name=name, description=description, inputSchema=schema), call))

        add("observe", "读当前双臂、持物、箱口、步数和接触状态。", {}, workspace.observe)
        add(
            "read_skill",
            "读取 direct、raise_then_shift 或会话草稿的源码和版本。原版只读。",
            {"name": STRING},
            workspace.routes.read,
        )
        add(
            "save_skill",
            WRITE,
            dict(source=dict(type="string", maxLength=4096), parent={"type": ["string", "null"]}),
            workspace.routes.draft,
            ("parent",),
        )
        if memory is None:
            add("preview_actions", PREVIEW, dict(actions=array(ACTION, 1, 2)), workspace.preview)
        else:
            add(
                "recall",
                "按当前目的和物品查找可选历史经验与技能，all 表示所有物品。",
                memory.schema(),
                memory.lookup,
            )
            add(
                "preview_actions",
                preview_text
                + " 若有引用过的经验，可在 actions 外的 experience_ids 填参考编号列表。无参考可省略。",
                dict(actions=array(action, 1, 2), experience_ids=array(STRING, 0, 8)),
                memory.preview,
                ("experience_ids",),
            )
        if execute is not None:
            add(
                "execute_preview",
                "只执行最近一次预演的 plan_id，使用后失效。收到实测回读再决定下一步。",
                dict(plan_id=STRING),
                execute,
            )
        super().__init__(specs)

    def invoke(self, name, arguments):
        w = self.workspace
        start = w.c.step
        if name == "save_skill":
            w.discard()
        try:
            if w.halted or type(name) is not str or name not in self.tools or type(arguments) is not dict:
                raise ValueError("工具、参数或会话状态无效")
            result = dict(ok=True, **self.tools[name][1](arguments))
        except (ValueError, TypeError, OverflowError) as exc:
            w.discard()
            if w.halted or w.c.step != start:
                raise
            result = dict(ok=False, reason=str(exc), sent=0)
        record = dict(start=start, step=w.c.step, tool=name, arguments=arguments, result=result)
        self.calls.append(record)
        return self.report(record) if self.report else result

    def specs(self):
        return [spec for spec, _ in self.tools.values()]
