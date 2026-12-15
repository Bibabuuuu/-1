"""Offline route expressions. Interpret data only, never run submitted Python.

The editable skill is a two-argument function of start and goal (world xyz,
metres by default, or xyz and yaw in caller-specified units). A draft can name scalars or points and return a list of points.
No imports, object access, loops, user-defined calls, or controller handles.
"""
import ast
import operator


ARITHMETIC = {ast.Add: operator.add, ast.Sub: operator.sub,
              ast.Mult: operator.mul, ast.Div: operator.truediv}


def scalar(x):
    if type(x) not in (int, float) or not abs(x) <= 1e6:
        raise ValueError("需要有限且在范围内的数值")
    return float(x)


def point(p, size=3):
    if type(p) not in (tuple, list) or len(p) != size:
        raise ValueError("路点必须是 xyz 三元组" if size == 3 else "路点必须是 x、y、z、偏航角四元组")
    return tuple(scalar(x) for x in p)


def route(source, start, goal, *, size=3):
    if size not in (3, 4):
        raise ValueError("只允许 xyz 或 xyz 加偏航角")
    if type(source) is not str or not 0 < len(source) <= 4096:
        raise ValueError("技能需要 1–4096 个字符")
    try:
        tree = ast.parse(source)
    except (SyntaxError, RecursionError, UnicodeError) as exc:
        raise ValueError("无法解析技能源码") from exc
    if (len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef)
            or sum(1 for _ in ast.walk(tree)) > 256):
        raise ValueError("只允许一个小型路径函数")
    fn = tree.body[0]
    args = fn.args
    if (fn.decorator_list or fn.returns or getattr(fn, "type_params", None)
            or args.vararg or args.kwarg or args.posonlyargs or args.kwonlyargs or args.defaults
            or [a.arg for a in args.args] != ["start", "goal"] or any(a.annotation for a in args.args)):
        raise ValueError("需要 def 路径名(start, goal) 且不允许装饰器和注解")
    env = {"start": point(start, size), "goal": point(goal, size)}

    def expr(node):
        if isinstance(node, ast.Name) and node.id in env:
            return env[node.id]
        if isinstance(node, ast.Constant):
            return scalar(node.value)
        if isinstance(node, (ast.Tuple, ast.List)) and len(node.elts) == size:
            return tuple(scalar(expr(v)) for v in node.elts)
        if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant):
            i = node.slice.value
            if type(i) is int and 0 <= i < size:
                return point(expr(node.value), size)[i]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -scalar(expr(node.operand))
        if isinstance(node, ast.BinOp) and type(node.op) in ARITHMETIC:
            a, b = scalar(expr(node.left)), scalar(expr(node.right))
            if isinstance(node.op, ast.Div) and not b:
                raise ValueError("路径计算除零")
            return scalar(ARITHMETIC[type(node.op)](a, b))
        raise ValueError(f"第 {node.lineno} 行不支持 {type(node).__name__} 或未定义名称")

    for line in fn.body[:-1]:
        if (not isinstance(line, ast.Assign) or len(line.targets) != 1
                or not isinstance(line.targets[0], ast.Name) or line.targets[0].id in env):
            raise ValueError("只允许赋值给新的局部变量")
        env[line.targets[0].id] = expr(line.value)
    last = fn.body[-1]
    if (not isinstance(last, ast.Return) or not isinstance(last.value, ast.List)
            or not 1 <= len(last.value.elts) <= 16):
        raise ValueError("最后一行须返回 1–16 个路点的列表")
    return [point(expr(node), size) for node in last.value.elts]
