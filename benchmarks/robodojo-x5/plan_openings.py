"""One independent slow-layer proposal per archived RGB frame. No control tools."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from nero_api_planner import OpenAIPlanner, load_api_key
from robodojo_learning import RoboDojoLearning
from robodojo_models import DEFAULT_MODEL, DEFAULT_EFFORT
from robodojo_shoe_vision import TABLE_Z, project, coordinate_frame

OBJECTS = ['hammer', 'car', 'brush', 'shoe']
TEXT = {'type': 'string'}
PIXEL = {'type': 'array', 'items': {'type': 'integer'}, 'minItems': 2, 'maxItems': 2}
FIELDS = {
    'rim_near_left_clockwise': {'type': 'array', 'items': PIXEL, 'minItems': 4, 'maxItems': 4},
    'blockers': {'type': 'array', 'items': {'enum': OBJECTS}},
    'uncertain': {'type': 'array', 'items': {'enum': OBJECTS}},
    'assessment': TEXT,
    'box_decision': {'enum': ['keep', 'move_now', 'clear_first', 'other_site', 'observe']},
    'first_target': {'enum': OBJECTS + ['box_wall', 'observe']},
    'first_arm': {'enum': ['left', 'right', 'none']},
    'contact_px': PIXEL,
    'first_reason': TEXT, 'other_arm': TEXT, 'before_execution': TEXT,
    'remaining_plan': TEXT, 'stop_condition': TEXT,
}
SCHEMA = dict(type='object', properties=FIELDS, required=list(FIELDS), additionalProperties=False)
INSTRUCTIONS = """你是双臂装箱慢层。仅独立制定本局计划，不发动作。只依据本次图像和上下文。
返回简明中文。像素以图像左上角为原点，右为正x，下为正y。先定位当前箱口四角，字段
rim_near_left_clockwise 固定按图像近左、远左、远右、近右顺序。候选区四边形是箱底在桌面的投影。
判断初始四物体与候选区的重叠，明确重叠列入 blockers，边界不确定列入 uncertain，不能重复。
独立选择是否搬箱及何时搬，可另选位置。指定首个拟预演目标和手臂，contact_px 填目标物上可夹部位
中心像素，夹壁则填近侧壁段上沿，若先观察填 [-1,-1]。说明另一臂如何配合、执行前需要什么验证、
剩余顺序与遇阻如何处理。不预设抓取或路径成功。"""

def save(path, obj):
    with path.open('x', encoding='utf8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--logs', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--api-key-file', type=Path, default=Path('.env.local'))
    parser.add_argument('--send', action='store_true', help='Allow up to three paid planning calls')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    # Nominal working area, independent of the fitted rim in the successful run.
    xy = np.array([[-.0925, -.189], [-.0925, -.021], [.0925, -.021], [.0925, -.189]])
    box = project(np.c_[xy, np.full(4, TABLE_Z)], (480, 640)).round(2).tolist()
    source = args.logs / 'shoe-learning-20261212/seed1/initial-context.json'
    rubric = json.loads(source.read_bytes())['official_description_and_scoring']
    demo = RoboDojoLearning.packing_demo()
    if not demo:
        raise ValueError('Missing reviewed demonstration')
    context = dict(operator='四件装箱并回位，预算1300步。现为第0步，只有一张640×480头部RGB图。',
                   coordinate_frame=coordinate_frame(), candidate_table_px=box,
                   official_description_and_scoring=rubric, packing_demonstration=demo)
    model, effort = DEFAULT_MODEL, DEFAULT_EFFORT
    text = dict(context=context, instructions=INSTRUCTIONS, schema=SCHEMA, model=model, effort=effort)
    request = args.out / 'request.json'
    if request.exists():
        if json.loads(request.read_bytes()) != text:
            raise ValueError('Use another folder for a changed prompt')
    else:
        save(request, text)
    frames = []
    for c in json.loads((HERE / 'layout_cases.json').read_bytes())['cases']:
        path = args.logs / c['frame']
        if hashlib.sha256(path.read_bytes()).hexdigest() != c['sha256']:
            raise ValueError('Source digest mismatch')
        with Image.open(path) as image:
            if image.size != (640, 480):
                raise ValueError('Wrong camera size')
            frames.append((c['seed'], c['sha256'], np.asarray(image.convert('RGB'))))
    if [f[0] for f in frames] != [0, 1, 2]:
        raise ValueError('Expected three archived seeds')
    print('Validated inputs', box, flush=True)
    if not args.send:
        return
    key = load_api_key(args.api_key_file)
    if not key:
        raise ValueError('Planner credentials unavailable')
    api = OpenAIPlanner(key)
    for seed, digest, frame in frames:
        dest = args.out / f'seed{seed}.json'
        if dest.exists():
            continue
        t = time.monotonic()
        proposal, stats = api.plan_stage(context, [frame], None, lambda: None,
                                         model=model, instructions=INSTRUCTIONS, schema=SCHEMA,
                                         effort=effort)
        save(dest, dict(seed=seed, source_sha256=digest, proposal=proposal,
                        stats=stats, seconds=round(time.monotonic()-t, 2)))
        print(seed, stats, proposal['first_target'], flush=True)


if __name__ == '__main__':
    main()
