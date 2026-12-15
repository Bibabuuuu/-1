"""Offline provenance checks for a seed-2 native pick, hold and box move."""
import argparse
import json
from pathlib import Path

from check_native_box_trial import check, read, rows, sha, settled_rim
from native_clear_trial import in_region
from robodojo_box_vision import Box


def audit(b):
    end = read(b/'end.json')
    data = read(b/'input.json')
    obs = data['context']['observation']
    check(obs['step'] == 0 and not obs['held_objects'] and data['seed'] == 2, 'start')
    def stream(name):
        f = b/(name+'.jsonl')
        return rows(f) if f.exists() else []
    decisions = stream('responses')
    calls = stream('calls')
    reqs = stream('requests')
    actions = stream('actions')
    states = stream('states')
    ik = stream('ik')
    check(len(actions) == end['issued'] == end['step'] == len(states)-1, 'step count')
    check(obs['robot_state'] == states[0]['state'], 'initial state')
    for i, r in enumerate(states):
        check(r['layout'] == 0 and r['scene'] == 1 and i == r['step'], 'observation order')
        check(sha(b/'frames'/f'{i:04d}-head.png') == r['head_sha256'], 'image hash')
    check(len(decisions) == len(calls)+1 and len(reqs)==len(calls), 'model replies')
    cursor = 0
    summary = []
    images = data['frames']
    plans = {}
    for f in [*b.glob('hold_plan_*.json'), *b.glob('planner_plan_*.json')]:
        p = read(f)
        review = ik[int(f.stem.split('_')[-1])-1]
        check(review['response']['ok'] and review['arm']==p['arm'], 'official IK')
        k = -1
        for i, phase in enumerate(p['phases']):
            if phase not in ('close','open','spread'):
                k += 1
            check(p['poses'][i]==review['poses'][k] and p['joints'][i]==review['response']['joints'][k], 'waypoint')
        check(k+1==len(review['poses']), 'unused waypoints')
        plans[p['token']] = p
    approvals = {}
    tickets = []
    for reply, req, call in zip(decisions[:-1], reqs, calls, strict=True):
        msg, = reply['output']
        name = call['tool']
        args = call['arguments']
        check(msg['name']==name==req['tool'] and json.loads(msg['arguments'])==args==req['arguments'], 'planner arguments')
        check(call['start']==cursor==req['step'] and reply['t']<=req['t']<=call['t'], 'request timing')
        check(reply['new_images']==images, 'missing feedback images')
        for camera, h in zip(('head','left_wrist','right_wrist'),images,strict=True):
            check(sha(b/'frames'/f'{cursor:04d}-cam_{camera}.jpg') == h,'planner image')
        images = call['frames']
        result = call['result']
        if name.startswith('preview_') and result['ok']:
            token = result['plan_id']
            approvals[token] = args
            check(plans[token]['arm']==args['arm'],'arm selection')
        if name.startswith('execute_'):
            token = args['plan_id']
            check(token in approvals, 'unapproved move')
            p = plans[token]
            who = p['arm']
            first = next(r['start'] for r in calls if r['result'].get('plan_id')==token)
            tickets.append((token,args['stage']))
            for cmd in actions[cursor:call['step']]:
                j = cursor-first
                check(cmd['step']==cursor and cmd['plan_id']==token and req['t']<=cmd['t']<=call['t'], 'action source')
                check(cmd['action'][who+'_arm_joint_state']==p['joints'][j] and
                      cmd['action'][who+'_ee_joint_state']==[p['commands'][j]], 'arm or grip mismatch')
                cursor+=1
        check(cursor==call['step'], 'out-of-band action')
        summary.append(dict(tool=name,arguments=args,steps=[call['start'],cursor],ok=result['ok'],
                            reason=result.get('reason'),stage=result.get('stage'),plan_id=result.get('plan_id')))
    check(cursor==len(actions) and decisions[-1]['new_images']==images, 'tail')
    answer = read(b/'answer.json')
    check(json.loads(decisions[-1]['output'][-1]['content'][0]['text'])==answer['reply'],'decision')
    result = dict(end=end,calls=summary,answer=answer,checks=[r for r in stream('events')
                  if r.get('code') in ('hold_phase','box_phase')],hashes={p.name:sha(p) for p in b.glob('*.jsonl')})
    if end['completed']:
        pick, box = tickets[0][0], tickets[-1][0]
        check(tickets==[(t,s) for t in (pick,box) for s in ('previewed','lifted')], 'stages')
        h, m = plans[pick], plans[box]
        length = len(h['phases'])
        check(h['arm']!=m['arm'] and cursor==length+len(m['phases']), 'both hands')
        check(approvals[pick]['item']==h['item'] and h['item'] not in approvals[box]['obstacles_px'], 'held item')
        for t, action in enumerate(actions):
            fixed = m['arm'] if t<length else h['arm']
            initial = states[0 if t<length else length]['state']
            check(action['action'][fixed+'_arm_joint_state']==initial[fixed+'_arm_joint_state'], 'fixed joints')
            target = initial[fixed+'_ee_joint_state'] if t<length else [h['commands'][-1]]
            check(action['action'][fixed+'_ee_joint_state']==target,'fixed grip changed')
        fixed = stream('fixed')
        check([t['step']for t in fixed]==list(range(length+1,cursor+1)), 'missing hold check')
        widths = [r['state'][h['arm']+'_gripper_width_m'][0]*1000 for r in states[length:]]
        check(in_region(end['measurement']['center_xy_m'],data['context']['target_region']), 'region')
        check(answer['reply']['decision']=='done' and end['stage']=='done' and end['hold']=='transported', 'incomplete')
        target = Box.from_pixels(m['target']['box_rim_px'],(480,640))
        result.update(held_steps=len(fixed),width_range_mm=[min(widths),max(widths)],
                      max_median_px=max(t['median_px']for t in fixed),goal=m['target'],
                      stable=settled_rim(b/'frames',target,cursor-12,cursor),
                      ik_points=[len(p['phases'])-n for p,n in [(h,12),(m,36)]])
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    result=audit(args.run)
    if args.out:
        args.out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print({k:v for k,v in result.items() if k not in ('calls','checks','hashes','answer')})
