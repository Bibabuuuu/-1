"use strict";

// Exercise exactly the client-side classifier, without loading the console or a simulator.
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const assert = require("node:assert/strict");
const vm = require("node:vm");
const html = fs.readFileSync(path.join(__dirname, "..", "robodojo_slip.html"), "utf8");
const source = html.split('<script id="grip-risk">')[1].split("</script>")[0];
const evaluate = vm.runInNewContext(source + "\ngripRisk");

function rows(count = 21, verified = true) {
  return Array.from({length: count}, (_, step) => ({
    step, width: 48, rise: 20, trend: [null, null, [0, 0]],
    status: step === 0 ? "anchor" : "quiet",
    old: {}, events: step === 1 && verified ? [{code:"lift_verified"}] : [],
    windows: Object.fromEntries([1,5,10].filter(n => step >= n).map(n =>
      [n, {start:step - n, edge:1, coarse:2, status:"quiet"}])),
  }));
}
function motion(row, n = 1) {
  Object.assign(row.windows[n], {status:"change", edge:55, coarse:55});
  row.status = "change";
}
const risk = r => evaluate(r, 0);
const end = r => risk(r).at(-1);

test("a stationary view without a lift never licenses transport", () => {
  const r = rows(21, false);
  assert.equal(risk(r)[0].level, "base");
  assert.equal(end(r).level, "verify");
  assert.ok(risk(r).every(x => x.speed === 0));
  r[19].rise = 31;
  r[20].rise = 36;
  assert.equal(end(r).follow, "motion");
  assert.equal(end(r).level, "normal");
});

test("a single pulse after lift reduces speed temporarily, without recommending a stop", () => {
  const r = rows();
  motion(r[12]);
  const output = risk(r);
  assert.equal(output[11].speed, 100);
  assert.equal(output[12].speed, 40);
  assert.equal(output[14].level, "slow");
  assert.equal(output[15].level, "normal");
});

test("differentiate fading, persistent, reversing and accelerating local motion", () => {
  const r = rows();
  const a = r.at(-1);
  a.trend = [[3,0],[3,0],[1.4,0]];
  a.windows[10].edge = 28;
  assert.equal(end(r).trend, "同向减弱");
  assert.equal(end(r).level, "mild");
  a.trend = [[2,0],[2,0],[2,0]];
  assert.equal(end(r).level, "hold");
  a.windows[10].edge = 1;
  assert.equal(end(r).level, "slow");
  a.trend = [[2,0],[-2,0],[2,0]];
  assert.equal(end(r).level, "normal");
  a.trend = [[0,0],[2,0],[3,0]];
  a.windows[10].coarse = 18;
  assert.equal(end(r).level, "hold");
  assert.equal(end(r).trend, "同向加快");
});

test("a corroborated spike needs no 15-step wait", () => {
  const r = rows(7);
  motion(r[6]); motion(r[6], 5); r[6].trend[2] = [5,1];
  assert.equal(end(r).level, "hold");
});

test("three adjacent pulses escalate, stillness alone cannot clear a stop", () => {
  const r = rows();
  for (const t of [8,9,10]) motion(r[t]);
  const output = risk(r);
  assert.equal(output[9].level, "slow");
  assert.equal(output[10].level, "hold");
  assert.equal(output[12].level, "hold");
  assert.equal(output[13].level, "verify");
  assert.equal(output.at(-1).speed, 0);
  r.at(-1).events.push({code:"grip_probe_verified"});
  assert.equal(end(r).level, "normal");
});

test("a waiting controller, support evidence, or failed tracking override a quiet wrist", () => {
  const r = rows();
  r[13].events.push({code:"held_observation_required"});
  r[15].old.follows_wrist = true;
  r[17].rise = 40;
  assert.equal(end(r).level, "verify");
  r[18].events.push({code:"held_observation_required", grip_verified:true});
  assert.equal(end(r).level, "normal");
  r[19].old.status = r[20].old.status = "unobserved";
  assert.equal(end(r).speed, 0);
  r[20].old.stays_at_support = true;
  assert.equal(end(r).level, "hold");
});

test("joint trend needs several small increments, then visual support to slow", () => {
  const r = rows();
  r[20].width += .14;
  assert.equal(end(r).level, "normal");
  for (let i=16; i<=20; i++) r[i].width = 48 + (i-15)*.026;
  assert.equal(end(r).level, "mild");
  r[20].trend[2] = [1.1,0];
  assert.equal(end(r).level, "slow");
  r[17].events.push({code:"held_observation_required"});
  assert.equal(end(r).speed, 0);
});

test("empty jaws, unexpected opening and confirmed loss persist until a new grasp", () => {
  const r = rows();
  r[14].width = 1.5;
  assert.equal(end(r).level, "loss");
  r[19].events.push({code:"shoe_dropped_confirmed"});
  assert.equal(end(r).level, "dropped");
  assert.equal(end(rows()).level, "normal");
  const opening = rows();
  opening[16].width += 7;
  motion(opening[16]);
  assert.equal(end(opening).level, "loss");
});

test("a declared release is not mistaken for a loss, explicit drop still wins", () => {
  const r = rows();
  r[13].events.push({code:"narrow_release_started"});
  r[14].width = 1.5;
  assert.equal(end(r).level, "release");
  assert.equal(end(r).speed, null);
  r[17].events.push({code:"shoe_dropped_confirmed"});
  assert.equal(end(r).level, "dropped");
});

test("at the box, a shift invalidates the current placement, even after a stable lift", () => {
  const r = rows();
  r[18].events.push({code:"transfer_verified"});
  r[20].reference_edge = 40;
  assert.equal(end(r).level, "verify");
  motion(r[20]);
  assert.equal(end(r).level, "hold");
});

test("a gap, a clipped history, stale windows or unavailable inputs cannot prove stability", () => {
  const r = rows();
  const gap = r.filter(row => row.step !== 11);
  assert.equal(risk(gap)[11].level, "missing");
  assert.equal(end(gap).speed, 0);
  assert.equal(end(r.slice(5)).speed, 0);
  r[20].windows[1].start = 15;
  assert.equal(end(r).level, "missing");
  r[20].windows[1].start = 19;
  r[20].width = null;
  assert.equal(end(r).level, "missing");
  r[20].width = 48;
  r[20].reason = "图片缺失";
  assert.equal(end(r).level, "missing");
});

test("no direct access to truth, outside data, future steps or actions", () => {
  const code = source.replace(/\/\/[^\n]*/g, "");
  assert.doesNotMatch(code, /\b(document|fetch|window|XMLHttpRequest|WebSocket|sendBeacon|postMessage|archive|truth)\b/);
  const r = rows();
  motion(r[13]); r[19].width = .8;
  const snapshot = JSON.stringify(r);
  const expected = risk(r);
  for (let i=0; i<r.length; i++) assert.deepEqual(end(r.slice(0,i+1)), expected[i]);
  assert.equal(JSON.stringify(r), snapshot);
  const shifted = r.map(row => ({ ...row, step:row.step+98, truth:{height:999},
    windows:Object.fromEntries(Object.entries(row.windows).map(([k,v]) => [k,{...v, start:v.start+98}])) }));
  assert.deepEqual(evaluate(shifted, 98), expected);
});
