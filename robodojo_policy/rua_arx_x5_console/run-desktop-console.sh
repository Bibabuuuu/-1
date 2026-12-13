#!/usr/bin/env bash
set -euo pipefail

base="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$base/isaac-venv/bin/activate"
cd "$base/RoboDojo"
export OMNI_KIT_ACCEPT_EULA=YES PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export ROBODOJO_MAX_BASH_RETRIES=2 ROBODOJO_RUN_ID="rua-console-$(date +%Y%m%d-%H%M%S)-$$"
if [[ -f /usr/share/vulkan/icd.d/nvidia_icd.json ]]; then
    export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json
fi

seed="${1:-0}"
port="${2:-16170}"
bash scripts/robodojo.sh client --task pack_objects_into_box_random \
    --policy-name rua_arx_x5_console --policy-host 127.0.0.1 --policy-port "$port" \
    --env-cfg arx_x5 --action-type ee --seed "$seed" --eval-num 1 --ckpt astra-console --env-gpu 0

result="eval_result/RoboDojo/pack_objects_into_box_random/rua_arx_x5_console/arx_x5/${seed}_ckpt_name=astra-console,action_type=ee/$ROBODOJO_RUN_ID/_result.json"
if [[ -f "$result" ]]; then
    python -c 'import json,sys; r=json.load(open(sys.argv[1])); print("RUA_RESULT\t" + json.dumps(r["details"]["0"]))' "$result"
fi
