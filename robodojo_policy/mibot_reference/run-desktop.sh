#!/usr/bin/env bash
set -euo pipefail

ref="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
base="$(dirname "$ref")"
policy="$ref/Mibot_RUA"
source "$base/isaac-venv/bin/activate"
cd "$base/RoboDojo"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export MIBOT_RUA_RUNS_ROOT="$ref/runs"

case "${1:-}" in
    check)
        python "$policy/artifacts.py" check
        MIBOT_RUA_ARTIFACTS_DIR="$ref" python "$policy/artifacts.py" knowledge \
            --ckpt eval --seeds 0,1,2 --tasks pack_objects_into_box_random
        policy_module="$PWD/XPolicyLab/policy/Mibot_RUA"
        if [[ ! -e "$policy_module" && ! -L "$policy_module" ]]; then
            ln -s -- "$policy" "$policy_module"
        fi
        if [[ "$(readlink -f "$policy_module")" != "$policy" ]]; then
            echo "The existing MiBot policy belongs to another installation." >&2
            exit 1
        fi
        python - "$policy" <<'PY'
import sys
from pathlib import Path

import numpy as np

from XPolicyLab.policy.Mibot_RUA import deploy

policy = Path(sys.argv[1])
submission = deploy._submission()
submission.load_knowledge(
    "pack_objects_into_box_random", policy / "checkpoints" / "RoboDojo-eval-arx_x5-joint-2", policy, "eval"
)

class DebugEpisode:
    steps = 0

    def is_episode_end(self):
        return self.steps == 2

    def get_obs(self):
        return {
            "vision": dict.fromkeys(("cam_head", "cam_left_wrist", "cam_right_wrist")),
            "state": {f"{arm}_arm_joint_state": np.zeros(6) for arm in ("left", "right")},
            "instruction": "Place all objects in the box.",
        }

    def take_action(self, state):
        for arm in ("left", "right"):
            assert state[f"{arm}_arm_joint_state"].shape == (6,)
            assert state[f"{arm}_ee_joint_state"].shape == (1,)
        self.steps += 1

episode = DebugEpisode()
deploy.eval_one_episode(episode, None)
assert episode.steps == 2
print("MiBot evaluator import and frozen packing knowledge checked.")
PY
        bash scripts/robodojo.sh client --task pack_objects_into_box_random \
            --policy-name Mibot_RUA --policy-host 127.0.0.1 --policy-port 36170 \
            --env-cfg arx_x5 --action-type joint --seed 2 --eval-num 1 --ckpt eval --env-gpu 0 --dry-run
        ;;
    run)
        if pgrep -f '[s]rc/eval_client/main\.py' >/dev/null; then
            echo "An official RoboDojo episode is already running on this GPU. Its state has been preserved." >&2
            exit 1
        fi
        seed="${2:?evaluation seed}"
        policy_port="${3:?policy port}"
        api_port="${4:?model proxy port}"
        IFS= read -r MIBOT_RUA_API_KEY
        [[ -n "$MIBOT_RUA_API_KEY" ]]
        export MIBOT_RUA_API_KEY MIBOT_RUA_BASE_URL="http://127.0.0.1:$api_port/v1"
        export OMNI_KIT_ACCEPT_EULA=YES ROBODOJO_MAX_BASH_RETRIES=2
        export ROBODOJO_RUN_ID="mibot-reference-$(date +%Y%m%d-%H%M%S)-$$"
        if [[ -f /usr/share/vulkan/icd.d/nvidia_icd.json ]]; then
            export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json
        fi
        exec bash scripts/robodojo.sh client --task pack_objects_into_box_random \
            --policy-name Mibot_RUA --policy-host 127.0.0.1 --policy-port "$policy_port" \
            --env-cfg arx_x5 --action-type joint --seed "$seed" --eval-num 1 --ckpt eval --env-gpu 0
        ;;
    *)
        echo "Expected check or run." >&2
        exit 2
        ;;
esac
