"""Stable OpenAI aliases for the operator's image + function + JSON-schema workflow.

The Models API reports access, not capabilities. Intersect it with the documented
Responses capabilities of each family. Do not guess settings for an unknown ID.
https://developers.openai.com/api/docs/models
https://developers.openai.com/api/docs/guides/reasoning
"""

DEFAULT_MODEL = "gpt-6.3-astra"
DEFAULT_EFFORT = "high"
STANDARD = ("low", "medium", "high", "xhigh")
DEEP = (*STANDARD, "max")
OPTIONAL = ("none", *STANDARD)
EFFORTS = {
    DEFAULT_MODEL: DEEP,
    "gpt-6.2-astra": DEEP,
    "gpt-6.2-sol": DEEP,
    "gpt-6.1-sol": DEEP,
    "gpt-6.1-terra": ("none", *DEEP),
    "gpt-6-astra": DEEP,
    "gpt-6-sol": ("none", *DEEP),
    "gpt-6-luna": ("none", *DEEP),
    "gpt-5.6-sol": ("none", *DEEP),
    "gpt-5.6-terra": ("none", *DEEP),
    "gpt-5.6-luna": ("none", *DEEP),
    "gpt-5.5": OPTIONAL,
    "gpt-5.5-pro": ("medium", "high"),
    "gpt-5.4": OPTIONAL,
    "gpt-5.4-mini": OPTIONAL,
    "gpt-5.4-nano": OPTIONAL,
    "gpt-5.3-codex": STANDARD,
    "gpt-5.2": OPTIONAL,
    "gpt-5.1": ("none", "low", "medium", "high"),
    "gpt-4.1": (),
    "gpt-4.1-mini": (),
    "gpt-4o": (),
    "gpt-4o-mini": (),
}
PREFERRED = (DEFAULT_MODEL, "gpt-6.2-astra", "gpt-6.2-sol")


def compatible_models(available):
    return {name: values for name, values in EFFORTS.items() if name in available}


def select_settings(options, model, effort):
    if not isinstance(model, str) or model not in options:
        raise ValueError("当前账号没有这个可用的操控模型")
    supported = options[model]
    if effort is None and model == DEFAULT_MODEL and DEFAULT_EFFORT in supported:
        effort = DEFAULT_EFFORT
    if effort is None:
        effort = "low" if "low" in supported else "medium" if supported else None
    if effort is not None and effort not in supported:
        raise ValueError("这个模型不支持所选思考深度")
    return model, effort
