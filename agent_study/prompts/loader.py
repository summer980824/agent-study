from pathlib import Path
import yaml
from jinja2 import Environment, StrictUndefined

# StrictUndefined：模板里用了未传变量时直接报错，避免静默渲染出空字符串
env = Environment(undefined=StrictUndefined)


def load_prompt(path, **kwargs):
    p = Path(path)
    if not p.is_absolute() and not p.exists():
        p = Path(__file__).parent / p
    data = yaml.safe_load(p.read_text(encoding="utf-8"))

    # 合并默认参数 + 用户传参
    variables = {**data.get("variables", {}).get("defaults", {}), **kwargs}
    missing = set(data.get("variables", {}).get("required", [])) - set(variables)
    if missing:
        raise ValueError(f"缺少必填变量: {missing}")

    system = env.from_string(data["system"]).render(**variables)
    user = env.from_string(data["user"]).render(**variables)
    return data["name"], data["version"], system, user