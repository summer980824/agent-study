import pytest
import yaml
from jinja2 import UndefinedError

from agent_study.prompts.loader import load_prompt


def write_template(tmp_path, data, filename="prompt.yaml"):
    p = tmp_path / filename
    p.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    return p


BASE_TEMPLATE = {
    "name": "demo_prompt",
    "version": "1.2.3",
    "variables": {
        "required": ["order_id"],
        "defaults": {"currency": "CNY", "channel": "app"},
    },
    "system": "你是审核助手，渠道为 {{ channel }}。",
    "user": "订单 {{ order_id }} 金额 {{ currency }} 元",
}


def test_load_bundled_risk_control_prompt_uses_defaults(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    name, ver, system, user = load_prompt(
        "risk_control_analyst.yaml",
        transaction_amount=49800,
        payment_method="银行卡在线支付",
        device_info="新设备登录",
        history_summary="账户注册 400 天",
    )

    assert name == "risk_control_analyst"
    assert ver == "1.0.0"
    assert "资深金融风控分析师" in system
    assert "49800 CNY" in user
    assert "银行卡在线支付" in user
    assert "{{" not in user


def test_load_bundled_v2_prompt_contains_compliance_rule():
    _, ver, _, user = load_prompt(
        "risk_control_analyst_v2.yaml",
        transaction_amount=100,
        payment_method="支付宝",
        device_info="常用设备",
        history_summary="无异常",
    )

    assert ver == "2.0.0"
    assert "合规边界" in user


def test_explicit_path_and_kwarg_override_defaults(tmp_path):
    p = write_template(tmp_path, BASE_TEMPLATE)

    name, ver, system, user = load_prompt(
        p, order_id="A-100", currency="USD", channel="web"
    )

    assert (name, ver) == ("demo_prompt", "1.2.3")
    assert system == "你是审核助手，渠道为 web。"
    assert user == "订单 A-100 金额 USD 元"


def test_relative_path_prefers_existing_file_in_cwd(tmp_path, monkeypatch):
    write_template(tmp_path, BASE_TEMPLATE, filename="local_only.yaml")
    write_template(
        tmp_path,
        {**BASE_TEMPLATE, "version": "9.9.9"},
        filename="risk_control_analyst.yaml",
    )
    monkeypatch.chdir(tmp_path)

    _, ver, _, _ = load_prompt("risk_control_analyst.yaml", order_id="X")

    assert ver == "9.9.9"


def test_missing_required_variable_raises_value_error(tmp_path):
    p = write_template(tmp_path, BASE_TEMPLATE)
    p2 = write_template(
        tmp_path,
        {
            **BASE_TEMPLATE,
            "variables": {"required": ["order_id", "user_id"], "defaults": {}},
        },
        filename="two_required.yaml",
    )

    with pytest.raises(ValueError, match="缺少必填变量"):
        load_prompt(p)

    with pytest.raises(ValueError) as exc_info:
        load_prompt(p2, order_id="A-1")
    assert "user_id" in str(exc_info.value)
    assert "order_id" not in str(exc_info.value).split("缺少必填变量:")[1]


def test_strict_undefined_raises_when_template_var_not_in_required(tmp_path):
    template = {
        **BASE_TEMPLATE,
        "user": "订单 {{ order_id }}，备注 {{ remark }}",
    }
    p = write_template(tmp_path, template)

    with pytest.raises(UndefinedError):
        load_prompt(p, order_id="A-1")


def test_required_variable_can_be_satisfied_by_defaults(tmp_path):
    template = {
        **BASE_TEMPLATE,
        "variables": {
            "required": ["currency"],
            "defaults": {"currency": "CNY", "channel": "app"},
        },
        "user": "币种 {{ currency }}",
    }
    p = write_template(tmp_path, template)

    _, _, _, user = load_prompt(p)

    assert user == "币种 CNY"


def test_template_without_variables_section(tmp_path):
    p = write_template(
        tmp_path,
        {"name": "simple", "version": "1", "system": "固定设定", "user": "你好"},
    )

    assert load_prompt(p) == ("simple", "1", "固定设定", "你好")


def test_nonexistent_file_raises_file_not_found(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    with pytest.raises(FileNotFoundError):
        load_prompt("does_not_exist_anywhere.yaml")
