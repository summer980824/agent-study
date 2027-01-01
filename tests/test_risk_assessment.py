import pytest
from pydantic import ValidationError

from agent_study.tools.risk_assessment import RiskAssessment, RiskLevel

VALID = {
    "risk_level": "LOW",
    "summary": "Normal domestic transfer within expected amount.",
    "risk_indicators": [],
    "requires_manual_review": False,
}


def _valid(**overrides: object) -> RiskAssessment:
    return RiskAssessment(**{**VALID, **overrides})


class TestRiskLevel:
    @pytest.mark.parametrize("level", [RiskLevel.LOW, RiskLevel.MEDIUM, RiskLevel.HIGH])
    def test_members_are_strings_with_expected_values(self, level: RiskLevel):
        assert isinstance(level, str)
        assert level.value == level.name

    def test_values_are_uppercase_names(self):
        assert {level.value for level in RiskLevel} == {"LOW", "MEDIUM", "HIGH"}


class TestValidAssessment:
    @pytest.mark.parametrize("level", ["LOW", "MEDIUM", "HIGH"])
    def test_accepts_each_risk_level_string(self, level: str):
        assessment = _valid(risk_level=level)
        assert assessment.risk_level is RiskLevel(level)
        assert assessment.risk_level == level

    def test_accepts_enum_member_directly(self):
        assert _valid(risk_level=RiskLevel.HIGH).risk_level is RiskLevel.HIGH

    def test_accepts_non_empty_risk_indicators(self):
        indicators = ["Unusual amount", "High-risk country"]
        assessment = _valid(risk_indicators=indicators)
        assert assessment.risk_indicators == indicators

    def test_accepts_manual_review_true(self):
        assert _valid(requires_manual_review=True).requires_manual_review is True

    def test_round_trips_through_dict_and_json(self):
        assessment = _valid(risk_level="HIGH", risk_indicators=["Large transfer"])
        dumped = assessment.model_dump(mode="json")
        assert dumped["risk_level"] == "HIGH"
        assert RiskAssessment.model_validate(dumped) == assessment
        assert RiskAssessment.model_validate_json(assessment.model_dump_json()) == assessment

    def test_input_dict_is_not_aliased(self):
        data = dict(VALID, risk_indicators=["indicator"])
        assessment = RiskAssessment.model_validate(data)
        assessment.risk_indicators.append("another")
        assert data["risk_indicators"] == ["indicator"]


class TestRequiredFields:
    @pytest.mark.parametrize(
        "field", ["risk_level", "summary", "risk_indicators", "requires_manual_review"]
    )
    def test_missing_field_is_rejected(self, field: str):
        data = {key: value for key, value in VALID.items() if key != field}
        with pytest.raises(ValidationError) as excinfo:
            RiskAssessment.model_validate(data)
        assert excinfo.value.errors()[0]["loc"] == (field,)
        assert excinfo.value.errors()[0]["type"] == "missing"

    @pytest.mark.parametrize(
        "field", ["risk_level", "summary", "risk_indicators", "requires_manual_review"]
    )
    def test_none_is_rejected_for_every_field(self, field: str):
        with pytest.raises(ValidationError):
            _valid(**{field: None})


class TestRiskLevelField:
    @pytest.mark.parametrize("level", ["low", "CRITICAL", "", "UNKNOWN", "Medium"])
    def test_rejects_invalid_risk_level_strings(self, level: str):
        with pytest.raises(ValidationError):
            _valid(risk_level=level)

    @pytest.mark.parametrize("level", [0, 1, ["LOW"], {"level": "LOW"}])
    def test_rejects_non_string_risk_levels(self, level: object):
        with pytest.raises(ValidationError):
            _valid(risk_level=level)


class TestSummary:
    def test_rejects_empty_string(self):
        with pytest.raises(ValidationError) as excinfo:
            _valid(summary="")
        assert excinfo.value.errors()[0]["loc"] == ("summary",)
        assert excinfo.value.errors()[0]["type"] == "string_too_short"

    def test_accepts_single_character(self):
        assert _valid(summary="a").summary == "a"

    def test_min_length_counts_raw_characters_without_stripping(self):
        assert _valid(summary=" ").summary == " "

    @pytest.mark.parametrize("summary", [123, ["ok"], {"text": "ok"}])
    def test_rejects_non_string_types(self, summary: object):
        with pytest.raises(ValidationError):
            _valid(summary=summary)


class TestRiskIndicators:
    def test_accepts_empty_list(self):
        assert _valid(risk_indicators=[]).risk_indicators == []

    def test_accepts_unicode_strings(self):
        assert _valid(risk_indicators=["金额异常", "跨境交易"]).risk_indicators == [
            "金额异常",
            "跨境交易",
        ]

    def test_rejects_bare_string(self):
        with pytest.raises(ValidationError):
            _valid(risk_indicators="Unusual amount")

    @pytest.mark.parametrize("indicators", [["ok", 1], [None], [True]])
    def test_rejects_non_string_items(self, indicators: list[object]):
        with pytest.raises(ValidationError):
            _valid(risk_indicators=indicators)

    def test_rejects_non_list_types(self):
        with pytest.raises(ValidationError):
            _valid(risk_indicators={"indicator": "ok"})


class TestExtraFields:
    def test_rejects_an_unknown_field(self):
        with pytest.raises(ValidationError) as excinfo:
            _valid(approve=True)
        assert excinfo.value.errors()[0]["loc"] == ("approve",)
        assert excinfo.value.errors()[0]["type"] == "extra_forbidden"

    def test_rejects_unknown_field_via_model_validate_json(self):
        raw = (
            '{"risk_level":"LOW","summary":"ok","risk_indicators":[],'
            '"requires_manual_review":false,"extra_field":"injected"}'
        )
        with pytest.raises(ValidationError):
            RiskAssessment.model_validate_json(raw)


class TestJsonSchema:
    def test_declares_all_fields_as_required(self):
        schema = RiskAssessment.model_json_schema()
        assert set(schema["required"]) == {
            "risk_level",
            "summary",
            "risk_indicators",
            "requires_manual_review",
        }

    def test_forbids_additional_properties(self):
        assert RiskAssessment.model_json_schema()["additionalProperties"] is False

    def test_risk_level_enum_is_exposed_for_structured_output(self):
        schema = RiskAssessment.model_json_schema()
        ref = schema["properties"]["risk_level"]["$ref"]
        def_name = ref.rsplit("/", 1)[-1]
        assert schema["$defs"][def_name]["enum"] == ["LOW", "MEDIUM", "HIGH"]

    def test_carries_summary_min_length(self):
        schema = RiskAssessment.model_json_schema()
        assert schema["properties"]["summary"]["minLength"] == 1

    def test_risk_indicators_is_array_of_strings(self):
        schema = RiskAssessment.model_json_schema()
        prop = schema["properties"]["risk_indicators"]
        assert prop["type"] == "array"
        assert prop["items"]["type"] == "string"

    def test_every_property_has_a_description(self):
        properties = RiskAssessment.model_json_schema()["properties"]
        for name in (
            "risk_level",
            "summary",
            "risk_indicators",
            "requires_manual_review",
        ):
            assert properties[name]["description"]
