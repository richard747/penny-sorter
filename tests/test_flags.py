from pathlib import Path

from pennywatch.config import REQUIRED_KEY_DATE_LABELS, load_config
from pennywatch.flags import Assessment, evaluate_flags

ROOT = Path(__file__).resolve().parents[1]


def flags():
    return load_config(ROOT / "config.yaml").flags


def assess(**kwargs) -> Assessment:
    base = dict(
        side="obverse",
        reverse_type=None,
        classification_confidence=0.9,
        metal="copper",
        metal_confidence=0.7,
        year=2015,
        mint="D",
        ocr_confidence=0.9,
        guess="obverse",
    )
    base.update(kwargs)
    return Assessment(**base)


def codes(coin: Assessment) -> list[str]:
    return evaluate_flags(coin, flags()).codes


def test_shipped_config_lists_the_key_dates():
    labels = [rule.label for rule in flags().key_dates]
    for required in REQUIRED_KEY_DATE_LABELS:
        assert required in labels


def test_confident_modern_cent_is_not_flagged():
    decision = evaluate_flags(assess(), flags())
    assert decision.flagged is False
    assert decision.reasons == []


def test_wheat_reverse_is_flagged_without_an_ocr_penalty():
    decision = evaluate_flags(
        assess(
            side="reverse",
            reverse_type="wheat",
            year=None,
            mint=None,
            ocr_confidence=None,
            guess="wheat",
            metal="copper",
        ),
        flags(),
    )
    assert "wheat_cent" in decision.codes
    assert "low_ocr_confidence" not in decision.codes


def test_pre_1982_memorial_is_flagged_as_copper_not_as_a_key_date():
    found = codes(assess(year=1978, mint="D", metal="copper"))
    assert "pre_1982_copper" in found
    assert "key_date" not in found


def test_1914_d_is_a_key_date_and_1914_s_is_not():
    assert "key_date" in codes(assess(year=1914, mint="D"))
    assert "key_date" not in codes(assess(year=1914, mint="S"))
    assert any("1914-D" in reason.detail for reason in evaluate_flags(assess(year=1914, mint="D"), flags()).reasons)


def test_unreadable_mint_on_a_key_year_is_still_a_possible_match():
    reasons = evaluate_flags(assess(year=1914, mint=None, ocr_confidence=0.8), flags()).reasons
    details = " ".join(reason.detail for reason in reasons)
    assert "key_date" in [reason.code for reason in reasons]
    assert "Possible 1914-D" in details


def test_1955_plain_is_the_doubled_die_and_1955_d_is_not():
    plain = evaluate_flags(assess(year=1955, mint=""), flags())
    denver = evaluate_flags(assess(year=1955, mint="D"), flags())
    assert any("1955 doubled die" in reason.detail for reason in plain.reasons)
    assert not any("doubled die" in reason.detail for reason in denver.reasons)
    assert "pre_1982_copper" in denver.codes


def test_1922_plain_is_no_d_and_a_clear_d_is_not():
    plain = " ".join(reason.detail for reason in evaluate_flags(assess(year=1922, mint=""), flags()).reasons)
    denver = evaluate_flags(assess(year=1922, mint="D"), flags())
    assert "1922 no-D" in plain
    assert "key_date" not in denver.codes
    assert "pre_1982_copper" in denver.codes


def test_1982_is_the_small_date_rule_and_not_pre_1982():
    found = codes(assess(year=1982, mint="D", metal="zinc", metal_confidence=0.7))
    assert "key_date" in found
    assert "pre_1982_copper" not in found


def test_1943_copper_color_is_a_mismatch_and_steel_is_not():
    copper = codes(assess(year=1943, mint="", metal="copper", metal_confidence=0.8, ocr_confidence=0.9))
    steel = evaluate_flags(
        assess(year=1943, mint="", metal="steel", metal_confidence=0.8, ocr_confidence=0.9),
        flags(),
    )
    assert "composition_mismatch" in copper
    assert "pre_1982_copper" not in copper
    assert steel.flagged is False


def test_1944_steel_color_is_a_mismatch():
    found = codes(assess(year=1944, mint="D", metal="steel", metal_confidence=0.8))
    assert "composition_mismatch" in found


def test_low_confidence_and_failed_ocr_need_a_look():
    found = codes(
        assess(
            side="unknown",
            classification_confidence=0.1,
            year=None,
            mint=None,
            ocr_confidence=0.0,
            guess="wheat",
        )
    )
    assert "low_classification_confidence" in found
    assert "low_ocr_confidence" in found


def test_a_read_year_with_low_ocr_confidence_is_still_flagged():
    found = codes(assess(year=2015, mint="D", ocr_confidence=0.2))
    assert found == ["low_ocr_confidence"]
