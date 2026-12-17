"""Member E names: the legacy sort rank and the piecewise ids (no fit, no GPU)."""

import importlib.util
from pathlib import Path

import pytest

_P = Path(__file__).resolve().parents[1] / "src" / "adaptive_regressor" / "_frozen" / "core" / "halmodel" / "enames.py"
if not _P.is_file():
    import adaptive_regressor

    _P = adaptive_regressor.HAR_ROOT / "halmodel" / "enames.py"
_spec = importlib.util.spec_from_file_location("enames", _P)
EN = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(EN)


def test_legacy_order():
    """The scheduler order of the ids before the rename (hand-checked against the old id strings)."""
    ids = [
        "E1",
        "E2",
        "E3",
        "E4@1024",
        "E5@1024",
        "E7@1024",
        "E8@2048",
        "E9@2048",
        "E10",
        "E11",
        "E10@1024",
        "E13@4096",
        "E4@512",
        "E6@1024",
        "E14@4096",
        "E9@1024",
    ]
    want = [
        "E4@1024",
        "E4@512",
        "E5@1024",
        "E6@1024",
        "E7@1024",
        "E2",
        "E1",
        "E9@1024",
        "E8@2048",
        "E9@2048",
        "E13@4096",
        "E14@4096",
        "E10",
        "E11",
        "E10@1024",
        "E3",
    ]
    assert sorted(ids, key=EN.legacy_key) == want
    assert sorted(["E10", "E2"]) == ["E10", "E2"]  # plain string order differs
    assert sorted(["E10", "E2"], key=EN.legacy_key) == ["E2", "E10"]


def test_legacy_name_is_injective():
    ids = [f"E{k}" for k in (1, 2, 3, 10, 11)] + [
        f"E{k}@{m}" for k in range(4, 15) if k != 12 for m in (512, 1024, 2048, 4096, 8192)
    ]
    names = [EN.legacy_name(a) for a in ids]
    assert len(set(names)) == len(names)
    assert EN.legacy_name("HAL_s0_m1") == "HAL_s0_m1"


@pytest.mark.parametrize(
    ("arm", "member", "M", "aid"),
    [
        ("kmeans_shared2048_box", "E4", 2048, "E8@2048"),
        ("kmeans_shared1024_box", "E7", 1024, "E9@1024"),
        ("quantile_feature", "E4", None, "E10"),
        ("quantile_feature", "E7", 1024, "E11@1024"),
        ("kmeans_own4096", "E4", 4096, "E13@4096"),
        ("kmeans_own4096", "E7", 4096, "E14@4096"),
    ],
)
def test_piecewise_aid(arm, member, M, aid):
    assert EN.piecewise_aid(arm, member, M) == aid
    assert EN.base(aid) == aid.split("@")[0]


def test_rule_key():
    rules = ["R_PRES", "FIRE_E8_E11", "R_LOWD", "FIRE_E2", "R_BIT", "R_EQ"]
    assert sorted(rules, key=EN.rule_key) == ["R_BIT", "FIRE_E2", "R_EQ", "R_LOWD", "FIRE_E8_E11", "R_PRES"]
