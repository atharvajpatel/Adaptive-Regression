"""Unit tests (CPU, no fitted model needed): portable loading of work dirs across Windows and Linux.

A Windows fit stores ``final.json`` ``har_root`` with backslashes; a Linux fit stores slashes. Member paths in
``state.json`` always use slashes. ``portable_work_dir`` must give a folder the frozen loader can read on POSIX,
without changing any fitted file.
"""

import hashlib
import json
import os
import shutil
from pathlib import Path

import pytest

import adaptive_regressor as A


def _work(tmp_path, har_root, kind="stack_rules"):
    w = tmp_path / "work"
    run = w / "har" / "runs" / "fit_s0_ref_fast"
    (run / "members").mkdir(parents=True)
    (run / "state.json").write_text(json.dumps({"members": {"E1": {"file": "members/E1.pkl"}}}))
    (run / "members" / "E1.pkl").write_bytes(b"x")
    final = {"kind": kind, "har_root": har_root, "names": ["lib:E1", "E12:E12"], "stack": {"w": [0.5, 0.5]}}
    (w / "final.json").write_text(json.dumps(final))
    (w / "schema.json").write_text(json.dumps({"cols": []}))
    (w / "rules.pkl").write_bytes(b"rules-bytes")
    return w, final


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def test_windows_final_on_posix_gives_view(tmp_path):
    w, final = _work(tmp_path, r"har\runs\fit_s0_ref_fast")
    before = {p.name: _sha(p) for p in w.iterdir() if p.is_file()}
    d, view = A.portable_work_dir(str(w), sep="/")
    try:
        assert view is not None
        assert d == view
        vf = json.loads((Path(view) / "final.json").read_text())
        root = Path(vf["har_root"])
        assert root.is_absolute()
        assert (root / "state.json").is_file()
        # the frozen loader does os.path.join(view, har_root): an absolute har_root wins
        assert Path(os.path.join(view, vf["har_root"])) == root
        assert {k: v for k, v in vf.items() if k != "har_root"} == {k: v for k, v in final.items() if k != "har_root"}
        st = json.loads((root / "state.json").read_text())
        assert (root / st["members"]["E1"]["file"]).is_file()  # member paths use "/" (portable)
        for name in ("schema.json", "rules.pkl"):
            assert _sha(Path(view) / name) == _sha(w / name)
    finally:
        shutil.rmtree(view, ignore_errors=True)
    assert {p.name: _sha(p) for p in w.iterdir() if p.is_file()} == before  # fitted files unchanged


@pytest.mark.parametrize(
    ("har_root", "sep"),
    [
        ("har/runs/fit_s0_ref_fast", "/"),  # Linux fit, Linux load
        ("har/runs/fit_s0_ref_fast", "\\"),  # Linux fit, Windows load (Windows accepts "/")
        (r"har\runs\fit_s0_ref_fast", "\\"),  # Windows fit, Windows load
    ],
)
def test_native_cases_need_no_view(tmp_path, har_root, sep):
    w, _ = _work(tmp_path, har_root)
    assert A.portable_work_dir(str(w), sep=sep) == (str(w), None)


def test_prior_model_needs_no_view(tmp_path):
    w, _ = _work(tmp_path, r"har\runs\fit_s0_ref_fast", kind="prior")
    assert A.portable_work_dir(str(w), sep="/") == (str(w), None)


def test_missing_root_is_left_to_the_frozen_loader(tmp_path):
    w, _ = _work(tmp_path, r"har\runs\does_not_exist")
    assert A.portable_work_dir(str(w), sep="/") == (str(w), None)
