"""check_install and the writable hostbench cache (CPU only, no fit).

The frozen engine adds a "<node>|<device>" key to core/runs/logs/r28/A/hostbench.json at the first fit on a new
host. check_install must accept new keys and must reject a removed or changed shipped key.
"""

import hashlib
import json

import adaptive_regressor as A

REL = "core/runs/logs/r28/A/hostbench.json"


def _shipped():
    man = json.loads((A._FROZEN / "MANIFEST.json").read_text())
    return man["cache_files"][REL], json.loads((A._FROZEN / REL).read_text())


def _h(v):
    return hashlib.sha256(json.dumps(v, sort_keys=True).encode()).hexdigest()


def test_manifest_matches_shipped_cache():
    digests, cur = _shipped()
    assert set(digests) == set(cur)
    assert all(_h(cur[k]) == d for k, d in digests.items())


def test_new_host_key_is_accepted(tmp_path):
    digests, cur = _shipped()
    cur["newhost|cuda:Some GPU"] = {"gflops": 123.0, "time": "x", "device": "cuda"}
    p = tmp_path / "hostbench.json"
    p.write_text(json.dumps(cur, indent=1))
    assert A._cache_errors(REL, p, digests) == []


def test_changed_or_missing_key_is_rejected(tmp_path):
    digests, cur = _shipped()
    k0, k1 = sorted(cur)[:2]
    cur[k0] = dict(cur[k0], gflops=cur[k0]["gflops"] + 1)
    del cur[k1]
    p = tmp_path / "hostbench.json"
    p.write_text(json.dumps(cur))
    err = A._cache_errors(REL, p, digests)
    assert any("changed" in e for e in err) and any("missing" in e for e in err)


def test_broken_json_is_rejected(tmp_path):
    digests, _ = _shipped()
    p = tmp_path / "hostbench.json"
    p.write_text("{")
    assert A._cache_errors(REL, p, digests) == [f"cache file does not parse: {REL}"]
