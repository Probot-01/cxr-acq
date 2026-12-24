"""Paper 2 configs agree on where each shared table lives (KNOWN_ISSUES: C11 path mismatch)."""

from pathlib import Path

import yaml

CONFIGS = Path(__file__).resolve().parents[2] / "configs" / "paper2"


def _values(node, key):
    if isinstance(node, dict):
        for k, v in node.items():
            if k == key and isinstance(v, str):
                yield v
            else:
                yield from _values(v, key)
    elif isinstance(node, list):
        for v in node:
            yield from _values(v, key)


def test_every_config_reads_c11_where_n2_writes_it():
    out = yaml.safe_load((CONFIGS / "n2.yaml").read_text())["out"]
    seen = {}
    for p in CONFIGS.rglob("*.yaml"):
        for v in _values(yaml.safe_load(p.read_text()), "stable_pairs"):
            seen[str(p.relative_to(CONFIGS))] = v
    assert seen and all(v == out for v in seen.values()), seen


def test_paper2_outputs_live_in_one_folder():
    for p in CONFIGS.rglob("*.yaml"):
        text = p.read_text()
        assert "data/processed/p2/" not in text and "data/processed/stable/" not in text, p
