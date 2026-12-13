"""Config 层面：请求覆盖永远赢，未知字段安静丢弃。"""
from __future__ import annotations

from imagesmith.config import Config


def test_merged_overrides_win():
    base = Config()
    cfg = base.merged({"target_lang": "en", "box_threshold": 0.9})
    assert cfg.target_lang == "en"
    assert cfg.box_threshold == 0.9
    assert base.target_lang == "zh"


def test_unknown_field_does_not_crash():
    cfg = Config().merged({"no_such_field": 1})
    assert not hasattr(cfg, "no_such_field")
