"""兼容层：真实录包、平铺写法、语言归一、忽略清单。"""
from __future__ import annotations

import json

import pytest

from imagesmith.adapters import compat
from imagesmith.config import Config

REAL_CONFIG = {
    "translator": {"translator": "baidu", "target_lang": "CHS"},
    "detector": {"detector": "default", "detection_size": 1024},
    "ocr": {"ocr": "48px"},
    "inpainter": {"inpainter": "default", "inpainting_size": 1024},
    "kernel_size": 3,
    "mask_dilation_offset": 20,
    "box_threshold": 0.8,
    "unclip_ratio": 2.3,
}


def test_real_recorded_config():
    overrides, ignored = compat.parse_config(json.dumps(REAL_CONFIG))
    assert overrides["translator"] == "baidu"
    assert overrides["target_lang"] == "zh"
    assert overrides["detection_limit"] == 1024
    assert overrides["mask_dilation"] == 20
    assert overrides["inpaint_max_edge"] == 1024
    keys = {i["key"] for i in ignored}
    assert "kernel_size" in keys and "ocr" in keys and "detector.detector" in keys
    assert "box_threshold" not in keys


def test_flat_translator_and_to():
    overrides, _ = compat.parse_config({"translator": "baidu", "to": "ENG"})
    assert overrides["translator"] == "baidu"
    assert overrides["target_lang"] == "en"


def test_language_enum_normalisation():
    for raw, want in [("CHS", "zh"), ("cht", "zh-TW"), ("zh-cn", "zh"),
                      ("ENG", "en"), ("jpn", "ja"), ("kor", "ko")]:
        assert compat.normalize_lang(raw) == want


def test_unknown_language_keeps_default(caplog):
    overrides = compat.from_mmt_config({"target_lang": "Klingon"})
    assert "target_lang" not in overrides


def test_flat_inpainter():
    assert compat.from_mmt_config({"inpainter": "original"})["inpainter"] == "none"


def test_inpaint_cap():
    overrides = compat.from_mmt_config({"inpainter": {"inpainting_size": 8192}})
    assert overrides["inpaint_max_edge"] == 2048


def test_box_threshold_maps_to_real_field():
    overrides = compat.from_mmt_config({"detector": {"box_threshold": "0.9"}})
    assert overrides["box_threshold"] == 0.9
    assert set(overrides) <= {f.name for f in __import__("dataclasses").fields(Config)}


def test_bad_json_is_ignored():
    assert compat.from_mmt_config("not json") == {}
    assert compat.describe_ignored("not json") == []


def test_translate_sfx_aliases():
    assert compat.from_mmt_config({"translate_sfx": False})["translate_onomatopoeia"] is False


def test_direction():
    assert compat.from_mmt_config({"render": {"direction": "vertical"}})["direction"] == "vertical"
    assert "direction" not in compat.from_mmt_config({"render": {"direction": "diagonal"}})
