"""参数声明表：它是 compat / capabilities / 页面控件的唯一真相。

这组测试防的就是"三份真相各写一遍然后漂移"：
* 表的键集合必须与 Config 的字段集合完全一致（新增字段忘了登记直接失败）；
* 表里的最小/最大值必须能装下 Config 的默认值，枚举默认值必须在选项里；
* 每个 manga-image-translator 路径必须真的能映射回对应字段（表↔compat 一致）。
"""
from __future__ import annotations

from dataclasses import fields

import pytest

from imagesmith.adapters import compat
from imagesmith.config import Config
from imagesmith.params import BY_KEY, NOT_TUNABLE, PARAMS, PATH_TO_KEY


def _nested(path: str, value):
    out = value
    for key in reversed(path.split(".")):
        out = {key: out}
    return out


def _sample(p, default):
    """给每个参数造一个与默认值不同的合法值（用于逐条验证映射）。"""
    if p.kind == "enum":
        for value, _ in p.choices:
            if value != default:
                return value
        raise AssertionError(p.key)
    if p.kind == "bool":
        return not bool(default)
    if p.kind == "string":
        return (default or "") + "x"
    if p.kind == "int":
        cand = int(default) - 2 * (p.step or 1)
        if cand < (p.min if p.min is not None else cand):
            cand = int(default) + 2 * (p.step or 1)
        return max(int(p.min), min(int(p.max), cand))
    cand = float(default) - 2 * float(p.step or 0.1)
    return round(max(float(p.min), min(float(p.max), cand)), 4)


def test_table_covers_every_config_field_exactly_once():
    names = {f.name for f in fields(Config)}
    assert set(BY_KEY) | set(NOT_TUNABLE) == names
    assert not (set(BY_KEY) & set(NOT_TUNABLE)), "字段不能既可调又登记为不可调"
    # 不可调的每个字段都要写理由：空理由等于没登记
    for key, reason in NOT_TUNABLE.items():
        assert isinstance(reason, str) and reason.strip(), key


def test_groups_and_basic_set_are_well_formed():
    """分组与"默认页显示哪几项"也属于声明表：页面不自己挑参数。"""
    from imagesmith.params import GROUPS

    ids = [g[0] for g in GROUPS]
    assert len(ids) == len(set(ids))
    for gid, label, label_en in GROUPS:
        assert gid and label.strip() and label_en.strip()
    assert {p.group for p in PARAMS} == set(ids)
    basic = [p for p in PARAMS if p.basic]
    assert basic, "默认页至少要有一项常用参数"
    assert len(basic) < len(PARAMS), "高级选项里必须真的有东西"
    assert all(p.basic for p in PARAMS if p.key in {b.key for b in basic})


def test_paths_are_unique_and_self_first():
    for p in PARAMS:
        assert p.paths, p.key
        assert p.paths[0] == p.key, f"{p.key} 的第一条路径必须是自己的字段名"
        for path in p.paths:
            assert PATH_TO_KEY[path] == p.key


def test_defaults_fit_declared_range_and_choices():
    cfg = Config()
    for p in PARAMS:
        default = getattr(cfg, p.key)
        if p.kind in ("int", "float"):
            assert p.min is not None and p.max is not None, p.key
            assert p.min <= default <= p.max, (p.key, default, p.min, p.max)
            assert p.step and p.step > 0, p.key
        elif p.kind == "enum":
            values = [v for v, _ in p.choices]
            assert default in values, (p.key, default, values)
        elif p.kind == "bool":
            assert isinstance(default, bool), p.key
        elif p.kind == "string":
            assert isinstance(default, str), p.key
        else:
            raise AssertionError("unknown kind " + p.kind)
        assert p.label.strip(), p.key
        assert p.label_en.strip(), p.key
        # 页面语言可切换：每条提示、每个枚举项都要有英文，否则切到英文会露出中文
        assert p.hint_en.strip() or not p.hint.strip(), p.key
        for value, _ in p.choices:
            assert p.choices_en.get(value, "").strip(), (p.key, value)


@pytest.mark.parametrize("p", PARAMS, ids=lambda p: p.key)
def test_every_declared_path_maps_back(p):
    """表↔compat：声明表里的每条路径都要能解析回同一个字段。"""
    cfg = Config()
    want = _sample(p, getattr(cfg, p.key))
    for path in p.paths:
        overrides = compat.from_mmt_config(_nested(path, want))
        assert overrides.get(p.key) == want, (path, overrides)
        # Config.from_dict 也必须走同一张表（配置文件和请求共用一套键名）
        assert getattr(Config.from_dict(_nested(path, want)), p.key) == want, path


@pytest.mark.parametrize("p", [x for x in PARAMS if x.kind in ("int", "float")],
                         ids=lambda p: p.key)
def test_numeric_out_of_range_is_clamped(p):
    high = compat.from_mmt_config({p.key: 10 ** 9})
    low = compat.from_mmt_config({p.key: -10 ** 9})
    assert high[p.key] == p.max
    assert low[p.key] == p.min


def test_unknown_enum_keeps_server_default():
    cfg = Config()
    overrides = compat.from_mmt_config({"direction": "diagonal", "inpainter": "midjourney"})
    assert "direction" not in overrides
    assert "inpainter" not in overrides
    assert cfg.direction == "auto"


def test_bool_strings_from_yaml_and_env():
    assert compat.from_mmt_config({"translate_sfx": "false"})["translate_onomatopoeia"] is False
    assert compat.from_mmt_config({"stitch_bubbles": "yes"})["stitch_bubbles"] is True
    assert Config.from_dict({"translate_onomatopoeia": "off"}).translate_onomatopoeia is False
