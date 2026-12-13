"""GET /v1/capabilities 与声明表、registry、服务端默认值三者一致。"""
from __future__ import annotations

from imagesmith.config import Config
from imagesmith.params import BY_KEY, MAX_PIXELS, MAX_UPLOAD_BYTES, SCHEMA_VERSION


def _flat(caps):
    out = {}
    for group in caps["groups"]:
        for p in group["params"]:
            assert p["key"] not in out, "参数重复出现在多个分组"
            out[p["key"]] = p
    return out


def test_capabilities_matches_params_table(client):
    caps = client.get("/v1/capabilities").json()
    assert caps["schema_version"] == SCHEMA_VERSION
    got = _flat(caps)
    assert set(got) == set(BY_KEY)
    for key, p in got.items():
        spec = BY_KEY[key]
        assert p["kind"] == spec.kind
        assert p["label"] == spec.label
        assert p["label_en"] == spec.label_en
        assert p["basic"] == spec.basic
        assert p["mmt"] == list(spec.paths[1:])
        if spec.kind == "enum":
            assert [c["value"] for c in p["choices"]] == [v for v, _ in spec.choices]
            assert [c["label_en"] for c in p["choices"]] == [
                spec.choices_en[v] for v, _ in spec.choices
            ]


def test_groups_are_bilingual(client):
    caps = client.get("/v1/capabilities").json()
    for group in caps["groups"]:
        assert group["label"] and group["label_en"]
        assert group["params"], group["id"]
    assert [g["id"] for g in caps["groups"]][0] == "interface"


def test_defaults_are_server_defaults(client):
    """页面默认值 = 服务端默认值：capabilities 必须从运行中的 Config 读。"""
    cfg = Config()
    caps = client.get("/v1/capabilities").json()
    for key, p in _flat(caps).items():
        assert p["default"] == getattr(cfg, key), key


def test_capabilities_matches_registries(client):
    from imagesmith.translators import registry

    caps = client.get("/v1/capabilities").json()
    assert [t["id"] for t in caps["translators"]] == registry.ids()
    # 下拉框的枚举值与可用性清单必须是同一份，否则页面会出现"能选但没实现"
    assert [c["value"] for c in _flat(caps)["translator"]["choices"]] == registry.ids()
    assert [i["id"] for i in caps["inpainters"]] == ["auto", "flat", "aot", "lama", "none"]
    for item in caps["translators"] + caps["inpainters"]:
        assert isinstance(item["available"], bool)
        assert isinstance(item["reason"], str)
        assert item["label_en"] and isinstance(item["reason_en"], str)
        # 不可用时必须给出原因，否则页面只能标灰却说不清为什么
        assert item["available"] or item["reason"]


def test_limits_reported_once(client):
    caps = client.get("/v1/capabilities").json()
    assert caps["limits"] == {"max_upload_bytes": MAX_UPLOAD_BYTES, "max_pixels": MAX_PIXELS}
    assert caps["settings"]["endpoint"] == "/v1/capabilities"


def test_page_defaults_follow_server_config(make_client):
    """服务端默认值改了，capabilities 立刻反映，页面无需改代码。"""
    client = make_client(box_threshold=0.42, detection_limit=1024)
    caps = client.get("/v1/capabilities").json()
    flat = _flat(caps)
    assert flat["box_threshold"]["default"] == 0.42
    assert flat["detection_limit"]["default"] == 1024
    assert flat["box_threshold"]["min"] == 0.0 and flat["box_threshold"]["max"] == 1.0
