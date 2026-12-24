"""单页 UI：浏览器拿 HTML，脚本拿 JSON，缺静态文件时不至于 500。"""
from __future__ import annotations

from pathlib import Path


def test_root_json_for_clients(client):
    """明确的 `Accept: application/json` 才拿 JSON——连接性检查的后路。"""
    r = client.get("/", headers={"accept": "application/json"})
    assert r.status_code == 200
    assert r.json()["ok"] is True
    assert r.json()["ui"] == "/ui"


def test_root_html_for_browser(client):
    r = client.get("/", headers={"accept": "text/html,application/xhtml+xml"})
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/html")
    body = r.text
    assert "ImageSmith" in body
    # 页面必须直连我们自己的流式端点，否则批量翻译无从谈起
    assert "/web/translate/stream" in body


def test_root_default_is_html_with_mmt_valid_translators(client):
    """ComicRead 用 GM_xmlhttpRequest（Accept `*/*`）GET 根路径，再用正则抠
    `validTranslators: [...]` 填「翻译服务」下拉。默认必须是 HTML 且带这段。"""
    r = client.get("/", headers={"accept": "*/*"})
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/html")
    body = r.text
    marker = "validTranslators: "
    assert marker in body
    # 正则要求数组后面紧跟逗号，这里按 ComicRead 的取法解析一遍
    import json as _json
    import re as _re

    raw = _re.search(r"(?<=validTranslators: )\[.+?\](?=,)", body).group(0)
    names = _json.loads(raw)
    assert "none" in names
    # 没配密钥的厂商不能出现在列表里（否则 ComicRead 选了就 400）
    assert "deepseek" not in names


def test_valid_translators_follow_availability(client, monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "k")
    monkeypatch.setenv("IMAGESMITH_DEEPSEEK_VISION_MODEL", "deepseek-flash")
    body = client.get("/", headers={"accept": "*/*"}).text
    import json as _json
    import re as _re

    names = _json.loads(_re.search(r"(?<=validTranslators: )\[.+?\](?=,)", body).group(0))
    assert "deepseek" in names and "deepseek-vision" in names

    monkeypatch.delenv("IMAGESMITH_DEEPSEEK_VISION_MODEL")
    body = client.get("/", headers={"accept": "*/*"}).text
    names = _json.loads(_re.search(r"(?<=validTranslators: )\[.+?\](?=,)", body).group(0))
    assert "deepseek" in names and "deepseek-vision" not in names


def test_ui_alias_always_html(client):
    r = client.get("/ui")
    assert r.status_code == 200
    assert "翻译队列" in r.text


def test_ui_renders_from_capabilities(client):
    """控件必须由声明表生成：页面里不再写死任何选项/默认值/manga-image-translator 键名，
    否则服务端改默认值、加翻译器时页面又会漂。"""
    body = client.get("/ui").text
    assert "/v1/capabilities" in body
    assert "fetch(CAPS_URL" in body
    assert "<option" not in body
    assert 'id="detectionLimit"' not in body
    # 只存改动项 + 重置按钮：页面默认值永远等于服务端默认值
    assert "imagesmith.ui.diff" in body
    assert "重置参数" in body
    assert "function buildConfig()" in body


def test_ui_has_settings_popover_and_language_switch(client):
    """默认页只显示常用参数；整组参数在右上角「设置 → 高级选项」里，
    语言按钮就在设置旁边。"""
    body = client.get("/ui").text
    assert 'id="gearBtn"' in body and 'id="pop"' in body
    assert 'id="advToggle"' in body
    assert 'id="visionToggle"' in body and 'id="visionRow"' in body
    assert 'id="langBtn"' in body
    # 两种界面语言都在页面里，切换不依赖服务端
    assert "高级选项" in body and "Advanced options" in body
    # 默认页 = 常用参数（basic 标记来自 capabilities），不是全部分组
    assert "p.basic" in body
    # 视觉：纯文本档默认关，勾选才下发 vision:true；-vision 档由服务端锁定
    assert "imagesmith.ui.visionon" in body
    assert "vision_forced" in body
    # 不可用的翻译器/擦字器直接不渲染（以前是置灰 + "（不可用）"）
    assert "!cap.available && c.value !== v" in body
    assert "t('unavailable')" not in body


def test_capabilities_available(client):
    r = client.get("/v1/capabilities")
    assert r.status_code == 200
    body = r.json()
    assert body["schema_version"] >= 1
    assert body["groups"] and body["translators"] and body["inpainters"]


def test_missing_static_falls_back_to_json(make_client, monkeypatch):
    from imagesmith.adapters.http import app as appmod

    monkeypatch.setattr(appmod, "_WEB_INDEX", Path("/nonexistent/index.html"))
    r = make_client().get("/", headers={"accept": "text/html"})
    assert r.status_code == 200
    assert r.json()["ok"] is True
