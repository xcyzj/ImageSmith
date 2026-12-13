"""调试抓包端点：路径穿越必须 404，正常名字要能取到文件。"""
from __future__ import annotations

import json

import pytest

from conftest import make_png


def test_debug_traversal_blocked(make_client):
    c = make_client(debug_endpoints=True)
    for name in ["..%2fconfig", "..", "a/b", ".hidden", "x" * 200]:
        assert c.get(f"/debug/in/{name}").status_code == 404
        assert c.get(f"/debug/out/{name}").status_code == 404
        assert c.get(f"/debug/meta/{name}").status_code == 404


def test_debug_reads_whitelisted_file(make_client, tmp_path):
    (tmp_path / "x_out.png").write_bytes(make_png())
    (tmp_path / "x.json").write_text(json.dumps({"regions": []}), encoding="utf-8")
    c = make_client(debug_dir=str(tmp_path), debug_endpoints=True)
    r = c.get("/debug/out/x")
    assert r.status_code == 200
    assert r.headers["content-type"] == "image/png"
    assert c.get("/debug/meta/x").json() == {"regions": []}


def test_debug_missing_is_404(client, make_client, tmp_path):
    (tmp_path / "y.json").write_text("{}", encoding="utf-8")
    c = make_client(debug_dir=str(tmp_path), debug_endpoints=True)
    assert c.get("/debug/out/nope").status_code == 404
