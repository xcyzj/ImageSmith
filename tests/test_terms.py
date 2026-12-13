# -*- coding: utf-8 -*-
"""TermStore 纯单测：入表/冲突不覆盖/命中刷新/30 页驱逐/容量/注入格式。"""
from imagesmith.core.terms import TermStore


def test_add_and_inject():
    ts = TermStore()
    assert ts.harvest([("차태경", "车太贤")], page_no=1) == 1
    ts.tick(2)
    hits = ts.match(["차태경은 말했다"])
    assert hits == [("차태경", "车太贤")]
    inj = ts.injection(hits)
    assert "차태경 → 车太贤" in inj and "非强制" in inj


def test_match_fuzzy_typo():
    """子串包含 + difflib 包含比（误一字 7/8=0.875 过门槛）；无关词不命中。"""
    ts = TermStore()
    ts.tick(1)
    ts.harvest([("Dunhill", "登喜路")], page_no=1)
    assert ts.match(["담배:Dunhill 블루"]) != []
    assert ts.match(["담배:Dunhil 블루"]) != []
    assert ts.match(["담배:말보로"]) == []


def test_conflict_keeps_existing():
    """已存在不覆盖：模型改判（차태경→车太景）不进表。"""
    ts = TermStore()
    ts.tick(1)
    ts.harvest([("차태경", "车太贤")], page_no=1)
    assert ts.harvest([("차태경", "车太景")], page_no=2) == 0
    ts.tick(2)
    assert ts.match(["차태경"]) == [("차태경", "车太贤")]


def test_match_refreshes_last_and_evicts():
    """命中刷新 last；连续 30 页未命中驱逐。"""
    ts = TermStore()
    ts.tick(1)
    ts.harvest([("차태경", "车太贤")], page_no=1)
    ts.tick(2)
    ts.match(["차태경은 말했다"])                      # last=2
    ts.tick(31)                                        # 31-2=29 ≤ 30 → 保留
    assert len(ts) == 1
    ts.tick(33)                                        # 33-2=31 > 30 → 驱逐
    assert len(ts) == 0


def test_cap_evicts_oldest():
    ts = TermStore(cap=2)
    ts.tick(1)
    ts.harvest([("aaaaaaaa", "第一")], page_no=1)
    ts.harvest([("bbbbbbbb", "第二")], page_no=1)
    ts.harvest([("cccccccc", "第三")], page_no=1)         # 满 2 → 挤最久未命中
    assert len(ts) == 2
    assert ts.match(["aaaaaaaa x"]) == []              # a 被挤
    assert ts.match(["bbbbbbbb x"]) != []


def test_garbage_filtered():
    """单字符/源同译的垃圾不入表。"""
    ts = TermStore()
    assert ts.harvest([("차", "车")], page_no=1) == 0
    assert ts.harvest([("라면", "라면")], page_no=1) == 0
