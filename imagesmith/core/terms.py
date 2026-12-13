"""流式术语表：LLM 翻译档的跨页一致性层（2026-11-21 设计，用户拍板）。

数据流：
- 翻译响应里模型自报术语（`TERMS|源词|译词` 行）→ harvest 入表
- 下一页 OCR 行进来 → 模糊匹配命中的条目经 ctx["terms"] 注入翻译请求，
  措辞「仅供判断，非强制」——**模型自行取舍**，术语表不是命令
- 连续 30 页未命中 → 驱逐；容量 64 满 → 挤最久未命中；重启清零（内存态）
- 已存在的术语不覆盖（一致性优先于单次正确性），冲突记日志——正常路径下
  模型已收到参考对不会改判，冲突只在 OCR 误读漏匹配的边缘出现

match 的输入是**全区行的源文**（含 sfx/arttext 区）——名字喊在拟声词位置
也该命中。驱逐的 last 语义 = 最后一次模糊匹配命中的页（模型未采用也算
使用——词还活跃）。

实验依据（2026-11-21）：aliyun 同输入 ×3 三个输出（Cha tae-kyung/Cha
tae-kyung 变体/车太贤）= 端点非确定坐实；Context 字段对术语强制无效
（指定从不自发的译名，输出不遵从）；源文括注不可靠——**MT API 无术语
强制通道**，本表的价值在 LLM 档的 prompt 注入（确定有效）+ 记录供人工。
"""
from __future__ import annotations

import logging
from difflib import SequenceMatcher

log = logging.getLogger("imagesmith.terms")

EVICT_PAGES = 30     # 连续 30 页未命中 → 驱逐（用户 2026-11-21 定）
CAP = 64             # 容量上限：满员挤最久未命中
CONTAIN_RATIO = 0.8  # difflib 包含比门槛（吃 OCR 单字符误读）


class TermStore:
    def __init__(self, cap: int = CAP, evict_pages: int = EVICT_PAGES):
        self._entries: dict[str, dict] = {}   # src -> {"dst", "hits", "last"}
        self._cap = max(1, int(cap))
        self._evict = max(1, int(evict_pages))
        self._page = 0

    # ---------------------------------------------------------------- 页
    def tick(self, page_no: int) -> None:
        """页推进：单调递增 + 驱逐连续 evict_pages 页未命中的条目。"""
        self._page = max(self._page, int(page_no))
        stale = [k for k, v in self._entries.items()
                 if self._page - v["last"] > self._evict]
        for k in stale:
            del self._entries[k]
            log.info("terms: 驱逐 %s（%d 页未命中）", k, self._evict)

    # ---------------------------------------------------------------- 匹配
    @staticmethod
    def _contains(term: str, text: str) -> bool:
        """术语命中：原样子串，或 difflib 包含比 ≥ CONTAIN_RATIO（容 OCR 误读）。"""
        if term in text:
            return True
        n = len(term)
        if n < 2 or len(text) < n:
            return False
        sm = SequenceMatcher(None, term, text, autojunk=False)
        length = sm.find_longest_match(0, len(term), 0, len(text)).size
        return length / n >= CONTAIN_RATIO

    def match(self, texts: list[str]) -> list[tuple[str, str]]:
        """全区行的源文 → 命中的 (源词, 译词) 列表；命中即刷新 last。"""
        hits: list[tuple[str, str]] = []
        for src, ent in self._entries.items():
            if any(self._contains(src, t) for t in texts if t):
                hits.append((src, ent["dst"]))
                ent["last"] = self._page
        return hits

    # ---------------------------------------------------------------- 入表
    def harvest(self, pairs, page_no: int | None = None) -> int:
        """TERMS| 对入表；已存在不覆盖。返回新增条数。"""
        page = self._page if page_no is None else int(page_no)
        added = 0
        for src, dst in pairs or []:
            src, dst = (src or "").strip(), (dst or "").strip()
            if len(src) < 2 or len(dst) < 2 or src == dst:
                continue
            ent = self._entries.get(src)
            if ent is None:
                if len(self._entries) >= self._cap:
                    oldest = min(self._entries, key=lambda k: self._entries[k]["last"])
                    log.info("terms: 表满（%d），挤出最久未命中 %s", self._cap, oldest)
                    del self._entries[oldest]
                self._entries[src] = {"dst": dst, "hits": 1, "last": page}
                added += 1
                log.info("terms: 新增 %s→%s", src, dst)
            elif ent["dst"] != dst:
                log.info("terms: 冲突 %s 已有 %s，模型报 %s——保留原值（一致性优先）",
                         src, ent["dst"], dst)
        return added

    # ---------------------------------------------------------------- 注入
    def injection(self, hits: list[tuple[str, str]]) -> str:
        """命中的条目 → prompt 附块；空命中返回空串（不发）。"""
        if not hits:
            return ""
        rows = "\n".join(f"- {s} → {d}" for s, d in hits)
        return f"术语参考（仅供判断，非强制，保持全文一致）：\n{rows}"

    def __len__(self) -> int:
        return len(self._entries)
