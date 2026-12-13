"""兜底翻译链：主源失败就按顺序换下一个。

什么时候算"失败"：
* 抛异常（鉴权失败 / 余额不足 / 网络断开）；
* 返回的列表整批为空或全是空白（百度 54004 余额不足就是这种——HTTP 200 但内容空）。

只有**整批**失败才换源；个别行失败不换（那属于该源的部分能力问题，换源会打乱
与输入的对应关系）。
"""
from __future__ import annotations

import logging

log = logging.getLogger("imagesmith.translate")


class FallbackTranslator:
    """按顺序尝试多个翻译器，第一个给出非空结果的就用它。"""

    def __init__(self, chain: list):
        self._chain = chain
        self.name = "+".join(getattr(t, "name", type(t).__name__) for t in chain)

    def translate(self, texts: list[str], source_lang: str, target_lang: str,
                  context: dict | None = None) -> list[str]:
        for t in self._chain:
            try:
                got = t.translate(texts, source_lang, target_lang, context)
            except Exception as exc:  # noqa: BLE001 - 换下一个源，不中断整页
                log.warning("translator %s failed: %s; trying next", self._name(t), exc)
                continue
            if got and any((x or "").strip() for x in got):
                return got
            log.warning("translator %s returned empty; trying next", self._name(t))
        return ["" for _ in texts]

    def drain_terms(self) -> list:
        """术语收割：取第一个实现了 drain_terms 的源的产出。"""
        for t in self._chain:
            drain = getattr(t, "drain_terms", None)
            if drain:
                try:
                    return drain()
                except Exception:  # noqa: BLE001
                    continue
        return []

    @staticmethod
    def _name(t) -> str:
        return getattr(t, "name", type(t).__name__)
