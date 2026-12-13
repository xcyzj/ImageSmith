"""翻译器熔断器：账号级硬错误不该逐行重试。

踩过的坑（2026-11-18）：百度返回 `54004 余额不足` 时，旧代码把它当"偶发限流"，
每行跑满 3 次退避重试，30 行一页要十几秒，用户只看到"很慢"，完全看不出账号没钱。

判据很明确 —— **响应里带厂商错误码 = 账号级问题**（余额、配额、鉴权、语言方向），
再试一万次也一样；而**网络层异常（超时、连接断）**才是真·偶发，该交给各自的退避重试。

两个翻译器共用这一个类：规则只有一条，实现只该有一处。
"""
from __future__ import annotations

import logging
import time

log = logging.getLogger("imagesmith.translate.breaker")

THRESHOLD = 2          # 连续几次硬错误才停
COOLDOWN = 60.0        # 停多久（秒）后放一个探针


class Breaker:
    def __init__(self, threshold: int = THRESHOLD, cooldown: float = COOLDOWN,
                 tag: str = "translator"):
        self.threshold = threshold
        self.cooldown = cooldown
        self.tag = tag
        self.reason = ""          # 最近一次硬错误原因，即便还没熔断也记着
        self._fails = 0
        self._until = 0.0

    def allow(self) -> bool:
        if not self._until:
            return True
        if time.monotonic() >= self._until:      # 冷却结束，放行探针
            log.info("%s breaker reset after %.0fs cooldown", self.tag, self.cooldown)
            self._until = 0.0
            self._fails = 0
            return True
        return False

    def fail(self, reason: str) -> bool:
        """记一次硬错误；返回是否**本次**刚刚熔断（便于只打一条日志）。"""
        self._fails += 1
        self.reason = reason
        if self._fails >= self.threshold and not self._until:
            self._until = time.monotonic() + self.cooldown
            log.error("%s disabled for %.0fs: %s — further pages keep the original text",
                      self.tag, self.cooldown, reason)
            return True
        return False

    def ok(self) -> None:
        self._fails = 0
