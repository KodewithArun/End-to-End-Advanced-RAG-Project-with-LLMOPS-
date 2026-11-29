from __future__ import annotations

import os
import time
import uuid
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional
from multi_doc_chat.logger import GLOBAL_LOGGER as log
from multi_doc_chat.utils.config_loader import load_config


@dataclass
class RateLimitResult:
    allowed: bool
    limit: int
    remaining: int
    reset_seconds: int
    identifier: str


class SlidingWindowRateLimiter:
    """
    Sliding-window rate limiter utilizing Redis sorted sets (ZADD/ZREMRANGEBYSCORE)
    with a fail-safe in-memory fallback when Redis is offline.
    """

    def __init__(
        self,
        redis_client=None,
        redis_url: Optional[str] = None,
        default_limit: int = 60,
        window_seconds: int = 60,
        enabled: bool = True,
    ):
        self.default_limit = default_limit
        self.window_seconds = window_seconds
        self.enabled = enabled
        self.redis_client = redis_client
        self._in_memory_records: Dict[str, List[float]] = defaultdict(list)

        if self.redis_client is None and self.enabled:
            self._init_redis(redis_url)

    @classmethod
    def from_config(cls) -> "SlidingWindowRateLimiter":
        """Factory method to load configuration from config.yaml or environment."""
        try:
            cfg = load_config().get("rate_limiting", {})
            enabled = os.getenv("RATE_LIMIT_ENABLED", str(cfg.get("enabled", True))).lower() in ("true", "1", "yes")
            limit = int(os.getenv("RATE_LIMIT_DEFAULT", cfg.get("default_limit", 60)))
            window = int(os.getenv("RATE_LIMIT_WINDOW_SECONDS", cfg.get("window_seconds", 60)))
            redis_cfg = load_config().get("distributed_cache", {})
            redis_url = os.getenv("REDIS_URL") or redis_cfg.get("redis_url")
            return cls(
                redis_url=redis_url,
                default_limit=limit,
                window_seconds=window,
                enabled=enabled,
            )
        except Exception as e:
            log.warning("Could not load rate_limiting config; using defaults", error=str(e))
            return cls()

    def _init_redis(self, redis_url: Optional[str] = None) -> None:
        """Attempt connection to Redis."""
        target_url = redis_url or os.getenv("REDIS_URL") or "redis://127.0.0.1:6379/0"
        try:
            import redis
            client = redis.from_url(target_url, socket_timeout=1.0, decode_responses=True)
            client.ping()
            self.redis_client = client
            log.info("SlidingWindowRateLimiter connected to Redis", url=target_url)
        except Exception as e:
            log.info("Redis unavailable; SlidingWindowRateLimiter falling back to in-memory mode", reason=str(e))
            self.redis_client = None

    def is_rate_limited(
        self,
        identifier: str,
        limit: Optional[int] = None,
        window_seconds: Optional[int] = None,
    ) -> RateLimitResult:
        """
        Evaluate if a given identifier (client IP, session ID, or API key) has exceeded its rate limit.
        """
        if not self.enabled:
            return RateLimitResult(
                allowed=True,
                limit=limit or self.default_limit,
                remaining=limit or self.default_limit,
                reset_seconds=0,
                identifier=identifier,
            )

        lim = limit or self.default_limit
        win = window_seconds or self.window_seconds
        now = time.time()
        window_start = now - win

        # 1. Redis Sliding Window Implementation
        if self.redis_client is not None:
            redis_key = f"rag:ratelimit:{identifier}"
            try:
                pipeline = self.redis_client.pipeline(transaction=True)
                # Remove items older than window
                pipeline.zremrangebyscore(redis_key, 0, window_start)
                # Count current items in window
                pipeline.zcard(redis_key)
                res = pipeline.execute()
                current_count = res[1]

                if current_count >= lim:
                    # Over rate limit
                    return RateLimitResult(
                        allowed=False,
                        limit=lim,
                        remaining=0,
                        reset_seconds=int(win),
                        identifier=identifier,
                    )

                # Under rate limit -> add current request timestamp and extend TTL
                pipeline = self.redis_client.pipeline(transaction=True)
                pipeline.zadd(redis_key, {f"{now}-{uuid.uuid4().hex[:6]}": now})
                pipeline.expire(redis_key, win + 10)
                pipeline.execute()

                remaining = max(0, lim - (current_count + 1))
                return RateLimitResult(
                    allowed=True,
                    limit=lim,
                    remaining=remaining,
                    reset_seconds=int(win),
                    identifier=identifier,
                )
            except Exception as e:
                log.debug("Redis rate limiter notice, switching to in-memory fallback", error=str(e))

        # 2. In-memory fallback
        history = self._in_memory_records[identifier]
        # Prune expired timestamps
        history = [ts for ts in history if ts > window_start]
        self._in_memory_records[identifier] = history

        if len(history) >= lim:
            reset_secs = int(max(1.0, win - (now - history[0]))) if history else win
            return RateLimitResult(
                allowed=False,
                limit=lim,
                remaining=0,
                reset_seconds=reset_secs,
                identifier=identifier,
            )

        history.append(now)
        remaining = max(0, lim - len(history))
        return RateLimitResult(
            allowed=True,
            limit=lim,
            remaining=remaining,
            reset_seconds=int(win),
            identifier=identifier,
        )

    def reset(self, identifier: Optional[str] = None) -> None:
        """Reset rate limit history for a specific identifier or all."""
        if identifier:
            self._in_memory_records.pop(identifier, None)
            if self.redis_client is not None:
                try:
                    self.redis_client.delete(f"rag:ratelimit:{identifier}")
                except Exception:
                    pass
        else:
            self._in_memory_records.clear()
            if self.redis_client is not None:
                try:
                    keys = self.redis_client.keys("rag:ratelimit:*")
                    if keys:
                        self.redis_client.delete(*keys)
                except Exception:
                    pass
