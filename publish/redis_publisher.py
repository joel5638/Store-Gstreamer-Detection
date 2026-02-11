"""
Publish tracking metadata to Redis so cross-telemetry algorithms can consume it.

Aligns with the in-store plan: "all algorithms publish locations for all other
algorithms to consume" for higher accuracy via data fusion.
"""

from typing import Optional
from metadata.schema import TrackingMetadata, to_redis_message


class RedisPublisher:
    """Publish TrackingMetadata to Redis. Stub if redis not configured."""

    def __init__(self, redis_url: Optional[str] = None, channel: str = "video:tracking"):
        self.redis_url = redis_url
        self.channel = channel
        self._client = None
        if redis_url:
            try:
                import redis
                self._client = redis.from_url(redis_url)
            except Exception:
                self._client = None

    def publish(self, meta: TrackingMetadata) -> bool:
        msg = to_redis_message(meta)
        if self._client is not None:
            try:
                self._client.publish(self.channel, msg)
                return True
            except Exception:
                return False
        return False

    def publish_batch(self, metas: list[TrackingMetadata]) -> int:
        return sum(1 for m in metas if self.publish(m))
