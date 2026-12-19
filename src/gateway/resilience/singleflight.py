from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field


@dataclass
class _InFlightFlight[T]:
    future: asyncio.Future[T]
    subscribers: int = 1


class SingleflightGroup[T]:
    """Coalesces concurrent identical cache misses onto a single in-flight upstream call.

    Prevents thundering-herd cost blowouts when K clients send the same uncached prompt
    simultaneously: 1 leader executes `fn()`, and K-1 followers await the shared result.
    """

    def __init__(self) -> None:
        self._flights: dict[str, _InFlightFlight[T]] = {}
        self._lock = asyncio.Lock()

    async def do(
        self,
        key: str,
        fn: Callable[[], Awaitable[T]],
    ) -> tuple[T, bool]:
        """Execute `fn` once per active `key`, returning `(result, was_coalesced)`."""
        is_leader = False
        async with self._lock:
            flight = self._flights.get(key)
            if flight is None:
                loop = asyncio.get_running_loop()
                flight = _InFlightFlight(future=loop.create_future())
                self._flights[key] = flight
                is_leader = True
            else:
                flight.subscribers += 1

        if not is_leader:
            result = await asyncio.shield(flight.future)
            return result, True

        try:
            result = await fn()
            if not flight.future.done():
                flight.future.set_result(result)
            return result, False
        except BaseException as exc:
            if not flight.future.done():
                flight.future.set_exception(exc)
            raise
        finally:
            async with self._lock:
                if self._flights.get(key) is flight:
                    del self._flights[key]


@dataclass
class StreamFlight:
    chunks: list[str] = field(default_factory=list)
    waiters: list[asyncio.Queue[str | Exception | None]] = field(default_factory=list)
    done: bool = False
    error: Exception | None = None
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


class StreamingSingleflightGroup:
    """Broadcasts SSE chunks from 1 leader stream to any concurrent follower streams."""

    def __init__(self) -> None:
        self._flights: dict[str, StreamFlight] = {}
        self._lock = asyncio.Lock()

    async def acquire(self, key: str) -> tuple[StreamFlight, bool, asyncio.Queue[str | Exception | None] | None]:
        """Acquire or join an active stream flight.

        Returns `(flight, is_leader, follower_queue)`.
        """
        async with self._lock:
            flight = self._flights.get(key)
            if flight is None:
                flight = StreamFlight()
                self._flights[key] = flight
                return flight, True, None

            q: asyncio.Queue[str | Exception | None] = asyncio.Queue()
            async with flight.lock:
                for ch in flight.chunks:
                    q.put_nowait(ch)
                if flight.done:
                    q.put_nowait(flight.error if flight.error is not None else None)
                else:
                    flight.waiters.append(q)
            return flight, False, q

    async def publish_chunk(self, flight: StreamFlight, chunk: str) -> None:
        async with flight.lock:
            flight.chunks.append(chunk)
            for q in flight.waiters:
                await q.put(chunk)

    async def finish(
        self, key: str, flight: StreamFlight, error: Exception | None = None
    ) -> None:
        async with flight.lock:
            flight.done = True
            flight.error = error
            sentinel: Exception | None = error
            for q in flight.waiters:
                await q.put(sentinel)
        async with self._lock:
            if self._flights.get(key) is flight:
                del self._flights[key]
