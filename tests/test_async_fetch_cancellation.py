"""A child cancellation wins over strategy halts in an async fetch batch."""

from __future__ import annotations

import asyncio

import pytest

from covjson_msgspec import (
    Coverage,
    FailureStrategy,
    TiledNdArray,
    TileFailure,
    TileSet,
    collect_all,
    fail_fast,
    halt_on_unrecoverable,
    resolve_references_async,
    stop_after,
)


@pytest.mark.parametrize(
    "strategy", [fail_fast, stop_after(1), halt_on_unrecoverable, collect_all]
)
@pytest.mark.parametrize("cancelled_url", ["0", "1"])
def test_assemble_async_propagates_child_cancellation(
    strategy: FailureStrategy[TileFailure], cancelled_url: str
) -> None:
    tiled = TiledNdArray(
        data_type="float",
        axis_names=("x",),
        shape=(2,),
        tile_sets=(TileSet(tile_shape=(1,), url_template="{x}"),),
    )

    async def fetch(url: str) -> bytes:
        if url == cancelled_url:
            raise asyncio.CancelledError

        return b'{"type": "Domain"}'

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(tiled.assemble_async(fetch, strategy=strategy))


def test_resolve_async_does_not_hide_cancellation_behind_domain_failure() -> None:
    coverage = Coverage(domain="bad-domain", ranges={"t": "cancelled-range"})

    async def fetch(url: str) -> bytes:
        if url == "cancelled-range":
            raise asyncio.CancelledError

        return b'{"type": "NdArray"}'

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(resolve_references_async(coverage, fetch, strategy=fail_fast))
