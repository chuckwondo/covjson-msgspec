"""Regression for cancellation behind a halting tile failure."""

from __future__ import annotations

import asyncio

import covjson_msgspec as cj


def test_assemble_async_propagates_cancellation_after_halting_failure() -> None:
    tiled = cj.TiledNdArray(
        data_type="float",
        axis_names=("x",),
        shape=(2,),
        tile_sets=(cj.TileSet(tile_shape=(1,), url_template="{x}"),),
    )

    async def fetch(url: str) -> bytes:
        if url == "0":
            return b'{"type": "Domain"}'

        raise asyncio.CancelledError

    error = None

    try:
        asyncio.run(tiled.assemble_async(fetch, strategy=cj.fail_fast))
    except (asyncio.CancelledError, cj.FetchError) as exc:
        error = exc

    assert isinstance(error, asyncio.CancelledError)
