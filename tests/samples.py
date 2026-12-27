"""Samples that the core tests use, some of them shared with other tests.

The ``tests`` directory is on ``pythonpath`` (see ``[tool.pytest.ini_options]``
in ``pyproject.toml``), so test modules import these as
``from samples import ...`` without a ``tests`` package.
"""

from collections.abc import Mapping
from typing import NamedTuple

from covjson_msgspec import (
    CovJSONDecodeError,
    CovJSONError,
    CovJSONValidationError,
    NotConvertibleError,
    TiledNdArray,
    TileSet,
    ValueOverflowError,
)
from covjson_msgspec.findings import DomainMissingAxis


class LayableTiling(NamedTuple):
    """A tiling that `assemble` lays out, with what each consumer makes of it."""

    arr: TiledNdArray
    # Every code that `validate` reports, in order.
    codes: tuple[str, ...]
    # Each tile's values, in the order of the ordinal in its URL.
    tiles: tuple[tuple[float, ...], ...]
    # The assembled array's values.
    values: tuple[float, ...]


def _tiling(
    axis_names: tuple[str, ...],
    shape: tuple[int, ...],
    tile_shape: tuple[int | None, ...],
    url_template: str,
) -> TiledNdArray:
    """A float array with one tile set. The tables below call it at import time."""
    return TiledNdArray(
        data_type="float",
        axis_names=axis_names,
        shape=shape,
        tile_sets=(TileSet(tile_shape=tile_shape, url_template=url_template),),
    )


# Tilings that `assemble` refuses, each with the code that `validate` reports for
# it. `validate` and `assemble` read the same rules from `_tiling`, and a test of
# each runs over this table, so the two cannot disagree about a row.
#
# `tiled-ndarray.tile-shape-too-large` is deliberately absent: `assemble` does not
# refuse it, it caps the last tile to the cells the axis has left, so it is a
# validate()-only rule with no assembly counterpart to agree with.
UNLAYABLE_TILINGS: Mapping[str, tuple[TiledNdArray, str]] = {
    "shape-rank": (
        _tiling(("x", "y"), (2,), (1,), "{x}.covjson"),
        "tiled-ndarray.shape-rank",
    ),
    "tile-shape-not-positive": (
        _tiling(("x",), (2,), (0,), "{x}.covjson"),
        "tiled-ndarray.tile-shape-not-positive",
    ),
    "url-template-unknown-variable": (
        _tiling(("x",), (2,), (1,), "{z}.covjson"),
        "tiled-ndarray.url-template-unknown-variable",
    ),
    # A non-positive extent on a subdivided axis lays out no tiles, so only an
    # up-front template check reaches the two rows with one (#221).
    "unknown-variable-zero-extent": (
        _tiling(("x",), (0,), (1,), "{z}.covjson"),
        "tiled-ndarray.url-template-unknown-variable",
    ),
    "unknown-variable-negative-extent": (
        _tiling(("x",), (-1,), (1,), "{z}.covjson"),
        "tiled-ndarray.url-template-unknown-variable",
    ),
    # Not one of the shared rules: `assemble` refuses this through the
    # distinct-URL check, which is deliberately its own. The two are
    # incomparable, so this row belongs here only because the variable-less axis
    # carries two tiles and they collide. When it carries one they do not: see
    # "single-tile-axis" in `LAYABLE_TILINGS`.
    "url-template-missing-variable": (
        _tiling(("t", "x"), (2, 2), (1, None), "tile.covjson"),
        "tiled-ndarray.url-template-missing-variable",
    ),
    "duplicate-subdivided-axis": (
        _tiling(("x", "x"), (2, 2), (1, 1), "{x}.covjson"),
        "tiled-ndarray.duplicate-subdivided-axis",
    ),
}

# Tilings that `assemble` lays out although each resembles one it refuses. Every
# template expands to ``{ordinal}.covjson``.
LAYABLE_TILINGS: Mapping[str, LayableTiling] = {
    # The direction the distinct-URL check cannot cover. ``x`` is subdivided, so
    # spec 6.3 requires a template variable for it, but one cell at tile size 1
    # is one tile, so its ordinal never varies and no two URLs collide. The two
    # consumers answer different questions here and both answer correctly:
    # `validate` judges conformance and reports the MUST, while `assemble` judges
    # whether a tiling lays out, and this one lays out to the right array.
    "single-tile-axis": LayableTiling(
        arr=_tiling(("t", "x"), (2, 1), (1, 1), "{t}.covjson"),
        codes=("tiled-ndarray.url-template-missing-variable",),
        tiles=((10.0,), (20.0,)),
        values=(10.0, 20.0),
    ),
    # Both `x` axes are subdivided, but each into a single tile, so spec 6.3's
    # per-axis variable value is 0 for both and one `{x}` satisfies it. This is
    # the case that makes the rule about ordinals rather than about a repeated
    # name.
    "each-axis-one-tile": LayableTiling(
        arr=_tiling(("x", "x"), (1, 1), (1, 1), "{x}.covjson"),
        codes=(),
        tiles=((7.0,),),
        values=(7.0,),
    ),
    # Axis 1 spans whole, so it contributes no variable at all and `{x}` carries
    # axis 0's ordinal alone: a repeated name is unsatisfiable only once two or
    # more of its axes are subdivided.
    "only-one-subdivided": LayableTiling(
        arr=_tiling(("x", "x"), (2, 2), (1, None), "{x}.covjson"),
        codes=(),
        tiles=((1.0, 2.0), (3.0, 4.0)),
        values=(1.0, 2.0, 3.0, 4.0),
    ),
}

# One instance of each exception class that 0.1.0 ships (ADR-0025).
# `test_noncore_errors.py` has the rest, and checks that the two cover every class.
# `scripts/strip_to_core.py check` compares these classes with its keep-list.
CORE_ERRORS: tuple[CovJSONError, ...] = (
    CovJSONError("m"),
    CovJSONValidationError(
        (DomainMissingAxis(at="/axes/y", domain_type="Grid", axis="y"),)
    ),
    CovJSONDecodeError("m", code=CovJSONDecodeError.Code.SCHEMA_MISMATCH),
    NotConvertibleError("m", code=NotConvertibleError.Code.UNREPRESENTABLE_VALUE),
    ValueOverflowError(index=1, value=2**1024, target="float"),
)
