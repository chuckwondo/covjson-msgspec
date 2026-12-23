"""Tile assembly: fetch a tiled array's tiles and stitch them into one array.

A `TiledNdArray` describes values that are split across external tile documents.
[`TiledNdArray.assemble`][covjson_msgspec.TiledNdArray.assemble] and
[`TiledNdArray.assemble_async`][covjson_msgspec.TiledNdArray.assemble_async]
delegate to the functions of the same names here. The methods document the
behavior and set the defaults of their options.

Fetching is injected: the caller supplies the fetcher, so this module does not
perform any I/O of its own.

Spec: [TiledNdArray objects](https://github.com/covjson/specification/blob/master/spec.md#63-tiledndarray-objects).
"""

from __future__ import annotations

import itertools
import math
import re
from collections.abc import Collection, Iterator, Mapping, Sequence
from typing import Final, Literal

import msgspec

from covjson_msgspec._best_effort import (
    FailureKind,
    FailureStrategy,
    FetchFailure,
    collect,
    collect_async,
    failure_message,
)
from covjson_msgspec._fetch import (
    AsyncFetch,
    Fetch,
    fetch_and_decode,
    fetch_and_decode_async,
)
from covjson_msgspec._ndindex import ravel_index, strides
from covjson_msgspec._tiling import (
    TEMPLATE_VARIABLE_RE,
    duplicate_subdivided_axes,
    non_positive_tile_sizes,
    variables_not_subdivided,
)
from covjson_msgspec.errors import ReferencedDocumentError
from covjson_msgspec.range import NdArray, TiledNdArray, TileSet

# A fetched tile is a standalone NdArray document (the CoverageJSON root union
# decodes one on its own). The decoder is built once and reused.
_TILE_DECODER: Final[msgspec.json.Decoder[NdArray]] = msgspec.json.Decoder(NdArray)


class TileFailure(FetchFailure, frozen=True, kw_only=True):
    """A tile that failed to fetch or decode during best-effort assembly.

    Extends `FetchFailure` (the URL, [`FailureKind`][covjson_msgspec.FailureKind], and
    message) with ``offsets``, the tile's start index along *each* axis of the full
    array (one entry per axis, ``0`` on axes the tile set does not subdivide). Collected
    by [`assemble`][covjson_msgspec.TiledNdArray.assemble] when a best-effort strategy
    tolerates the failure. See `AssembleReport`.

    Examples
    --------
    A tile of a ``(t, y, x)`` array whose tile set subdivides only ``t``: the URL
    names that one axis, while ``offsets`` gives the start on all three.

    >>> from covjson_msgspec import FailureKind
    >>> failure = TileFailure(
    ...     url="tiles/2.covjson",
    ...     offsets=(2, 0, 0),
    ...     kind=FailureKind.TRANSIENT,
    ...     message="timed out",
    ... )
    >>> failure.offsets
    (2, 0, 0)
    >>> str(failure)
    'transient fetching tiles/2.covjson: timed out'
    """

    offsets: tuple[int, ...]


class AssembleReport(msgspec.Struct, frozen=True):
    """A tiled assembly's array plus any tiles a best-effort strategy tolerated.

    Returned by [`assemble`][covjson_msgspec.TiledNdArray.assemble] and
    [`assemble_async`][covjson_msgspec.TiledNdArray.assemble_async].  ``array`` holds
    every tile that loaded, with ``None`` at positions whose tile failed under a
    collecting strategy (a still-valid `NdArray`). ``failures`` reports those failed
    tiles. Under the default [`fail_fast`][covjson_msgspec.fail_fast] strategy
    ``failures`` is empty: the first failed tile raises a
    [`FetchError`][covjson_msgspec.FetchError] instead of being collected.

    Attributes
    ----------
    array
        The assembled array, with ``None`` holes where tiles failed to load.
    failures
        The tiles that failed, one `TileFailure` each (empty under `fail_fast`).
    """

    array: NdArray
    failures: tuple[TileFailure, ...]


def assemble(
    arr: TiledNdArray,
    fetch: Fetch,
    tileset: int | None,
    *,
    strategy: FailureStrategy[TileFailure],
) -> AssembleReport:
    """Fetch and stitch ``arr``'s tiles, as `TiledNdArray.assemble` documents."""
    # Three phases: (1) lay out each tile's URL and offset, (2) fetch, decode,
    # and check every tile through the strategy, (3) place the tiles into the
    # full array. The async variant reuses phases 1 and 3.
    tile_set = _select_tile_set(arr, tileset)
    layout = _tile_layout(arr.shape, arr.axis_names, tile_set)

    def fetch_one(
        item: tuple[str, Sequence[int]],
    ) -> tuple[Sequence[int], NdArray]:
        url, offsets = item
        tile = fetch_and_decode(fetch, url, _TILE_DECODER)
        _check_tile(arr, tile_set, url, offsets, tile)

        return offsets, tile

    payloads, failures = collect(layout, fetch_one, _tile_failure, strategy)
    array = _assemble_tiles(arr.data_type, arr.axis_names, arr.shape, payloads)

    return AssembleReport(array=array, failures=tuple(failures))


async def assemble_async(
    arr: TiledNdArray,
    fetch: AsyncFetch,
    tileset: int | None,
    *,
    strategy: FailureStrategy[TileFailure],
) -> AssembleReport:
    """Fetch tiles concurrently, as `TiledNdArray.assemble_async` documents."""
    tile_set = _select_tile_set(arr, tileset)
    layout = _tile_layout(arr.shape, arr.axis_names, tile_set)

    async def fetch_one(
        item: tuple[str, Sequence[int]],
    ) -> tuple[Sequence[int], NdArray]:
        url, offsets = item
        tile = await fetch_and_decode_async(fetch, url, _TILE_DECODER)
        _check_tile(arr, tile_set, url, offsets, tile)

        return offsets, tile

    payloads, failures = await collect_async(layout, fetch_one, _tile_failure, strategy)
    array = _assemble_tiles(arr.data_type, arr.axis_names, arr.shape, payloads)

    return AssembleReport(array=array, failures=tuple(failures))


def tile_count(array_shape: Sequence[int], tile_shape: Sequence[int | None]) -> int:
    """Return how many tiles a tile set partitions an array into.

    The product over the subdivided axes of how many tiles each is divided into
    (integer ``ceil(size / tile_size)``). An axis with a ``None`` tile size is
    whole and contributes a single tile. This is the number of fetches
    [`assemble`][covjson_msgspec.TiledNdArray.assemble] performs for a tile set, so
    `TiledNdArray` selects the tile set with the fewest by default.

    Parameters
    ----------
    array_shape
        The full array shape.
    tile_shape
        A tile set's ``tile_shape`` (per-axis tile size, ``None`` where whole),
        rank-matched to ``array_shape``.

    Returns
    -------
    int
        The total number of tiles.

    Examples
    --------
    >>> tile_count((2, 5, 10), (1, None, None))
    2
    >>> tile_count((2, 5, 10), (None, 2, 3))
    12
    >>> tile_count((2, 5, 10), (None, None, None))
    1

    The division is exact, so an extent too large for a float to distinguish
    still counts correctly:

    >>> tile_count((10**18 + 1,), (10**18,))
    2
    """
    # -(-size // tile) is exact integer ceil-division. `math.ceil(size / tile)`
    # would divide in floating point first, collapsing the example above to one
    # tile. A None axis is whole and contributes a single tile.
    return math.prod(
        -(-size // tile) if tile is not None else 1
        for size, tile in zip(array_shape, tile_shape, strict=True)
    )


def _select_tile_set(arr: TiledNdArray, tileset: int | None) -> TileSet:
    """Choose the tile set to assemble: the explicit index, else the fewest tiles.

    Shared by `assemble` and `assemble_async`. With ``tileset=None`` the tile
    set partitioning the array into the fewest tiles is chosen (the fewest
    fetches), the first one winning a tie. Otherwise the tile set at that
    index is returned, indexing as a Python sequence does (a negative index
    counts from the end).

    Parameters
    ----------
    arr
        The tiled array whose tile sets are chosen from.
    tileset
        The index of the tile set to use, negative counting from the end, or
        ``None`` to pick the fewest-tile one.

    Returns
    -------
    TileSet
        The selected tile set.

    Raises
    ------
    IndexError
        If ``tileset`` is out of range (``-len(tile_sets)`` through
        ``len(tile_sets) - 1``).
    ValueError
        If ``tileset`` is ``None`` and any tile set has a non-positive
        ``tileShape`` entry, leaving it no tile count to be compared by.

    Examples
    --------
    >>> tiled = TiledNdArray(
    ...     data_type="float",
    ...     axis_names=("x",),
    ...     shape=(2,),
    ...     tile_sets=(
    ...         TileSet(tile_shape=(1,), url_template="a/{x}"),
    ...         TileSet(tile_shape=(2,), url_template="b/{x}"),
    ...     ),
    ... )
    >>> _select_tile_set(tiled, None).url_template  # fewest tiles
    'b/{x}'
    >>> _select_tile_set(tiled, 0).url_template
    'a/{x}'
    >>> _select_tile_set(tiled, -1).url_template  # from the end
    'b/{x}'
    >>> _select_tile_set(tiled, -3)
    Traceback (most recent call last):
        ...
    IndexError: tileset index -3 is out of range; this TiledNdArray has 2 tileSet(s)
    """
    if tileset is None:
        # Choosing by fewest tiles counts every tile set, so each needs a
        # defined count. An explicit index counts nothing, so it leaves a
        # sibling tile set's defect alone and only the chosen one is checked,
        # by `_tile_layout`.
        for candidate in arr.tile_sets:
            _check_tile_shape(candidate.tile_shape)

        return min(
            arr.tile_sets,
            key=lambda candidate: tile_count(arr.shape, candidate.tile_shape),
        )

    try:
        # The tuple stays the single source of truth for the valid range
        # (negatives included). The re-raise only improves the message.
        return arr.tile_sets[tileset]
    except IndexError:
        msg = (
            f"tileset index {tileset} is out of range; this TiledNdArray "
            f"has {len(arr.tile_sets)} tileSet(s)"
        )
        raise IndexError(msg) from None


def _check_tile_shape(tile_shape: Sequence[int | None]) -> None:
    """Raise unless every tile size is ``None`` (whole axis) or positive.

    The rule is `non_positive_tile_sizes` and this is assembly's response to it: a
    tile size of zero or less gives an axis no defined tile count, so `tile_count`
    divides by it and `_tile_layout` would enumerate no tiles at all.
    [`validate`][covjson_msgspec.validate]'s response to the same rule is
    ``tiled-ndarray.tile-shape-not-positive``, and
    [`assemble`][covjson_msgspec.TiledNdArray.assemble] does not require a clean report
    first, so this guards the two places assembly depends on the count.

    `tile_count` is deliberately left unguarded: it also feeds ``_repr_html_``,
    which must render a malformed array rather than raise at it, so that caller
    tests the tile shape itself and names the count undefined.

    Parameters
    ----------
    tile_shape
        A tile set's ``tile_shape``.

    Raises
    ------
    ValueError
        If any entry is neither ``None`` nor a positive integer.

    Examples
    --------
    A null entry (the axis is whole) and a positive one both pass:

    >>> _check_tile_shape((1, None))

    >>> _check_tile_shape((0,))
    Traceback (most recent call last):
        ...
    ValueError: tileShape (0,) has a non-positive entry; the tiling cannot be
    laid out
    """
    if non_positive_tile_sizes(tile_shape):
        msg = (
            f"tileShape {tuple(tile_shape)} has a non-positive entry; "
            f"the tiling cannot be laid out"
        )

        raise ValueError(msg)


def _offsets_by_axis(
    array_shape: Sequence[int], tile_shape: Sequence[int | None]
) -> Sequence[Sequence[int]]:
    """Return the tile start indices each axis is divided into, one tuple per axis.

    A subdivided axis is cut every ``tile_size`` cells, so its starts are
    ``0, tile_size, 2 * tile_size, ...`` up to its size, the last tile truncated
    to the cells left. An unpartitioned axis (a ``None`` tile size) spans the
    whole axis, so its only start is 0. The cartesian product over the result
    enumerates every tile, which is what `_tile_layout` does with it.

    Parameters
    ----------
    array_shape
        The full array shape.
    tile_shape
        A tile set's ``tile_shape``, rank-matched to ``array_shape``, whose non-null
        entries the caller has already checked are positive.

    Returns
    -------
    sequence of sequence of int
        Each axis's tile start indices, aligned with ``array_shape``.

    Examples
    --------
    Five cells in tiles of two start at 0, 2 and 4 (the last holds one cell). A
    null tile size leaves the axis whole:

    >>> _offsets_by_axis((5, 4), (2, None))
    ((0, 2, 4), (0,))

    A subdivided axis with no cells contributes no starts at all, so the product
    over the axes enumerates no tiles. A whole axis always contributes its one
    start, however few cells it spans:

    >>> _offsets_by_axis((0, 4), (1, 2))
    ((), (0, 2))
    >>> _offsets_by_axis((0, 4), (None, 2))
    ((0,), (0, 2))
    """
    return tuple(
        (0,) if tile_size is None else tuple(range(0, size, tile_size))
        for size, tile_size in zip(array_shape, tile_shape, strict=True)
    )


def _tile_url(
    axis_names: Sequence[str], offsets: Sequence[int], tile_set: TileSet
) -> str:
    """Return the URL of the tile whose per-axis start indices are ``offsets``.

    A subdivided axis's starts are the multiples of its tile size that
    `_offsets_by_axis` produced, so dividing a start by that tile size recovers
    which tile it is along that axis. That ordinal is what the ``urlTemplate``
    interpolates. An unpartitioned axis (a ``None`` tile size) spans the whole
    axis, so it has no ordinal and contributes no variable.

    Callers establish that ``axis_names``, ``offsets`` and the tile shape are
    rank-matched, that each offset is a multiple of its tile size, and that the
    template names only subdivided axes. `_tile_layout` establishes all three.
    An offset that is not a multiple floors to the wrong ordinal rather than
    failing, so this is a precondition and not a check.

    Parameters
    ----------
    axis_names
        The axis names, aligned with ``offsets`` and the tile shape.
    offsets
        The tile's start index along each axis, one combination of what
        `_offsets_by_axis` returns.
    tile_set
        The tile set being laid out, for its ``tile_shape`` and ``url_template``.

    Returns
    -------
    str
        The tile's URL.

    Examples
    --------
    ``t`` starts at 30 with a tile size of 10, so it is tile 3. ``x`` is whole,
    so the template carries no variable for it:

    >>> tile_set = TileSet(tile_shape=(10, None), url_template="{t}.cov")
    >>> _tile_url(("t", "x"), (30, 0), tile_set)
    '3.cov'

    With both axes subdivided, each divides by its own tile size (30 over 10,
    and 8 over 4):

    >>> tile_set = TileSet(tile_shape=(10, 4), url_template="{t}-{x}.cov")
    >>> _tile_url(("t", "x"), (30, 8), tile_set)
    '3-2.cov'
    """
    variables = {
        name: offset // tile_size
        for name, offset, tile_size in zip(
            axis_names, offsets, tile_set.tile_shape, strict=True
        )
        if tile_size is not None
    }

    return _expand_url_template(tile_set.url_template, variables)


def _expand_url_template(template: str, variables: Mapping[str, int]) -> str:
    """Expand a Level 1 RFC 6570 URL template with integer tile indices.

    Substitutes each ``{name}`` in ``template`` with ``variables[name]``.
    CoverageJSON tile ``urlTemplate`` values are Level 1 (simple ``{var}``
    expansion only) and the values are non-negative tile ordinals, so no
    percent-encoding is needed. It substitutes with `TEMPLATE_VARIABLE_RE`, the
    pattern that the template rules in `covjson_msgspec._tiling` find variables
    with, so that reading a template's variables and writing them back cannot
    disagree about the grammar.

    Every ``{name}`` must be a key of ``variables``, which `_tile_layout`
    establishes with `variables_not_subdivided` before enumerating any tile, so a
    name absent here is a layout bug rather than a document defect.

    Parameters
    ----------
    template
        The url template, e.g. ``"tiles/{y}-{x}.covjson"``.
    variables
        The tile ordinal for each partitioned axis name.

    Returns
    -------
    str
        The expanded URL.

    Raises
    ------
    ValueError
        If the template names a variable absent from ``variables``. A caller that
        gates on `variables_not_subdivided` first never reaches this, and
        `_tile_layout` does exactly that so it can name every offender at once.
        The guard is here so this function stays diagnosable when called on its
        own, rather than failing as a bare `KeyError` from inside `re.sub`.

    Examples
    --------
    >>> _expand_url_template("tiles/{y}-{x}.covjson", {"y": 0, "x": 3})
    'tiles/0-3.covjson'
    >>> _expand_url_template("tiles/{t}.covjson", {})
    Traceback (most recent call last):
        ...
    ValueError: url template 'tiles/{t}.covjson' has no value for variable 't'
    """

    def _substitute(match: re.Match[str]) -> str:
        name = match.group(1)

        if name not in variables:
            msg = f"url template {template!r} has no value for variable {name!r}"
            raise ValueError(msg)

        return str(variables[name])

    return TEMPLATE_VARIABLE_RE.sub(_substitute, template)


def _tile_layout(
    array_shape: Sequence[int],
    axis_names: Sequence[str],
    tile_set: TileSet,
) -> Sequence[tuple[str, Sequence[int]]]:
    """Lay out every tile of a tile set as a ``(url, offsets)`` pair.

    Each partitioned axis is divided into ``ceil(size / tile_size)`` tiles indexed
    by ordinal ``0, 1, ...``. An unpartitioned axis (``None`` tile size) spans the
    whole axis at offset 0. The cartesian product over axes enumerates the tiles.
    Each tile's URL comes from expanding the template with the partitioned axes'
    ordinals, and its offsets are the per-axis start indices
    (``ordinal * tile_size``).

    These properties are not construction invariants, so a decoded
    `TiledNdArray` may lack any of them and is rejected here, before any fetch:

    * ``axisNames`` rank-matching ``shape``, without which an axis cannot be
      named for its tile ordinal.
    * a positive tile size (`non_positive_tile_sizes`), without which the tile
      count is undefined.
    * a template naming only subdivided axes (`variables_not_subdivided`), since
      a variable with no subdivided axis has no ordinal to expand it with.
    * no two same-named subdivided axes whose ordinals differ
      (`duplicate_subdivided_axes`), since one variable cannot carry both. And
    * a template that expands to a distinct URL per tile, without which tiles
      share a document.

    Which of them ``validate`` reports, and how the distinct-URL check relates to
    the finding covering its one remaining cause, is stated once on
    [`assemble`][covjson_msgspec.TiledNdArray.assemble]'s ``Raises``, the public
    contract for what this function's rejections surface as.

    The tile-size, template-variable and duplicate-name rules read from `_tiling`,
    so the two consumers cannot drift. The rank check is a plain length comparison
    each side makes for itself. The distinct-URL check is this function's alone
    and is deliberately *not* shared: it is checked against the layout rather than
    the template, so one check covers every way the template can fail to
    distinguish a slot.

    Rejecting up front keeps [`assemble`][covjson_msgspec.TiledNdArray.assemble] from
    raising a bare `ZeroDivisionError`, from silently laying out no tiles at all,
    and from filling distinct cells with one repeated document.

    Parameters
    ----------
    array_shape
        The full array shape.
    axis_names
        The axis names, aligned with ``array_shape``.
    tile_set
        The tile set to enumerate.

    Returns
    -------
    sequence of (url, offsets)
        One ``(url, offsets)`` pair per tile, where ``offsets`` is the tile's
        start index along each axis.

    Raises
    ------
    ValueError
        If any of the properties above does not hold.

    Examples
    --------
    >>> tile_set = TileSet(tile_shape=(1,), url_template="{x}.covjson")
    >>> _tile_layout((2,), ("x",), tile_set)
    (('0.covjson', (0,)), ('1.covjson', (1,)))

    Over more than one axis the tiles are the cartesian product, with the last
    axis varying fastest. Cutting ``t`` into single rows and ``x`` into pairs of
    columns gives four tiles, and note that an offset is a start index rather
    than an ordinal: ``x``'s second tile starts at column 2 but interpolates as 1.

    >>> grid = TileSet(tile_shape=(1, 2), url_template="{t}-{x}.cov")
    >>> _tile_layout((2, 3), ("t", "x"), grid)
    (('0-0.cov', (0, 0)), ('0-1.cov', (0, 2)),
     ('1-0.cov', (1, 0)), ('1-1.cov', (1, 2)))
    """
    if len(axis_names) != len(array_shape):
        msg = (
            f"axisNames has {len(axis_names)} name(s) but shape has "
            f"{len(array_shape)}; "
            f"the tiling cannot be laid out"
        )

        raise ValueError(msg)

    _check_tile_shape(tile_set.tile_shape)

    # Checked before enumerating, not while expanding: a tiling that lays out no
    # tiles at all (a non-positive extent on a subdivided axis) would otherwise
    # never reach the substitution, so `assemble` would accept a template
    # `validate` rejects.
    if unknown := variables_not_subdivided(
        axis_names, tile_set.tile_shape, tile_set.url_template
    ):
        msg = (
            f"url template {tile_set.url_template!r} references unknown "
            f"variable(s) {', '.join(map(repr, unknown))}; "
            f"the tiling cannot be laid out"
        )

        raise ValueError(msg)

    # Checked against the rule rather than the resulting URLs, because
    # `_tile_url` substitutes from a mapping keyed by axis name: where two
    # subdivided axes share one, the last wins, so whether the collision shows up
    # as two slots on one URL depends on which of them comes last. Reading the
    # rule makes the rejection independent of axis order.
    if duplicates := duplicate_subdivided_axes(
        axis_names, tile_set.tile_shape, array_shape
    ):
        detail = ", ".join(
            f"axes {indices} sharing the name {name!r}" for name, indices in duplicates
        )
        msg = (
            f"url template {tile_set.url_template!r} cannot address subdivided "
            f"{detail}, since one variable cannot carry each axis's tile ordinal; "
            f"the tiling cannot be laid out"
        )

        raise ValueError(msg)

    # One tile per way of picking a start from each axis, so each combination the
    # product yields is already that tile's offsets.
    layout = tuple(
        (_tile_url(axis_names, offsets, tile_set), offsets)
        for offsets in itertools.product(
            *_offsets_by_axis(array_shape, tile_set.tile_shape)
        )
    )

    # The property that matters is that each slot gets its own document, which is
    # what a per-tile URL buys. Checking the URLs rather than the template's
    # variables catches every way the template can fail to distinguish a slot: an
    # axis whose ordinal it never interpolates, and a duplicated axis name, whose
    # ordinals collapse into one substitution above.
    if len(distinct := {url for url, _ in layout}) != len(layout):
        msg = (
            f"urlTemplate {tile_set.url_template!r} expands {len(layout)} tiles to "
            f"{len(distinct)} distinct URL(s), so tiles would share a document; "
            f"the tiling cannot be laid out"
        )

        raise ValueError(msg)

    return layout


def _expected_tile_shape(
    array_shape: Sequence[int],
    tile_shape: Sequence[int | None],
    offsets: Sequence[int],
) -> tuple[int, ...]:
    """Return the shape a tile must have to fill the slot at ``offsets``.

    Spec 6.3 states that each tile document's ``shape`` value is "an integer
    equal, or lower if an edge tile, to the corresponding element in
    ``"tileShape"`` while replacing null with the corresponding element of
    ``"shape"``". The edge-tile value is entailed rather than stated: the section
    licenses "lower" without naming it, and the cells left on the axis are the
    only value that lets the tiling cover the array. So each element is the tile
    size (the whole axis where it is null), capped by the cells remaining from
    ``offsets`` on.

    Capping also keeps a ``tileShape`` element larger than its ``shape`` element
    inside the array. That shape is a
    [`validate`][covjson_msgspec.validate] finding
    (``tiled-ndarray.tile-shape-too-large``), and
    [`assemble`][covjson_msgspec.TiledNdArray.assemble] does not require a clean report
    before assembling.

    Parameters
    ----------
    array_shape
        The full array shape.
    tile_shape
        A tile set's ``tile_shape``, rank-matched to ``array_shape``.
    offsets
        The tile's start index along each axis, as `_tile_layout` computes it.

    Returns
    -------
    tuple of int
        The expected tile shape, one element per axis.

    Examples
    --------
    A whole tile, then the short edge tile left over on the same axis:

    >>> _expected_tile_shape((5,), (2,), (0,))
    (2,)
    >>> _expected_tile_shape((5,), (2,), (4,))
    (1,)

    A ``None`` tile size spans its axis, so the slot is the whole extent:

    >>> _expected_tile_shape((2, 5), (1, None), (1, 0))
    (1, 5)
    """
    return tuple(
        min(size if tile_size is None else tile_size, size - offset)
        for size, tile_size, offset in zip(
            array_shape, tile_shape, offsets, strict=True
        )
    )


def _tile_mismatches(
    arr: TiledNdArray, expected: tuple[int, ...], tile: NdArray
) -> Iterator[str]:
    """Yield how a fetched tile departs from what its `TiledNdArray` requires.

    Spec 6.3 states one MUST over every tile document: each URI "MUST resolve to
    an NdArray CoverageJSON document where the members ``"dataType"`` and
    ``"axisNames"`` are identical to the ones of the TiledNdArray object, and
    where each value of ``"shape"``" matches its slot (see `_expected_tile_shape`).
    Each clause it violates yields one phrase, describing what was expected
    against what arrived.

    The value count is checked too, which spec 6.3 does not state: `NdArray`
    defers ``shape`` / ``values`` consistency to
    [`validate`][covjson_msgspec.validate], so a fetched tile can carry an
    inconsistent pair, and `_assemble_tiles` walks the two together.

    That count is checked against the *slot*, so it is skipped once the shape is
    wrong: a tile that is merely the wrong size, its own ``shape`` and ``values``
    agreeing, would otherwise also be reported for a count it never claimed.

    Parameters
    ----------
    arr
        The tiled array the tile was fetched for.
    expected
        The slot's expected shape, from `_expected_tile_shape`.
    tile
        The decoded tile document.

    Yields
    ------
    str
        One phrase per violated clause, in check order. Nothing at all for a
        conformant tile.

    Examples
    --------
    >>> arr = TiledNdArray(
    ...     data_type="float",
    ...     axis_names=("x",),
    ...     shape=(2,),
    ...     tile_sets=(TileSet(tile_shape=(1,), url_template="{x}.covjson"),),
    ... )
    >>> tile = NdArray(
    ...     data_type="float", values=(1.0, 2.0), shape=(2,), axis_names=("x",)
    ... )
    >>> list(_tile_mismatches(arr, (1,), tile))
    ['expected shape (1,), got (2,)']

    A tile that matches its slot yields nothing:

    >>> ok = NdArray(
    ...     data_type="float", values=(1.0,), shape=(1,), axis_names=("x",)
    ... )
    >>> list(_tile_mismatches(arr, (1,), ok))
    []
    """
    if tile.data_type != arr.data_type:
        yield f"expected dataType {arr.data_type!r}, got {tile.data_type!r}"

    if tile.axis_names != arr.axis_names:
        yield f"expected axisNames {arr.axis_names}, got {tile.axis_names}"

    if tile.shape != expected:
        yield f"expected shape {expected}, got {tile.shape}"

    elif len(tile.values) != (count := math.prod(expected)):
        yield (
            f"expected {count} value(s) for shape {expected}, got {len(tile.values)}"
        )


def _check_tile(
    arr: TiledNdArray,
    tile_set: TileSet,
    url: str,
    offsets: Sequence[int],
    tile: NdArray,
) -> None:
    """Raise unless a fetched tile matches the slot it was fetched for.

    The effectful edge over `_tile_mismatches`: it resolves the slot's expected
    shape, and turns any mismatch into the `ReferencedDocumentError` that
    [`assemble`][covjson_msgspec.TiledNdArray.assemble] classifies as
    [`FailureKind.UNRECOVERABLE`][covjson_msgspec.FailureKind] and reports as a
    `TileFailure`. Refetching the same URL cannot fix a nonconformant document, so
    that classification is the accurate one.

    Called per tile after decoding and before placement, so `_assemble_tiles`
    only ever sees tiles that match their slots: two tiles of one tile set can
    then never write the same cell, since `_tile_layout` starts them on a
    partition of each axis.

    Parameters
    ----------
    arr
        The tiled array the tile was fetched for.
    tile_set
        The tile set being assembled, supplying the tile size per axis.
    url
        The URL the tile came from, for the message.
    offsets
        The tile's start index along each axis.
    tile
        The decoded tile document.

    Raises
    ------
    ReferencedDocumentError
        If the tile's ``dataType``, ``axisNames``, ``shape``, or value count
        departs from what ``arr`` requires of it.

    Examples
    --------
    >>> arr = TiledNdArray(
    ...     data_type="float",
    ...     axis_names=("x",),
    ...     shape=(2,),
    ...     tile_sets=(TileSet(tile_shape=(1,), url_template="{x}.covjson"),),
    ... )
    >>> tile = NdArray(
    ...     data_type="float", values=(1.0, 2.0), shape=(2,), axis_names=("x",)
    ... )
    >>> _check_tile(arr, arr.tile_sets[0], "0.covjson", (0,), tile)
    Traceback (most recent call last):
        ...
    covjson_msgspec.errors.ReferencedDocumentError: tile fetched from
    '0.covjson' does not match its slot: expected shape (1,), got (2,)
    """
    expected = _expected_tile_shape(arr.shape, tile_set.tile_shape, offsets)

    if mismatches := tuple(_tile_mismatches(arr, expected, tile)):
        msg = (
            f"tile fetched from {url!r} does not match its slot: "
            f"{'; '.join(mismatches)}"
        )

        raise ReferencedDocumentError(msg)


def _assemble_tiles(
    data_type: Literal["float", "integer", "string"],
    axis_names: Sequence[str],
    array_shape: Sequence[int],
    tiles: Collection[tuple[Sequence[int], NdArray]],
) -> NdArray:
    """Place fetched tiles into one full-shape `NdArray`.

    Each tile's row-major values are written into the full array at the tile's
    per-axis offset (``itertools.product`` walks the tile's destination indices in
    the same row-major order as its flat values). Positions not covered by any
    tile stay ``None`` (missing).

    Every tile has passed `_check_tile`, so placement cannot fail: each matches
    its slot exactly, which keeps the strict ``zip`` calls exact and every index
    in range, and makes two tiles of one tile set unable to write the same cell,
    since `_tile_layout` starts them on a partition of each axis.

    Parameters
    ----------
    data_type
        The assembled array's ``dataType``.
    axis_names
        The assembled array's axis names.
    array_shape
        The assembled array's full shape.
    tiles
        ``(offsets, tile)`` pairs: each tile's start index per axis and its
        decoded `NdArray`, each already checked to match its slot.

    Returns
    -------
    NdArray
        The full array with every tile placed.

    Examples
    --------
    >>> a = NdArray(data_type="float", values=(1.0,), shape=(1,), axis_names=("x",))
    >>> b = NdArray(data_type="float", values=(2.0,), shape=(1,), axis_names=("x",))
    >>> _assemble_tiles("float", ("x",), (2,), [((0,), a), ((1,), b)]).values
    (1.0, 2.0)
    """
    full_strides = strides(array_shape)
    values: list[float | int | str | None] = [None] * math.prod(array_shape)

    for offsets, tile in tiles:
        axis_ranges = [
            range(start, start + size)
            for start, size in zip(offsets, tile.shape, strict=True)
        ]

        for value, index in zip(
            tile.values, itertools.product(*axis_ranges), strict=True
        ):
            values[ravel_index(index, full_strides)] = value

    return NdArray(
        data_type=data_type,
        values=tuple(values),
        shape=tuple(array_shape),
        axis_names=tuple(axis_names),
    )


def _tile_failure(
    item: tuple[str, Sequence[int]], exc: Exception, kind: FailureKind
) -> TileFailure:
    """Build a `TileFailure` for a tile that failed to fetch or decode.

    Adapts a ``(url, offsets)`` layout item, the raised exception, and its
    classified [`FailureKind`][covjson_msgspec.FailureKind] into the failure value that
    best-effort assembly collects. Passed to the best-effort ``collect`` helpers
    as the per-tile failure builder.

    Parameters
    ----------
    item
        The ``(url, offsets)`` layout entry for the tile.
    exc
        The exception the tile's fetch or decode raised.
    kind
        The classified failure kind.

    Returns
    -------
    TileFailure
        The failure value for the tile.

    Examples
    --------
    >>> from covjson_msgspec import FailureKind
    >>> failure = _tile_failure(("u", (0,)), ValueError("boom"), FailureKind.TRANSIENT)
    >>> failure.url, failure.offsets, failure.message
    ('u', (0,), 'ValueError: boom')
    """
    url, offsets = item

    return TileFailure(
        url=url,
        offsets=tuple(offsets),
        kind=kind,
        message=failure_message(exc),
    )
