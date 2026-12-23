"""Coverage ranges: the data values for each parameter.

A range is either an `NdArray` (inline values, optionally with a ``shape`` and
``axis_names``) or a `TiledNdArray` (the values are split across external tiles
referenced by URL). Given a user-supplied fetcher,
[`assemble`][covjson_msgspec.TiledNdArray.assemble] retrieves those tiles and stitches
them back into a single inline `NdArray`.

``NdArray.values`` is a flat tuple of ``float | int | str | None`` (``None``
marks missing data). The exact element type within that union depends on the
``dataType`` field. Use [`validate`][covjson_msgspec.validate] with
``check_values=True`` to *report* element-vs-``dataType`` inconsistencies after
decoding, or `NdArray.values_as` to *project* the values to a precise element
type fail-fast (the consumer counterpart).

With the ``numpy`` extra installed, `NdArray.to_numpy` and `NdArray.from_numpy`
convert to and from NumPy arrays, mapping CoverageJSON's ``null`` to NaN (float),
a masked entry (integer), or ``None`` (string), and back.

Spec: [NdArray objects][spec-ndarray] and [TiledNdArray objects][spec-tiled].

[spec-ndarray]: https://github.com/covjson/specification/blob/master/spec.md#62-ndarray-objects
[spec-tiled]: https://github.com/covjson/specification/blob/master/spec.md#63-tiledndarray-objects
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING, Any, Literal, TypeVar, cast

import msgspec
from msgspec import UNSET, UnsetType

from covjson_msgspec._base import CovJSONStruct, JsonLdContext
from covjson_msgspec._best_effort import fail_fast

if TYPE_CHECKING:
    import numpy.typing as npt

    from covjson_msgspec._best_effort import FailureStrategy
    from covjson_msgspec._fetch import AsyncFetch, Fetch
    from covjson_msgspec.assembly import AssembleReport, TileFailure

# Element type for NdArray values (matches the three ``dataType``s).
_Scalar = float | int | str

# The element type a caller projects to via ``NdArray.values_as``. Bounded to
# ``_Scalar`` so only ``float`` / ``int`` / ``str`` are admissible targets.
_ScalarT = TypeVar("_ScalarT", bound=_Scalar)


class NdArray(CovJSONStruct, frozen=True, tag="NdArray"):
    """An N-dimensional array of values for one parameter.

    ``values`` is a flat, row-major tuple of ``float | int | str | None``
    (``None`` marks missing data) whose length is the product of ``shape``.
    ``shape`` and ``axis_names`` may be omitted for a single (0-dimensional)
    value. msgspec enforces the ``float | int | str`` union on decode, so nested
    arrays and booleans are rejected. Element-vs-``dataType`` consistency is a
    cross-cutting check handled by opt-in
    [`validate`][covjson_msgspec.validate] (``check_values=True``). Shape
    consistency (the ``values`` count vs. ``shape``, and ``shape`` vs.
    ``axisNames`` rank) is likewise deferred to `validate`: a mismatch is
    inconsistent but still loadable, not a decode error.

    Examples
    --------
    >>> import msgspec
    >>> blob = '''
    ... {
    ...   "type": "NdArray",
    ...   "dataType": "float",
    ...   "axisNames": ["y", "x"],
    ...   "shape": [1, 2],
    ...   "values": [1.5, null]
    ... }
    ... '''
    >>> arr = msgspec.json.decode(blob, type=NdArray)
    >>> arr.values
    (1.5, None)
    >>> arr.axis_names
    ('y', 'x')

    A correctly typed array passes ``validate(check_values=True)`` with no issues:

    >>> from covjson_msgspec import NdArray, validate
    >>> blob = b'''
    ... {
    ...   "type": "NdArray",
    ...   "dataType": "integer",
    ...   "axisNames": ["x"],
    ...   "shape": [3],
    ...   "values": [1, 2, 3]
    ... }
    ... '''
    >>> validate(msgspec.json.decode(blob, type=NdArray), check_values=True).ok
    True

    while a non-integer value is flagged deterministically:

    >>> blob = b'''
    ... {
    ...   "type": "NdArray",
    ...   "dataType": "integer",
    ...   "axisNames": ["x"],
    ...   "shape": [2],
    ...   "values": [1, 1.5]
    ... }
    ... '''
    >>> bad = msgspec.json.decode(blob, type=NdArray)
    >>> [issue.code for issue in validate(bad, check_values=True).issues] == [
    ...     "range.value-type-mismatch"
    ... ]
    True
    """

    data_type: Literal["float", "integer", "string"]
    values: tuple[_Scalar | None, ...]
    shape: tuple[int, ...] = ()
    axis_names: tuple[str, ...] = ()
    # JSON-LD @context (spec section 8). See `JsonLdContext`.
    context: JsonLdContext | UnsetType = msgspec.field(name="@context", default=UNSET)

    def values_as(self, dtype: type[_ScalarT]) -> tuple[_ScalarT | None, ...]:
        """Project ``values`` to a precise element type, raising on a mismatch.

        The faithful ``values`` union is ``float | int | str | None``. A caller
        who knows the ``dataType`` gets the precisely-typed tuple by passing the
        Python type: ``values_as(float)`` returns ``tuple[float | None, ...]``,
        ``values_as(int)`` returns ``tuple[int | None, ...]``, and so on. This is
        the opt-in typed projection over the faithful core, and the pure-Python
        counterpart to `to_numpy` (no ``numpy`` needed).

        Matching the spec's ``dataType`` semantics, a stored ``int`` promotes to
        ``float`` (``5`` becomes ``5.0``) but a ``float`` is *not* an ``int``
        (``5.0`` is rejected). ``None`` (missing data) always passes through.

        A nonconforming value raises `msgspec.ValidationError` (the same error a
        bare decode raises for a bad value, so catch that rather than
        [`CovJSONValidationError`][covjson_msgspec.CovJSONValidationError]). This is a
        fail-fast edge effect, distinct from
        [`validate`][covjson_msgspec.validate] (``check_values=True``), which
        instead *reports* every mismatch as a ``range.value-type-mismatch``
        issue. The two compose (inspect with ``validate``, consume with
        ``values_as``). To project without knowing the ``dataType`` ahead of
        time, ``match`` on `data_type` and call this per arm.

        Parameters
        ----------
        dtype
            The target element type: ``float``, ``int``, or ``str``.

        Returns
        -------
        tuple
            The values as ``tuple[dtype | None, ...]``, with ``None`` preserved.

        Raises
        ------
        msgspec.ValidationError
            If any non-null value is not a valid instance of ``dtype`` (including
            an ``int`` too large to represent as the target ``float``).

        Examples
        --------
        A ``"float"`` range projects to ``float``, promoting integer-written
        values and preserving ``None``:

        >>> arr = NdArray(
        ...     data_type="float", values=(5, 6.5, None), shape=(3,), axis_names=("x",)
        ... )
        >>> arr.values_as(float)
        (5.0, 6.5, None)

        An ``"integer"`` range projects to ``int``, and a ``"string"`` range to
        ``str``:

        >>> NdArray(data_type="integer", values=(1, 2, None)).values_as(int)
        (1, 2, None)
        >>> NdArray(data_type="string", values=("a", "b")).values_as(str)
        ('a', 'b')

        A value that does not match the requested type is rejected fail-fast (a
        whole-valued ``float`` is not an ``int``):

        >>> NdArray(data_type="integer", values=(1, 1.5)).values_as(int)
        Traceback (most recent call last):
            ...
        msgspec.ValidationError: ...
        """
        # `element: Any` launders `dtype` past mypy, which otherwise rejects a
        # TypeVar-typed variable in a `tuple[...]` subscript (valid-type). The
        # convert is native and its result is cast back to the precise return.
        element: Any = dtype

        try:
            return cast(
                "tuple[_ScalarT | None, ...]",
                msgspec.convert(self.values, tuple[element | None, ...], strict=True),
            )
        except (OverflowError, SystemError) as exc:  # pragma: no cover - env-dependent
            # A stored ``int`` too large for the target ``float`` cannot be a
            # valid value of ``dtype``, so it belongs to this method's documented
            # ValidationError contract. msgspec's C ``convert`` surfaces the overflow
            # inconsistently (an ``OverflowError``, or a ``SystemError`` from a
            # leaked C exception: https://github.com/msgspec/msgspec/issues/1122),
            # so both are normalized here. A fixed msgspec that raises
            # ``ValidationError`` directly would pass straight through untouched.
            msg = f"value out of range for {dtype.__name__}"
            raise msgspec.ValidationError(msg) from exc

    def to_numpy(
        self,
        *,
        fill_value: int | None = None,
        as_float: bool = False,
    ) -> npt.NDArray[Any]:
        """Convert to a NumPy array of this range's ``shape``.

        Requires the ``numpy`` extra. Missing values (``None``) become NaN for a
        ``"float"`` range, a masked entry for an ``"integer"`` range, and
        ``None`` in an object array for a ``"string"`` range.

        Values are *projected* through
        [`values_as`][covjson_msgspec.NdArray.values_as] keyed on ``data_type``,
        not coerced, so a value the projection rejects raises rather than
        silently becoming something else (a ``"1.5"`` in a ``"float"`` range does
        not quietly become ``1.5``). Because the projection keys on ``data_type``
        alone, ``to_numpy()`` and ``to_numpy(as_float=True)`` accept exactly the
        same documents: ``as_float`` chooses how missing data is represented,
        never which values are admissible.

        A clean [`validate`][covjson_msgspec.validate] does not guarantee a
        successful conversion. ``validate(check_values=True)`` asks a *membership*
        question and keeps a stored ``int`` an ``int``, so an integer too large
        for any ``float`` is a conformant value it correctly passes. This method
        asks a *projection* question, and that same value has no ``float`` to
        project to.

        Parameters
        ----------
        fill_value
            For an ``"integer"`` range with missing values, the masked array's
            fill value. Ignored otherwise.
        as_float
            For an ``"integer"`` range, return a ``float64`` array with NaN for
            missing values instead of a masked integer array.

        Returns
        -------
        numpy.ndarray
            The values reshaped to ``shape`` (a 0-dimensional array when
            ``shape`` is empty). Integer ranges with missing values return a
            ``numpy.ma.MaskedArray`` unless ``as_float`` is set.

        Raises
        ------
        ModuleNotFoundError
            If NumPy is not installed. Install ``covjson-msgspec[numpy]``.
        msgspec.ValidationError
            If any value cannot be projected to the Python type its ``data_type``
            names, the contract of
            [`values_as`][covjson_msgspec.NdArray.values_as], which this
            delegates to: a value of the wrong type (``1.5`` in an ``"integer"``
            range), or an ``int`` too large for a ``"float"`` range. Projection
            runs first, so a range that is both nonconforming and miscounted
            reports this rather than the ``ValueError`` below.
        OverflowError
            If a conforming value does not fit the target NumPy dtype: an
            ``"integer"`` range holding a value beyond ``int64`` (or beyond
            ``float64`` under ``as_float``). Unlike the above, such a value is
            valid CoverageJSON. NumPy simply cannot hold it.
        ValueError
            If the number of values is inconsistent with ``shape``. Run
            [`validate`][covjson_msgspec.validate] to locate the mismatch.

        Examples
        --------
        >>> arr = NdArray(
        ...     data_type="float", values=(1.5, None), shape=(2,), axis_names=("x",)
        ... )
        >>> arr.to_numpy().tolist()
        [1.5, nan]

        An ``"integer"`` range with missing data returns a masked array, since NaN
        cannot live in an integer array (pass ``as_float=True`` for NaN instead):

        >>> ints = NdArray(
        ...     data_type="integer", values=(1, None, 3), shape=(3,), axis_names=("x",)
        ... )
        >>> masked = ints.to_numpy()
        >>> masked.tolist()
        [1, None, 3]
        >>> ints.to_numpy(as_float=True).tolist()
        [1.0, nan, 3.0]

        A value the projection rejects raises instead of being coerced:

        >>> NdArray(
        ...     data_type="integer", values=(1, 1.5), shape=(2,), axis_names=("x",)
        ... ).to_numpy()
        Traceback (most recent call last):
            ...
        msgspec.ValidationError: Expected `int | null`, got `float` - at `$[1]`
        """
        from covjson_msgspec._numpy import to_numpy

        return to_numpy(self, fill_value=fill_value, as_float=as_float)

    @classmethod
    def from_numpy(
        cls,
        array: npt.NDArray[Any],
        axis_names: Iterable[str],
        *,
        data_type: Literal["float", "integer", "string"] | None = None,
    ) -> NdArray:
        """Build an `NdArray` from a NumPy array.

        Requires the ``numpy`` extra. Masked entries, ``None``, and non-finite
        floats (NaN, infinities) all become ``None``, whatever the ``data_type``,
        so the result is always JSON-encodable.

        A ``timedelta64`` array becomes ISO 8601 duration strings (``"P1D"``),
        since CoverageJSON has no duration ``dataType``. That conversion has no
        inverse: on the wire a duration range is indistinguishable from any
        other string range, so `to_numpy` returns the strings as they are.

        Unlike a decode, this constructor rejects an ``axis_names`` that does not
        match the array's rank. Decoding stays permissive so a slightly
        nonconformant document still loads and
        [`validate`][covjson_msgspec.validate] can report it (as
        ``ndarray.shape-rank``). Building from a NumPy array is not a decode, so
        it can refuse rather than manufacture a range that validate would reject.

        Parameters
        ----------
        array
            The source array. Its ``shape`` becomes the range's ``shape``.
        axis_names
            One name per dimension of ``array``.
        data_type
            The CoverageJSON ``dataType``. Inferred from the array's dtype when
            omitted: floating to ``"float"``, integer to ``"integer"``, and
            everything else, ``timedelta64`` included, to ``"string"``.

        Returns
        -------
        NdArray
            A range holding the array's values in row-major order.

        Raises
        ------
        ModuleNotFoundError
            If NumPy is not installed. Install ``covjson-msgspec[numpy]``.
        ValueError
            If ``axis_names`` does not give one name per dimension of ``array``.
            If an explicit ``data_type`` cannot represent the array's values
            (``"float"`` or ``"integer"`` over a string array, or either of
            those over a ``timedelta64`` array), or if a ``timedelta64`` array
            carries no unit, leaving its counts with nothing to be counts of.

        Examples
        --------
        >>> import numpy as np
        >>> arr = NdArray.from_numpy(np.array([[1.0, np.nan]]), ("y", "x"))
        >>> arr.values
        (1.0, None)
        >>> arr.shape
        (1, 2)

        A non-numeric dtype infers the ``"string"`` data type:

        >>> NdArray.from_numpy(np.array(["a", "b"]), ("x",)).data_type
        'string'

        So does a duration, which is carried as an ISO 8601 string:

        >>> arr = NdArray.from_numpy(np.array([1, 2], dtype="timedelta64[D]"), ("t",))
        >>> arr.data_type, arr.values
        ('string', ('P1D', 'P2D'))

        One name per dimension, or it raises:

        >>> NdArray.from_numpy(np.array([[1.0, 2.0]]), ("x",))
        Traceback (most recent call last):
            ...
        ValueError: axis_names has 1 name(s) but the array is 2-dimensional
        """
        from covjson_msgspec._numpy import from_numpy

        return from_numpy(array, axis_names, data_type=data_type)

    def _repr_html_(self) -> str:
        """Render an HTML summary of this array for Jupyter.

        Thin delegate to `covjson_msgspec._repr.ndarray_html`.
        """
        from covjson_msgspec._repr import ndarray_html

        return ndarray_html(self)


class TileSet(CovJSONStruct, frozen=True):
    """One tiling of a `TiledNdArray`: a tile shape and a URL template.

    Each ``tile_shape`` entry is the tile's size along the corresponding axis, or
    ``None`` where the axis is not subdivided. ``url_template`` is an RFC 6570
    URI template whose variables are the names of the subdivided axes.

    Examples
    --------
    Subdivide only the ``t`` axis (one time step per tile), leaving ``y`` / ``x``
    whole (``None``):

    >>> tile = TileSet(tile_shape=(1, None, None), url_template="tiles/{t}.covjson")
    >>> tile.tile_shape
    (1, None, None)
    """

    tile_shape: tuple[int | None, ...]
    url_template: str


class TiledNdArray(CovJSONStruct, frozen=True, tag="TiledNdArray"):
    """An N-dimensional array whose values are split across external tiles.

    Unlike `NdArray`, the values are not inline: each `TileSet` in ``tile_sets``
    is an alternative tiling of the same array, with tiles fetched from the
    ``url_template``. ``shape`` and ``axis_names`` describe the full array.

    Examples
    --------
    >>> import msgspec
    >>> blob = '''
    ... {
    ...   "type": "TiledNdArray",
    ...   "dataType": "float",
    ...   "axisNames": ["t", "y", "x"],
    ...   "shape": [4, 100, 100],
    ...   "tileSets": [
    ...     {"tileShape": [1, 100, 100], "urlTemplate": "http://ex/{t}.covjson"}
    ...   ]
    ... }
    ... '''
    >>> tiled = msgspec.json.decode(blob, type=TiledNdArray)
    >>> tiled.tile_sets[0].url_template
    'http://ex/{t}.covjson'

    Each tile shape must rank-match the array's shape:

    >>> TiledNdArray(
    ...     data_type="float",
    ...     axis_names=("x",),
    ...     shape=(2,),
    ...     tile_sets=(TileSet(tile_shape=(1, 1), url_template="u"),),
    ... )
    Traceback (most recent call last):
        ...
    ValueError: each tileSet's tileShape must have the same length as shape

    Both ``shape`` and ``tile_sets`` are rejected empty (spec 6.3: each must be a
    non-empty array), so a `TiledNdArray` always describes a real tiling:

    >>> TiledNdArray(
    ...     data_type="float", axis_names=("x",), shape=(2,), tile_sets=()
    ... )
    Traceback (most recent call last):
        ...
    ValueError: TiledNdArray `tileSets` must be non-empty
    """

    data_type: Literal["float", "integer", "string"]
    axis_names: tuple[str, ...]
    shape: tuple[int, ...]
    tile_sets: tuple[TileSet, ...]
    # JSON-LD @context (spec section 8). See `JsonLdContext`.
    context: JsonLdContext | UnsetType = msgspec.field(name="@context", default=UNSET)

    def __post_init__(self) -> None:
        # Spec 6.3: `shape` MUST be a non-empty array and `tileSets` MUST be a
        # non-empty array of TileSet objects. A rankless or tilesetless
        # TiledNdArray describes no tiling at all, so both are structural errors
        # rather than validate() findings (ADR-0002). Both are O(1).
        if not self.shape:
            msg = "TiledNdArray `shape` must be non-empty"
            raise ValueError(msg)

        if not self.tile_sets:
            msg = "TiledNdArray `tileSets` must be non-empty"
            raise ValueError(msg)

        # Checked at construction (unlike NdArray, which defers its shape/value
        # consistency to validate()): a tileShape that does not rank-match shape
        # cannot be interpreted as a tiling at all, so it is a structural error.
        # O(number of tilesets), all tiny, so safe to run on every path.
        for tile_set in self.tile_sets:
            if len(tile_set.tile_shape) != len(self.shape):
                msg = "each tileSet's tileShape must have the same length as shape"
                raise ValueError(msg)

    def assemble(
        self,
        fetch: Fetch,
        tileset: int | None = None,
        *,
        strategy: FailureStrategy[TileFailure] = fail_fast,
    ) -> AssembleReport:
        """Fetch this array's tiles and stitch them into an inline `NdArray`.

        A `TiledNdArray`'s values live in external tile documents rather than
        inline. Given a fetcher, this retrieves every tile of one tile set and
        places it into a full-shape `NdArray`. Fetching is injected: ``fetch``
        maps a tile's URL to its raw bytes, so this performs no I/O of its own.
        The array is returned inside an `AssembleReport` (read ``report.array``),
        alongside any tiles a best-effort strategy tolerated.

        How a failed tile is handled is the ``strategy``. The default
        [`fail_fast`][covjson_msgspec.fail_fast] aborts on the first failure, raising a
        [`FetchError`][covjson_msgspec.FetchError] chained from the underlying
        exception. A collecting strategy ([`collect_all`][covjson_msgspec.collect_all],
        ...) instead returns the tiles that loaded, with ``None`` holes and the failures
        reported.

        Parameters
        ----------
        fetch
            A callable mapping a tile's URL to its raw bytes. All I/O (and any
            caching, auth, or retries) lives in this callable.
        tileset
            The index of the tile set to use, negative counting from the end.
            Every tile set tiles the same ``shape`` (spec 6.3), so this normally
            changes only how many tiles are fetched, not the result. By default
            the one with the fewest tiles (fewest fetches) is chosen, and the
            first listed wins a tie. Spec 6.3 constrains the tiling, not the tile
            values: it never states that two tile sets carry the same value for a
            position, and confirming they do would mean fetching every tile of
            every set. Where they differ, this choice changes the result.
        strategy
            How to respond to a tile that fails to fetch or decode. The default
            [`fail_fast`][covjson_msgspec.fail_fast] aborts on the first failure. A
            collecting strategy ([`collect_all`][covjson_msgspec.collect_all],
            [`halt_on_unrecoverable`][covjson_msgspec.halt_on_unrecoverable],
            [`stop_after`][covjson_msgspec.stop_after], or any
            [`FailureStrategy`][covjson_msgspec.FailureStrategy]) reports failures
            instead of halting.

        Returns
        -------
        AssembleReport
            ``report.array`` is an inline `NdArray` of this array's full ``shape``
            and ``axis_names`` with each loaded tile's values placed at its
            position. Positions not covered by any tile (or whose tile failed
            under a collecting strategy) are ``None``. ``report.failures`` lists
            the tiles that failed (empty unless a collecting strategy tolerated
            some).

        Raises
        ------
        IndexError
            If ``tileset`` is out of range (``-len(tile_sets)`` through
            ``len(tile_sets) - 1``). Only that argument raises one: a tile
            document that does not match its slot is reported, never placed.
        ValueError
            If the tiling cannot be laid out at all: ``axisNames`` and ``shape``
            differ in length (``tiled-ndarray.shape-rank``), a ``tileShape`` entry
            is not positive (``tiled-ndarray.tile-shape-not-positive``), the
            ``urlTemplate`` names a variable that is not a subdivided axis, leaving
            it nothing to expand (``tiled-ndarray.url-template-unknown-variable``),
            two subdivided axes share a name whose tile ordinals differ, leaving
            one variable to carry both
            (``tiled-ndarray.duplicate-subdivided-axis``), or the template does not
            expand to a distinct URL per tile, so tiles would share a document.
            Each is raised before any fetch, so no ``strategy`` applies. The first
            four are [`validate`][covjson_msgspec.validate] findings, so a clean
            report rules them out ahead of time. The fifth is not, because it is
            checked against the layout rather than the template. Its remaining
            cause does have a finding
            (``tiled-ndarray.url-template-missing-variable``) but does not follow
            from it: an axis subdivided into a single tile breaks that MUST while
            laying out correctly.
        FetchError
            When the ``strategy`` halts on a failure (the default
            [`fail_fast`][covjson_msgspec.fail_fast] halts on the first), chained from
            the underlying fetch exception, or from the
            [`ReferencedDocumentError`][covjson_msgspec.ReferencedDocumentError] for a
            tile document that failed to decode, or that decoded but does not match
            its slot (spec 6.3: a tile's ``dataType`` and ``axisNames`` are those of
            the array, and its ``shape`` is the tile set's ``tileShape``, with
            ``null`` standing for the whole axis and the last tile truncated).

        Examples
        --------
        A two-element array split into two single-element tiles, fetched from a
        ``dict`` of canned documents keyed by URL:

        >>> from covjson_msgspec import encode
        >>> def tile(value):
        ...     arr = NdArray(
        ...         data_type="float", values=(value,), shape=(1,), axis_names=("x",)
        ...     )
        ...     return encode(arr)
        >>> store = {"0.covjson": tile(10.0), "1.covjson": tile(20.0)}
        >>> tiled = TiledNdArray(
        ...     data_type="float",
        ...     axis_names=("x",),
        ...     shape=(2,),
        ...     tile_sets=(TileSet(tile_shape=(1,), url_template="{x}.covjson"),),
        ... )
        >>> tiled.assemble(store.__getitem__).array.values
        (10.0, 20.0)

        With a best-effort strategy and a tile missing from the store, the tiles
        that loaded are assembled (``None`` for the gap) and the failure reported:

        >>> from covjson_msgspec import collect_all
        >>> partial_store = {"0.covjson": tile(10.0)}
        >>> partial = tiled.assemble(partial_store.__getitem__, strategy=collect_all)
        >>> partial.array.values
        (10.0, None)
        >>> [failure.url for failure in partial.failures]
        ['1.covjson']
        """
        from covjson_msgspec.assembly import assemble

        return assemble(self, fetch, tileset, strategy=strategy)

    async def assemble_async(
        self,
        fetch: AsyncFetch,
        tileset: int | None = None,
        *,
        strategy: FailureStrategy[TileFailure] = fail_fast,
    ) -> AssembleReport:
        """Concurrently fetch this array's tiles and stitch them into an `NdArray`.

        The awaitable counterpart of `assemble` with identical semantics
        (including the ``strategy`` best-effort options). Only the fetching
        differs. A tile set is typically dozens or hundreds of independent tiles,
        so fetching them concurrently via `asyncio.gather` is the main win. Every
        tile is fetched before the strategy is applied (concurrency comes before
        early-abort), so even the default [`fail_fast`][covjson_msgspec.fail_fast]
        fetches the whole batch before raising on the first failure.

        Parameters
        ----------
        fetch
            An `AsyncFetch` awaitably mapping a tile's URL to its raw bytes. All
            I/O (and any caching, auth, or retries) lives in this callable. There
            is no built-in concurrency cap. Wrap ``fetch`` in an `asyncio.Semaphore`
            to bound the fan-out (see `resolve_references_async`).
        tileset
            The index of the tile set to use, negative counting from the end.
            See `assemble`.
        strategy
            How to respond to a tile that fails to fetch or decode. See `assemble`.

        Returns
        -------
        AssembleReport
            As for `assemble`: ``report.array`` with ``None`` holes where tiles
            failed under a collecting strategy, and ``report.failures``.

        Raises
        ------
        IndexError
            As for `assemble`: ``tileset`` is out of range.
        ValueError
            As for `assemble`: the tiling cannot be laid out, raised before any
            fetch, so no ``strategy`` applies.
        FetchError
            As for `assemble`: the ``strategy`` halted on a failure.

        Examples
        --------
        >>> import asyncio
        >>> from covjson_msgspec import encode
        >>> def tile(value):
        ...     arr = NdArray(
        ...         data_type="float", values=(value,), shape=(1,), axis_names=("x",)
        ...     )
        ...     return encode(arr)
        >>> store = {"0.covjson": tile(10.0), "1.covjson": tile(20.0)}
        >>> tiled = TiledNdArray(
        ...     data_type="float",
        ...     axis_names=("x",),
        ...     shape=(2,),
        ...     tile_sets=(TileSet(tile_shape=(1,), url_template="{x}.covjson"),),
        ... )
        >>> async def fetch(url):
        ...     return store[url]
        >>> asyncio.run(tiled.assemble_async(fetch)).array.values
        (10.0, 20.0)

        With a best-effort strategy and a tile missing from the store, the tiles
        that loaded are assembled (``None`` for the gap) and the failure reported:

        >>> from covjson_msgspec import collect_all
        >>> async def fetch_partial(url):
        ...     return {"0.covjson": tile(10.0)}[url]
        >>> partial = asyncio.run(
        ...     tiled.assemble_async(fetch_partial, strategy=collect_all)
        ... )
        >>> partial.array.values
        (10.0, None)
        >>> [failure.url for failure in partial.failures]
        ['1.covjson']
        """
        from covjson_msgspec.assembly import assemble_async

        return await assemble_async(self, fetch, tileset, strategy=strategy)

    def _repr_html_(self) -> str:
        """Render an HTML summary of this tiled array for Jupyter.

        Thin delegate to `covjson_msgspec._repr.tiled_ndarray_html`.
        """
        from covjson_msgspec._repr import tiled_ndarray_html

        return tiled_ndarray_html(self)
