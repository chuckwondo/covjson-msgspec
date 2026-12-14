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

import itertools
import math
import traceback
from collections.abc import (
    Callable,
    Collection,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
)
from typing import TYPE_CHECKING, Any, Final, Literal, TypeVar, assert_never, cast

import msgspec
from msgspec import UNSET, UnsetType

from covjson_msgspec._base import CovJSONStruct, JsonLdContext
from covjson_msgspec._best_effort import (
    FailureKind,
    FailureStrategy,
    FetchFailure,
    collect,
    collect_async,
    fail_fast,
)
from covjson_msgspec._duration import to_iso_durations
from covjson_msgspec._fetch import (
    AsyncFetch,
    Fetch,
    fetch_and_decode,
    fetch_and_decode_async,
)
from covjson_msgspec._ndindex import ravel_index, strides
from covjson_msgspec._tiling import (
    duplicate_subdivided_axes,
    expand_url_template,
    non_positive_tile_sizes,
    variables_not_subdivided,
)
from covjson_msgspec.errors import ReferencedDocumentError

if TYPE_CHECKING:
    import numpy.typing as npt

# Raised (as the message) when a numpy bridge method is called without numpy.
_NUMPY_HINT = "NumPy is required for this conversion; install covjson-msgspec[numpy]"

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
        except (OverflowError, SystemError) as exc:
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
        try:
            import numpy as np
        except ModuleNotFoundError as exc:  # pragma: no cover - env-dependent
            raise ModuleNotFoundError(_NUMPY_HINT) from exc

        array: npt.NDArray[Any]

        # Each arm passes a concrete type to ``values_as``: a lookup table keyed
        # on ``data_type`` would collapse the projection's static type to
        # ``tuple[None, ...]`` and lose the exhaustiveness ``assert_never`` gives.
        match self.data_type:
            case "string":
                array = np.array(self.values_as(str), dtype=object)

            case "integer" if not as_float:
                ints = self.values_as(int)

                if any(value is None for value in ints):
                    masked = np.ma.MaskedArray(
                        data=[0 if v is None else v for v in ints],
                        mask=[v is None for v in ints],
                        dtype=np.int64,
                    )

                    if fill_value is not None:
                        masked.fill_value = fill_value

                    array = masked
                else:
                    array = np.array(ints, dtype=np.int64)

            case "integer":
                # Integer values requested as float, per the guard above.
                array = np.array(self.values_as(int), dtype=np.float64)

            case "float":
                # NumPy renders None as NaN, so the gaps need no separate pass.
                array = np.array(self.values_as(float), dtype=np.float64)

            case _:  # pragma: no cover - unreachable exhaustiveness guard
                # Exhaustiveness: a fourth ``dataType`` would fail type checking
                # here until it is handled above. mypy needs this arm to see the
                # gap at all. Basedpyright rejects the ``as`` capture form of it.
                assert_never(self.data_type)

        # Fail with a clear message rather than numpy's cryptic "cannot reshape
        # array of size N into shape (...)": decoding is permissive, so a value
        # count inconsistent with shape only surfaces here. validate() reports
        # the same mismatch as an ndarray.value-count issue.
        expected = math.prod(self.shape)

        if array.size != expected:
            msg = (
                f"NdArray has {array.size} value(s) but shape {tuple(self.shape)} "
                f"needs {expected}; run validate() to locate the mismatch"
            )
            raise ValueError(msg)

        return array.reshape(self.shape)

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
        try:
            import numpy as np
        except ModuleNotFoundError as exc:  # pragma: no cover - env-dependent
            raise ModuleNotFoundError(_NUMPY_HINT) from exc

        # A duration is settled once, here, because two things follow from it:
        # NumPy makes timedelta64 a subtype of np.integer, so the ladder below
        # would otherwise call it "integer" and int() would then raise on the
        # datetime.timedelta its elements yield, and CoverageJSON has no
        # duration type, so "string" is the only dataType that can carry one.
        duration = np.issubdtype(array.dtype, np.timedelta64)

        if duration and data_type not in (None, "string"):
            msg = (
                "a timedelta64 array becomes an ISO 8601 duration string, so "
                f"data_type={data_type!r} cannot represent it; convert the array "
                'first, e.g. array.astype("int64")'
            )
            raise ValueError(msg)

        if data_type is None:
            if duration:
                data_type = "string"
            elif np.issubdtype(array.dtype, np.floating):
                data_type = "float"
            elif np.issubdtype(array.dtype, np.integer):
                data_type = "integer"
            else:
                data_type = "string"

        if len(names := tuple(axis_names)) != array.ndim:
            msg = (
                f"axis_names has {len(names)} name(s) but the array is "
                f"{array.ndim}-dimensional"
            )
            raise ValueError(msg)

        shape = tuple(map(int, array.shape))
        flat = np.ma.getdata(array).reshape(-1)
        mask = np.ma.getmaskarray(array).reshape(-1)

        # A non-finite float has no JSON form, and no integer or meaningful
        # string form either, so it joins masked entries as missing data whatever
        # the data_type. np.isfinite settles a numeric dtype in one call, but it
        # raises on datetime64 and cannot see inside an object array, whose
        # elements have to be tested one at a time.
        if np.issubdtype(flat.dtype, np.number):
            gaps = mask | ~np.isfinite(flat)
        elif flat.dtype.kind == "O":
            # Each element is asked whether it is a non-finite float by trying
            # the conversion, rather than a list of float types being
            # enumerated: only ``np.float64`` subclasses ``float``, so naming
            # types misses the other NumPy precisions. Trying it is also the
            # only honest question, because ``np.timedelta64`` and
            # ``np.datetime64`` both carry a ``__float__`` that raises when it
            # is called. A genuine ``"nan"`` string converts to no float at all,
            # so it stays the value ``str`` should keep.
            gaps = mask | np.array([_is_nonfinite(v) for v in flat], dtype=bool)
        else:
            gaps = mask

        if duration:
            # After the gap mask and never before: numpy.isfinite is what flags
            # NaT, and it can only do that while these are still timedelta64.
            flat = to_iso_durations(flat)

        # ``data_type`` is fixed for the whole array, so resolve the element
        # conversion once rather than re-dispatching on it per value.
        convert = _CONVERTERS[data_type]
        # ``tolist`` converts a whole array to Python scalars in C, which is what
        # ``convert`` does one at a time, but only for some dtypes: ``longdouble``
        # shares kind "f" with ``float64`` yet has no lossless Python float. So
        # ask ``tolist`` on one element, and compare against the type the
        # converter produces, asked of the converter so the two cannot drift
        # apart. An object array is excluded outright: its elements are not
        # homogeneous, so one does not speak for the rest, and ``gaps`` cannot
        # see a NaN in it.
        head: list[object] = flat[:1].tolist()
        values: list[_Scalar | None]

        if (
            flat.dtype.kind != "O"
            and head
            and type(head[0]) is type(convert(0))
            and not gaps.any()
        ):
            values = flat.tolist()
        else:
            values = [
                None if gap or value is None else convert(value)
                for value, gap in zip(flat, gaps, strict=True)
            ]

        return NdArray(
            data_type=data_type,
            values=tuple(values),
            shape=shape,
            axis_names=names,
        )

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
        # Three phases: (1) lay out each tile's URL and offset, (2) fetch, decode,
        # and check every tile through the strategy, (3) place the tiles into the
        # full array. The async variant reuses phases 1 and 3.
        tile_set = self._select_tile_set(tileset)
        layout = _tile_layout(self.shape, self.axis_names, tile_set)

        def fetch_one(
            item: tuple[str, Sequence[int]],
        ) -> tuple[Sequence[int], NdArray]:
            url, offsets = item
            tile = fetch_and_decode(fetch, url, _TILE_DECODER)
            _check_tile(self, tile_set, url, offsets, tile)

            return offsets, tile

        payloads, failures = collect(layout, fetch_one, _tile_failure, strategy)
        array = _assemble_tiles(self.data_type, self.axis_names, self.shape, payloads)

        return AssembleReport(array=array, failures=tuple(failures))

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
        tile_set = self._select_tile_set(tileset)
        layout = _tile_layout(self.shape, self.axis_names, tile_set)

        async def fetch_one(
            item: tuple[str, Sequence[int]],
        ) -> tuple[Sequence[int], NdArray]:
            url, offsets = item
            tile = await fetch_and_decode_async(fetch, url, _TILE_DECODER)
            _check_tile(self, tile_set, url, offsets, tile)

            return offsets, tile

        payloads, failures = await collect_async(
            layout, fetch_one, _tile_failure, strategy
        )
        array = _assemble_tiles(self.data_type, self.axis_names, self.shape, payloads)

        return AssembleReport(array=array, failures=tuple(failures))

    def _select_tile_set(self, tileset: int | None) -> TileSet:
        """Choose the tile set to assemble: the explicit index, else the fewest tiles.

        Shared by `assemble` and `assemble_async`. With ``tileset=None`` the tile
        set partitioning the array into the fewest tiles is chosen (the fewest
        fetches), the first one winning a tie. Otherwise the tile set at that
        index is returned, indexing as a Python sequence does (a negative index
        counts from the end).

        Parameters
        ----------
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
        >>> tiled._select_tile_set(None).url_template  # fewest tiles
        'b/{x}'
        >>> tiled._select_tile_set(0).url_template
        'a/{x}'
        >>> tiled._select_tile_set(-1).url_template  # from the end
        'b/{x}'
        >>> tiled._select_tile_set(-3)
        Traceback (most recent call last):
            ...
        IndexError: tileset index -3 is out of range; this TiledNdArray has 2 tileSet(s)
        """
        if tileset is None:
            # Choosing by fewest tiles counts every tile set, so each needs a
            # defined count. An explicit index counts nothing, so it leaves a
            # sibling tile set's defect alone and only the chosen one is checked,
            # by `_tile_layout`.
            for candidate in self.tile_sets:
                _check_tile_shape(candidate.tile_shape)

            return min(
                self.tile_sets,
                key=lambda candidate: tile_count(self.shape, candidate.tile_shape),
            )

        try:
            # The tuple stays the single source of truth for the valid range
            # (negatives included). The re-raise only improves the message.
            return self.tile_sets[tileset]
        except IndexError:
            msg = (
                f"tileset index {tileset} is out of range; this TiledNdArray "
                f"has {len(self.tile_sets)} tileSet(s)"
            )
            raise IndexError(msg) from None

    def _repr_html_(self) -> str:
        """Render an HTML summary of this tiled array for Jupyter.

        Thin delegate to `covjson_msgspec._repr.tiled_ndarray_html`.
        """
        from covjson_msgspec._repr import tiled_ndarray_html

        return tiled_ndarray_html(self)


# A fetched tile is a standalone NdArray document (the CoverageJSON root union
# decodes one on its own). The decoder is built once and reused.
_TILE_DECODER: Final[msgspec.json.Decoder[NdArray]] = msgspec.json.Decoder(NdArray)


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


def _is_nonfinite(value: Any) -> bool:
    """Whether ``value`` is a float that is not finite.

    The question is asked by attempting the conversion, not by looking for a
    ``__float__`` attribute, because carrying one does not mean calling it
    works: ``numpy.timedelta64`` and ``numpy.datetime64`` both have a
    ``__float__`` that raises. Anything that cannot become a float is not a
    non-finite float, so it survives as a value rather than being read as
    missing data.

    Parameters
    ----------
    value
        Any value at all. Nothing is assumed about it.

    Returns
    -------
    bool
        Whether the value converts to a float that is NaN or an infinity.

    Examples
    --------
    >>> _is_nonfinite(float("nan")), _is_nonfinite(float("inf"))
    (True, True)
    >>> _is_nonfinite(1.5), _is_nonfinite(None)
    (False, False)

    A ``"nan"`` string is a string, and a duration is a duration:

    >>> import numpy as np
    >>> _is_nonfinite("nan"), _is_nonfinite(np.timedelta64(1, "D"))
    (False, False)
    """
    try:
        return not math.isfinite(value)
    except TypeError:
        return False


def _float_or_none(value: Any) -> float | None:
    """Convert ``value`` to a float, or to ``None`` if it is not finite.

    NaN and the infinities have no JSON form, so they are missing data. The check
    is on the *converted* value rather than on the source array, which is what
    lets it see a NaN sitting inside an object-dtype array (`numpy.isfinite`
    cannot).

    Parameters
    ----------
    value
        Any value ``float`` accepts.

    Returns
    -------
    float or None
        The value as a float, or ``None`` when that float is not finite.

    Examples
    --------
    >>> _float_or_none(1.5)
    1.5
    >>> _float_or_none("2.5")
    2.5
    >>> print(_float_or_none(float("nan")), _float_or_none(float("inf")))
    None None
    """
    return number if math.isfinite(number := float(value)) else None


# The Python conversion each ``dataType`` names, for building values from a
# foreign source. Spelling the key type keeps a fourth ``dataType`` a type error
# at the lookup rather than a runtime KeyError.
_CONVERTERS: Final[
    Mapping[Literal["float", "integer", "string"], Callable[[Any], _Scalar | None]]
] = {"float": _float_or_none, "integer": int, "string": str}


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

    return expand_url_template(tile_set.url_template, variables)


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
    values: list[_Scalar | None] = [None] * math.prod(array_shape)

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
        message="".join(traceback.format_exception_only(exc)).rstrip("\n"),
    )
