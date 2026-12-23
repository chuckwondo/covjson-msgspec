"""Conversions between `NdArray` and NumPy arrays.

[`NdArray.to_numpy`][covjson_msgspec.NdArray.to_numpy] and
[`NdArray.from_numpy`][covjson_msgspec.NdArray.from_numpy] delegate here. The
methods document the conversions and set the defaults of their options.

NumPy is imported inside each function, so importing this module does not require
the ``numpy`` extra.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping
from typing import TYPE_CHECKING, Any, Final, Literal, assert_never

from covjson_msgspec._duration import to_iso_durations
from covjson_msgspec.range import NdArray

if TYPE_CHECKING:
    import numpy.typing as npt

# Raised (as the message) when a numpy bridge method is called without numpy.
_NUMPY_HINT = "NumPy is required for this conversion; install covjson-msgspec[numpy]"


def to_numpy(
    arr: NdArray, *, fill_value: int | None, as_float: bool
) -> npt.NDArray[Any]:
    """Convert ``arr`` to a NumPy array, as `NdArray.to_numpy` documents."""
    try:
        import numpy as np
    except ModuleNotFoundError as exc:  # pragma: no cover - env-dependent
        raise ModuleNotFoundError(_NUMPY_HINT) from exc

    array: npt.NDArray[Any]

    # Each arm passes a concrete type to ``values_as``: a lookup table keyed
    # on ``data_type`` would collapse the projection's static type to
    # ``tuple[None, ...]`` and lose the exhaustiveness ``assert_never`` gives.
    match arr.data_type:
        case "string":
            array = np.array(arr.values_as(str), dtype=object)

        case "integer" if not as_float:
            ints = arr.values_as(int)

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
            array = np.array(arr.values_as(int), dtype=np.float64)

        case "float":
            # NumPy renders None as NaN, so the gaps need no separate pass.
            array = np.array(arr.values_as(float), dtype=np.float64)

        case _:  # pragma: no cover - unreachable exhaustiveness guard
            # Exhaustiveness: a fourth ``dataType`` would fail type checking
            # here until it is handled above. mypy needs this arm to see the
            # gap at all. Basedpyright rejects the ``as`` capture form of it.
            assert_never(arr.data_type)

    # Fail with a clear message rather than numpy's cryptic "cannot reshape
    # array of size N into shape (...)": decoding is permissive, so a value
    # count inconsistent with shape only surfaces here. validate() reports
    # the same mismatch as an ndarray.value-count issue.
    expected = math.prod(arr.shape)

    if array.size != expected:
        msg = (
            f"NdArray has {array.size} value(s) but shape {tuple(arr.shape)} "
            f"needs {expected}; run validate() to locate the mismatch"
        )
        raise ValueError(msg)

    return array.reshape(arr.shape)


def from_numpy(
    array: npt.NDArray[Any],
    axis_names: Iterable[str],
    *,
    data_type: Literal["float", "integer", "string"] | None,
) -> NdArray:
    """Build an `NdArray` from ``array``, as `NdArray.from_numpy` documents."""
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
    values: list[float | int | str | None]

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
    Mapping[
        Literal["float", "integer", "string"], Callable[[Any], float | int | str | None]
    ]
] = {"float": _float_or_none, "integer": int, "string": str}
