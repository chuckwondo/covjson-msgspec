"""The exceptions this library raises: `CovJSONError` and its subclasses.

ADR-0024 decides when a public function raises and when it reports, and which
class each failure raises.
"""

from __future__ import annotations

import enum
from typing import TYPE_CHECKING, Any, Final

from covjson_msgspec.findings import Issue, Severity

if TYPE_CHECKING:
    from covjson_msgspec._best_effort import FetchFailure
    from covjson_msgspec.subset import Label

__all__ = [
    "AxisNotFoundError",
    "CovJSONDecodeError",
    "CovJSONError",
    "CovJSONValidationError",
    "EmptySelectionError",
    "FetchError",
    "LabelNotFoundError",
    "NonNumericAxisError",
    "NotConvertibleError",
    "NotSupportedError",
    "PositionOutOfRangeError",
    "ReferencedDocumentError",
    "TileSetOutOfRangeError",
    "UnresolvedReferenceError",
    "UnsupportedMediaTypeError",
    "ValueOverflowError",
]


class CovJSONError(Exception):
    """The base of every exception this library defines.

    Catch it to handle any failure the library classifies, or catch a subclass for
    one kind. A subclass whose failure a built-in exception already names also
    derives from that built-in (e.g., `ValueError`), so an ``except`` written for
    the built-in keeps catching it.
    """

    def __str__(self) -> str:
        # Listed first in each subclass's bases, so this wins over a built-in's
        # own __str__: KeyError's would quote the message.
        return Exception.__str__(self)

    def __reduce__(self) -> tuple[Any, ...]:
        # The default reduce calls __init__ with the message alone, which fails
        # for a subclass taking keyword-only attributes or guarding its input.
        # Rebuilding from the stored state lets a worker process send it back.
        return (_rebuild, (type(self), self.args, self.__dict__))


class CovJSONValidationError(CovJSONError, ValueError):
    """A document breaks one or more of the rules `validate` checks.

    The error-severity [`Issue`][covjson_msgspec.Issue] records are on ``issues``,
    and the message is the first one's, with a count of the rest. A warning does
    not make a document invalid, so every issue it carries is an error.

    Parameters
    ----------
    issues
        One or more findings, each of error severity.

    Raises
    ------
    ValueError
        If ``issues`` is empty or includes a warning.

    Examples
    --------
    >>> from covjson_msgspec.findings import DomainMissingAxis
    >>> err = CovJSONValidationError(
    ...     (
    ...         DomainMissingAxis(at="/axes/y", domain_type="Grid", axis="y"),
    ...         DomainMissingAxis(at="/axes/t", domain_type="Grid", axis="t"),
    ...     )
    ... )
    >>> str(err)
    "Grid domain requires a 'y' axis (and 1 more)"
    >>> len(err.issues)
    2
    """

    issues: Final[tuple[Issue, ...]]

    def __init__(self, issues: tuple[Issue, ...]) -> None:
        if not issues or any(issue.severity is not Severity.ERROR for issue in issues):
            msg = "CovJSONValidationError requires one or more error-severity issues"
            raise ValueError(msg)

        self.issues = issues
        super().__init__(_summary(issues))


class FetchError(CovJSONError):
    """A best-effort batch halted on a failure.

    The failures collected up to and including the one that halted the batch are
    available on the ``failures`` attribute. The partial result (the documents
    that did load) is deliberately not carried, since halting means "abort, no
    artifact." Use [`collect_all`][covjson_msgspec.collect_all] if you want the
    partial result instead.

    Parameters
    ----------
    failures
        One or more failures, the halting one last.

    Raises
    ------
    ValueError
        If ``failures`` is empty.

    Examples
    --------
    >>> from covjson_msgspec import FailureKind, FetchFailure
    >>> a = FetchFailure(url="a", kind=FailureKind.TRANSIENT, message="boom")
    >>> b = FetchFailure(url="b", kind=FailureKind.UNRECOVERABLE, message="bad")
    >>> err = FetchError((a, b))
    >>> str(err)
    'transient fetching a: boom (and 1 more)'
    >>> len(err.failures)
    2
    """

    failures: Final[tuple[FetchFailure, ...]]

    def __init__(self, failures: tuple[FetchFailure, ...]) -> None:
        if not failures:
            msg = "FetchError requires one or more failures"
            raise ValueError(msg)

        self.failures = failures
        super().__init__(_summary(failures))


class ReferencedDocumentError(CovJSONError, ValueError):
    """A document fetched from a URL is not the CoverageJSON that was expected.

    Raised while resolving a URL reference or assembling a tiled array: either the
    bytes returned for a referenced document are not valid CoverageJSON of the
    expected type, or they decoded but do not meet what the referring document
    requires of them (a tile that does not match its slot). It subclasses
    `ValueError` as well as `CovJSONError` (so ``except ValueError`` keeps
    working), while the dedicated type distinguishes a failure in the *document*
    (it is the wrong thing, so retrying the same URL will not help) from a *fetch*
    failure a caller's own fetcher may raise (which may be transient, and may
    itself be a bare `ValueError`).

    Examples
    --------
    >>> err = ReferencedDocumentError("tile 0 is not an NdArray")
    >>> str(err), isinstance(err, ValueError)
    ('tile 0 is not an NdArray', True)
    """


class CovJSONDecodeError(CovJSONError, ValueError):
    """Input that does not decode to the CoverageJSON type requested.

    The message gives the decoder's reason and where in the input it applies.

    Attributes
    ----------
    code
        Which stage rejected the input.

    Examples
    --------
    >>> err = CovJSONDecodeError(
    ...     "expected an object", code=CovJSONDecodeError.Code.SCHEMA_MISMATCH
    ... )
    >>> err.code
    <Code.SCHEMA_MISMATCH: 'schema-mismatch'>
    """

    class Code(enum.StrEnum):
        """Which stage rejected the input.

        Attributes
        ----------
        MALFORMED_JSON
            The input is not JSON.
        SCHEMA_MISMATCH
            The JSON does not match the requested type's schema, e.g., a required
            member is missing or a value has the wrong JSON type.
        BROKEN_INVARIANT
            The JSON matches the schema, but an object breaks a rule it cannot be
            read without, e.g., a `Unit` with neither a label nor a symbol.
        """

        MALFORMED_JSON = "malformed-json"
        SCHEMA_MISMATCH = "schema-mismatch"
        BROKEN_INVARIANT = "broken-invariant"

    code: Final[CovJSONDecodeError.Code]

    def __init__(self, message: str, *, code: CovJSONDecodeError.Code) -> None:
        self.code = code
        super().__init__(message)


class UnsupportedMediaTypeError(CovJSONError, ValueError):
    """A response whose content type is not CoverageJSON's media type.

    Attributes
    ----------
    content_type
        The content type the response declared.

    Examples
    --------
    >>> print(UnsupportedMediaTypeError(content_type="text/html"))
    content type 'text/html' is not CoverageJSON
    """

    content_type: Final[str]

    def __init__(self, *, content_type: str) -> None:
        self.content_type = content_type
        super().__init__(f"content type {content_type!r} is not CoverageJSON")


class UnresolvedReferenceError(CovJSONError, ValueError):
    """Data an operation needs is a URL reference or tiles, not inline values.

    Attributes
    ----------
    at
        A JSON Pointer (RFC 6901) to the reference.

    Examples
    --------
    >>> print(UnresolvedReferenceError(at="/domain"))
    '/domain' is not inline data; resolve URL references with resolve_references
    and assemble TiledNdArray tiles first
    """

    at: Final[str]

    def __init__(self, *, at: str) -> None:
        self.at = at
        super().__init__(
            f"{at!r} is not inline data; resolve URL references with "
            "resolve_references and assemble TiledNdArray tiles first"
        )


class NotConvertibleError(CovJSONError, ValueError):
    """A valid document, or a value, that the target type or format cannot hold.

    The message gives the detail of the case ``code`` identifies.

    Attributes
    ----------
    code
        Which case the conversion cannot handle.

    Examples
    --------
    >>> err = NotConvertibleError(
    ...     "x is 2-D", code=NotConvertibleError.Code.CURVILINEAR_GRID
    ... )
    >>> err.code
    <Code.CURVILINEAR_GRID: 'curvilinear-grid'>
    """

    class Code(enum.StrEnum):
        """Which case the conversion cannot handle.

        Attributes
        ----------
        POLYGON_GEOMETRY
            A polygon domain or axis, which a table or an array of coordinates
            cannot hold.
        MISSING_XY
            A domain without x and y axes, where its domain type does not require
            them, so there is no geometry to build.
        SHORT_TRAJECTORY
            A trajectory with fewer than two vertices, which a LineString cannot
            hold.
        UNPARSEABLE_TIME
            A time value that the target's date and time type cannot parse.
        TILE_URL_COLLISION
            A conformant URL template that gives two tiles the same URL.
        UNREPRESENTABLE_VALUE
            A value the target type cannot hold, where other values of its type
            would convert: a range value the requested type cannot hold, or an
            array element the given ``dataType`` cannot store. Fixing it means
            fixing the values.
        CURVILINEAR_GRID
            A two-dimensional x or y coordinate, which a CoverageJSON axis cannot
            hold.
        AXIS_COLLISION
            Two dimensions that map to one axis, or two coordinates that claim the
            same role on one dimension.
        NULL_COORDINATE
            A missing value (NaT) in a time coordinate.
        INCOMPATIBLE_DATA_TYPE
            An array dtype with no value the given ``dataType`` can store, e.g.,
            ``timedelta64``, or ``datetime64`` under ``"float"``. Converting the
            array first fixes it.
        RANK_MISMATCH
            Axis names whose count differs from the array's number of dimensions.
        """

        POLYGON_GEOMETRY = "polygon-geometry"
        MISSING_XY = "missing-xy"
        SHORT_TRAJECTORY = "short-trajectory"
        UNPARSEABLE_TIME = "unparseable-time"
        TILE_URL_COLLISION = "tile-url-collision"
        UNREPRESENTABLE_VALUE = "unrepresentable-value"
        CURVILINEAR_GRID = "curvilinear-grid"
        AXIS_COLLISION = "axis-collision"
        NULL_COORDINATE = "null-coordinate"
        INCOMPATIBLE_DATA_TYPE = "incompatible-data-type"
        RANK_MISMATCH = "rank-mismatch"

    code: Final[NotConvertibleError.Code]

    def __init__(self, message: str, *, code: NotConvertibleError.Code) -> None:
        self.code = code
        super().__init__(message)


class ValueOverflowError(CovJSONError, OverflowError):
    """A value too large for the type it is converted to.

    The message leaves out the value, because an overflowing integer can run to
    hundreds of digits.

    Attributes
    ----------
    index
        The value's position in the values.
    value
        The value.
    target
        The type the value is converted to.

    Examples
    --------
    >>> print(ValueOverflowError(index=1, value=2**1024, target="float"))
    value at index 1 is out of range for float
    """

    index: Final[int]
    value: Final[int]
    target: Final[str]

    def __init__(self, *, index: int, value: int, target: str) -> None:
        self.index = index
        self.value = value
        self.target = target
        super().__init__(f"value at index {index} is out of range for {target}")


class LabelNotFoundError(CovJSONError, KeyError):
    """A label that is not among an axis's coordinates.

    Attributes
    ----------
    axis
        The axis's key.
    label
        The label.

    Examples
    --------
    >>> print(LabelNotFoundError(axis="x", label=5))
    label 5 not found on axis 'x'; pass method='nearest' for the closest
    """

    axis: Final[str]
    label: Final[Label]

    def __init__(self, *, axis: str, label: Label) -> None:
        self.axis = axis
        self.label = label
        super().__init__(
            f"label {label!r} not found on axis {axis!r}; "
            "pass method='nearest' for the closest"
        )


class PositionOutOfRangeError(CovJSONError, IndexError):
    """A position past either end of an axis.

    Attributes
    ----------
    axis
        The axis's key.
    index
        The position.
    length
        The axis's number of coordinates.

    Examples
    --------
    >>> print(PositionOutOfRangeError(axis="x", index=5, length=5))
    index 5 is out of bounds for axis 'x' of length 5
    """

    axis: Final[str]
    index: Final[int]
    length: Final[int]

    def __init__(self, *, axis: str, index: int, length: int) -> None:
        self.axis = axis
        self.index = index
        self.length = length
        super().__init__(
            f"index {index} is out of bounds for axis {axis!r} of length {length}"
        )


class TileSetOutOfRangeError(CovJSONError, IndexError):
    """A tileset position past either end of a TiledNdArray's tileSets.

    Attributes
    ----------
    index
        The position.
    length
        The number of tileSets.

    Examples
    --------
    >>> print(TileSetOutOfRangeError(index=3, length=2))
    tileset index 3 is out of range; this TiledNdArray has 2 tileSet(s)
    """

    index: Final[int]
    length: Final[int]

    def __init__(self, *, index: int, length: int) -> None:
        self.index = index
        self.length = length
        super().__init__(
            f"tileset index {index} is out of range; "
            f"this TiledNdArray has {length} tileSet(s)"
        )


class AxisNotFoundError(CovJSONError, ValueError):
    """An axis key the domain does not have.

    Attributes
    ----------
    axis
        The axis key requested.
    axes
        The domain's axis keys.

    Examples
    --------
    >>> print(AxisNotFoundError(axis="z", axes=("x", "y")))
    the domain has no axis 'z'; its axes are ['x', 'y']
    """

    axis: Final[str]
    axes: Final[tuple[str, ...]]

    def __init__(self, *, axis: str, axes: tuple[str, ...]) -> None:
        self.axis = axis
        self.axes = axes
        super().__init__(f"the domain has no axis {axis!r}; its axes are {list(axes)}")


class NonNumericAxisError(CovJSONError, TypeError):
    """A nearest-label selection on an axis whose values are not numbers.

    Attributes
    ----------
    axis
        The axis's key.

    Examples
    --------
    >>> print(NonNumericAxisError(axis="t"))
    method='nearest' needs a numeric axis; 't' is non-numeric
    """

    axis: Final[str]

    def __init__(self, *, axis: str) -> None:
        self.axis = axis
        super().__init__(
            f"method='nearest' needs a numeric axis; {axis!r} is non-numeric"
        )


class EmptySelectionError(CovJSONError, KeyError, IndexError):
    """A selection that leaves an axis with no coordinates.

    A selection by label or by position can leave an axis empty, so it subclasses
    both `KeyError` and `IndexError`.

    Attributes
    ----------
    axis
        The axis's key.

    Examples
    --------
    >>> print(EmptySelectionError(axis="x"))
    the selection leaves axis 'x' with no coordinates; an axis cannot be empty
    """

    axis: Final[str]

    def __init__(self, *, axis: str) -> None:
        self.axis = axis
        super().__init__(
            f"the selection leaves axis {axis!r} with no coordinates; "
            "an axis cannot be empty"
        )


class NotSupportedError(CovJSONError, NotImplementedError):
    """An operation the library does not implement for this input.

    The message gives the detail of the case ``code`` identifies.

    Attributes
    ----------
    code
        Which case is not supported.

    Examples
    --------
    >>> err = NotSupportedError(
    ...     "axis 'p' is a polygon axis", code=NotSupportedError.Code.COMPOSITE_SUBSET
    ... )
    >>> err.code
    <Code.COMPOSITE_SUBSET: 'composite-subset'>
    """

    class Code(enum.StrEnum):
        """Which case is not supported.

        Attributes
        ----------
        COMPOSITE_SUBSET
            Selecting along a tuple or polygon axis.
        """

        COMPOSITE_SUBSET = "composite-subset"

    code: Final[NotSupportedError.Code]

    def __init__(self, message: str, *, code: NotSupportedError.Code) -> None:
        self.code = code
        super().__init__(message)


def _rebuild(
    cls: type[CovJSONError], args: tuple[object, ...], state: dict[str, object]
) -> CovJSONError:
    """Rebuild an unpickled error from its ``args`` and attributes.

    Skips ``__init__`` and its guards, which the error passed when first built.

    Parameters
    ----------
    cls
        The error's class.
    args
        The error's ``args``, its message.
    state
        The error's attributes (its ``__dict__``).

    Returns
    -------
    CovJSONError
        A new instance of ``cls`` with those ``args`` and attributes.

    Examples
    --------
    >>> _rebuild(ReferencedDocumentError, ("tile 0 is not an NdArray",), {})
    ReferencedDocumentError('tile 0 is not an NdArray')
    """
    error = cls.__new__(cls, *args)
    error.__dict__.update(state)
    return error


def _summary(items: tuple[object, ...]) -> str:
    """Summarize a non-empty tuple as its first item and a count of the rest.

    Parameters
    ----------
    items
        One or more items, each with a readable ``str()``.

    Returns
    -------
    str
        The first item's ``str()``, followed by ``" (and N more)"`` when there are
        N more.

    Examples
    --------
    >>> _summary(("first",))
    'first'
    >>> _summary(("first", "second", "third"))
    'first (and 2 more)'
    """
    rest = len(items) - 1
    return str(items[0]) + (f" (and {rest} more)" if rest else "")
