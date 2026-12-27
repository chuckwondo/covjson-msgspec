"""What the CoverageJSON spec says about a domain's coordinates.

Each function here answers one question about them: which identifiers an axis
has, which reference system governs an identifier, which calendar that system
uses, and whether a range has one value per coordinate along an axis.
[`validate`][covjson_msgspec.validate] and the export bridges both read the
answers from this module, so they cannot disagree about a document.

A rule here reports what it finds and leaves the response to its caller:
`validate` turns a mismatch into a finding, while a bridge raises.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from covjson_msgspec.axis import Axis
from covjson_msgspec.domain import Domain
from covjson_msgspec.range import NdArray
from covjson_msgspec.referencing import ResolvedReferenceSystem, TemporalRS

# Calendars whose dates follow the Gregorian rules, so a value on one can be read
# as a real datetime.
STANDARD_CALENDARS = frozenset({"gregorian", "standard", "proleptic_gregorian"})


def calendar_name(calendar: str) -> str:
    """Return the name a temporal RS ``calendar`` value gives its calendar.

    A ``calendar`` is a bare name (``"Gregorian"``) or a URI whose final path
    segment identifies the calendar. The name is that segment, lower-cased, so
    the bare and URI forms of one calendar compare equal. The export bridges and
    `validate` both read a calendar through this, so they agree on which
    calendar a value identifies.

    Parameters
    ----------
    calendar
        A temporal RS ``calendar`` value: a bare name or a URI.

    Returns
    -------
    str
        The final path segment of ``calendar``, lower-cased.

    Examples
    --------
    >>> calendar_name("Gregorian")
    'gregorian'
    >>> calendar_name("http://example.org/calendars/360_day")
    '360_day'
    """
    return calendar.rsplit("/", 1)[-1].lower()


def is_standard_calendar(rs: TemporalRS) -> bool:
    """Whether a temporal system's calendar is one that maps to real datetimes.

    The calendar is matched by `calendar_name` (its final path segment, lower-cased)
    against `STANDARD_CALENDARS`, so both a bare ``"Gregorian"`` and a URI like
    ``".../calendars/Gregorian"`` are recognized. A non-standard calendar (e.g.
    ``"360_day"``) has no ``datetime64`` representation, and the stdlib
    [`resolve`][covjson_msgspec.temporal.resolve] understands only the Gregorian forms,
    so callers leave those coordinates as ISO strings and skip datetime comparison.

    Parameters
    ----------
    rs
        The temporal reference system whose ``calendar`` is tested.

    Returns
    -------
    bool
        ``True`` when the calendar's final path segment (lower-cased) is one of
        `STANDARD_CALENDARS`.

    Examples
    --------
    >>> from covjson_msgspec.referencing import TemporalRS
    >>> is_standard_calendar(TemporalRS(calendar="Gregorian"))
    True
    >>> is_standard_calendar(
    ...     TemporalRS(calendar="http://example.org/calendars/Gregorian")
    ... )
    True
    >>> is_standard_calendar(TemporalRS(calendar="360_day"))
    False
    """
    return calendar_name(rs.calendar) in STANDARD_CALENDARS


def coordinate_systems(domain: Domain) -> Mapping[str, ResolvedReferenceSystem]:
    """Index a domain's referencing by coordinate identifier.

    Flattens the domain's reference-system connections (each of which ties one or
    more coordinates to a system) into a flat ``coordinate -> system`` lookup, so
    a caller can ask "which system governs ``t``?" in O(1). Each system is
    projected to its typed
    [`ResolvedReferenceSystem`][covjson_msgspec.ResolvedReferenceSystem] variant (via
    [`refine`][covjson_msgspec.ReferenceSystem.refine]), so callers dispatch on
    a precise kind.

    Parameters
    ----------
    domain
        The domain whose [`referencing`][covjson_msgspec.Domain.referencing] is indexed.

    Returns
    -------
    mapping
        Each coordinate identifier mapped to its governing system's typed variant.

    Examples
    --------
    >>> from covjson_msgspec import Axis, Domain, ReferenceSystem
    >>> from covjson_msgspec.referencing import ReferenceSystemConnection
    >>> dom = Domain(
    ...     axes={"t": Axis.listed(("2020-01-01T00:00:00Z",))},
    ...     referencing=[
    ...         ReferenceSystemConnection(
    ...             coordinates=("t",),
    ...             system=ReferenceSystem.temporal(calendar="Gregorian"),
    ...         )
    ...     ],
    ... )
    >>> coordinate_systems(dom)["t"]
    TemporalRS(calendar='Gregorian', time_scale=None)
    """
    return {
        coordinate: connection.system.refine()
        for connection in domain.referencing
        for coordinate in connection.coordinates
    }


def range_axis_mismatch(
    arr: NdArray, domain: Domain, index: int, name: str
) -> tuple[int, int] | None:
    """A range's size along one axis and the domain axis's length, when they differ.

    Spec 6.4 requires a range's ``shape`` to correspond to the domain axes, so the
    range's size along an axis must equal that axis's ``len()``. This is the rule
    with no response attached: [`validate`][covjson_msgspec.validate] reports a
    difference as ``coverage.range-shape-mismatch`` while the xarray bridge raises,
    and both read the comparison here, so the two tiers cannot drift apart.

    An axis the domain does not carry, or a position past the range's ``shape``
    (a rank mismatch, which ``ndarray.shape-rank`` covers), has no size to compare.

    Parameters
    ----------
    arr
        The inline range whose ``shape`` is compared.
    domain
        The coverage's (inline) domain.
    index
        The axis's position in the range's ``axisNames`` / ``shape``.
    name
        The axis name at ``index``.

    Returns
    -------
    tuple of (int, int) or None
        The range size and the domain axis's length, or ``None`` when they agree
        or there is nothing to compare.

    Examples
    --------
    >>> from covjson_msgspec import Axis, Domain, NdArray
    >>> dom = Domain.grid(x=Axis.regular(0.0, 10.0, 3), y=Axis.regular(0.0, 10.0, 2))
    >>> arr = NdArray(data_type="float", values=(1.0,), shape=(9,), axis_names=("x",))
    >>> range_axis_mismatch(arr, dom, 0, "x")
    (9, 3)

    A position past the range's ``shape`` has no size of its own to compare:

    >>> range_axis_mismatch(arr, dom, 1, "x") is None
    True
    """
    if name not in domain.axes or index >= len(arr.shape):
        return None

    domain_size = len(domain.axes[name])

    return None if arr.shape[index] == domain_size else (arr.shape[index], domain_size)


def coordinate_identifiers(axis: Axis, axis_name: str) -> Sequence[str]:
    """The coordinate identifiers an axis carries, with spec 6.1.1's default applied.

    Spec 6.1.1 makes ``coordinates`` optional: "If missing, the member
    ``"coordinates"`` defaults to a one-element array of the axis identifier and
    MUST NOT be included for that default case." The identifier lives in the
    [`axes`][covjson_msgspec.Domain.axes] mapping key rather than on the axis, so
    only a caller holding both can apply the default, which is why this takes
    ``axis_name`` alongside. It is the one place the default is applied: the
    bridges and [`validate`][covjson_msgspec.validate] all read it from here.

    Parameters
    ----------
    axis
        The axis whose coordinate identifiers are wanted.
    axis_name
        The axis's identifier: its key in [`axes`][covjson_msgspec.Domain.axes].

    Returns
    -------
    sequence of str
        ``axis.coordinates`` when present, else the one-element default naming
        the axis itself.

    Examples
    --------
    >>> from covjson_msgspec import Axis
    >>> composite = Axis.tuple_(
    ...     [("2020-01-01T00:00:00Z", 1.0, 2.0)], coordinates=("t", "x", "y")
    ... )
    >>> coordinate_identifiers(composite, "composite")
    ('t', 'x', 'y')

    An axis that omits ``coordinates`` relies on the default, which names the
    axis itself:

    >>> coordinate_identifiers(Axis.listed((1.0, 2.0)), "x")
    ('x',)
    """

    return axis.coordinates if axis.coordinates is not None else (axis_name,)


def primitive_coordinate_identifier(axis: Axis, axis_name: str) -> str:
    """The coordinate identifier of a primitive axis.

    Spec 6.1.1 states, without an RFC 2119 keyword, that for a ``"primitive"``
    axis "there is a single coordinate identifier". It is the axis key unless the
    axis lists another in ``coordinates`` (`coordinate_identifiers` applies the
    default), and a reference system connection names that identifier, not the
    key. A primitive axis that lists more than one identifier does not conform,
    and the first is read.

    Parameters
    ----------
    axis
        The primitive axis.
    axis_name
        The axis's identifier: its key in [`axes`][covjson_msgspec.Domain.axes].

    Returns
    -------
    str
        The first of ``axis.coordinates`` when present, else ``axis_name``.

    Examples
    --------
    >>> from covjson_msgspec import Axis
    >>> primitive_coordinate_identifier(Axis.listed((1.0,)), "x")
    'x'

    An axis may name its coordinate apart from its key:

    >>> renamed = Axis.listed((1.0,), coordinates=("lon",))
    >>> primitive_coordinate_identifier(renamed, "x")
    'lon'

    A nonconformant axis that lists two identifiers yields the first:

    >>> two = Axis.listed((1.0,), coordinates=("a", "b"))
    >>> primitive_coordinate_identifier(two, "x")
    'a'
    """
    return coordinate_identifiers(axis, axis_name)[0]
