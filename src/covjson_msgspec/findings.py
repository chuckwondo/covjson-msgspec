"""The validation findings: `Severity`, one struct per finding kind, and `Issue`."""

from __future__ import annotations

import enum
from typing import Literal, cast

import msgspec

# Spec 6.1.1's compact-notation members, in the order the section lists them.
RegularAxisMember = Literal["start", "stop", "num"]


class Severity(enum.StrEnum):
    """How serious a validation `Issue` is."""

    ERROR = "error"
    WARNING = "warning"


class _Issue(
    msgspec.Struct, frozen=True, kw_only=True, omit_defaults=True, tag_field="code"
):
    """Shared base for every validation finding (private, not a union member).

    Each concrete finding is a frozen struct subclassing this base and pinning a
    msgspec ``tag``: its stable, machine-readable ``code``
    (``"domain.missing-axis"``). The base supplies the two fields every finding
    carries (``at`` and ``severity``), the `code` accessor, and the
    ``tag_field="code"`` config that makes `Issue` a *tagged union*: a report
    encodes to a machine-readable form and each finding decodes back to its exact
    concrete variant (the ``code`` field is the discriminant).

    Consumers have two matching styles, and the split is the whole point:

    * Reach for the **type** (``match`` / ``isinstance``) for anything the type
      checker should verify: exhaustiveness via [`assert_never`][typing.assert_never],
      reading a variant's typed payload (``issue.code == ...`` does *not* narrow the
      type), and refactor-safety.
    * Reach for **`code`** only for stringly work that leaves the type system:
      aggregating (``Counter(i.code for i in issues)``), logging, the wire tag,
      or a loose ``code == "domain.missing-axis"`` match by a consumer that never
      imports the variant classes.

    Attributes
    ----------
    at
        A JSON Pointer (RFC 6901) to the offending location, built by `validate`.
    severity
        `Severity.ERROR` (the default) or `Severity.WARNING`. An error finding
        omits this on the wire (the base sets ``omit_defaults``), so a report
        reader treats an absent ``severity`` as ``error``.

    Examples
    --------
    Aggregate by kind with the string ``code`` (work that leaves the types):

    >>> from covjson_msgspec import Axis, Domain, ValidationReport, validate
    >>> dom = Domain(axes={"x": Axis.listed((1.0,))}, domain_type="Grid")
    >>> sorted(i.code for i in validate(dom).issues)
    ['domain.missing-axis', 'domain.missing-referencing']

    Narrow with the type to read a variant's typed payload (the string ``code``
    cannot do this: it does not tell the checker which variant you hold):

    >>> issue = validate(dom).issues[0]
    >>> issue.axis if isinstance(issue, DomainMissingAxis) else None
    'y'

    A report round-trips through JSON, the ``code`` tag selecting each finding's
    concrete variant on decode:

    >>> import msgspec
    >>> report = validate(dom)
    >>> restored = msgspec.json.decode(
    ...     msgspec.json.encode(report), type=ValidationReport
    ... )
    >>> [type(i).__name__ for i in restored.issues]
    ['DomainMissingAxis', 'DomainMissingReferencing']
    """

    at: str
    severity: Severity = Severity.ERROR

    @property
    def code(self) -> str:
        """The stable string discriminant for this finding kind (the ``tag``)."""
        return cast("str", type(self).__struct_config__.tag)

    def __str__(self) -> str:
        raise NotImplementedError


class DomainMissingAxis(_Issue, frozen=True, tag="domain.missing-axis"):
    """A required axis for the domain's type is absent."""

    domain_type: str
    axis: str

    def __str__(self) -> str:
        return f"{self.domain_type} domain requires a {self.axis!r} axis"


class DomainAxisNotSingle(_Issue, frozen=True, tag="domain.axis-not-single"):
    """An axis the domain type requires to be single-valued carries several."""

    domain_type: str
    axis: str

    def __str__(self) -> str:
        return f"{self.domain_type} domain requires a single {self.axis!r} value"


class DomainCompositeDataType(_Issue, frozen=True, tag="domain.composite-data-type"):
    """The ``composite`` axis declares the wrong ``dataType`` for the domain type."""

    domain_type: str
    expected: Literal["tuple", "polygon"]

    def __str__(self) -> str:
        return f"{self.domain_type} domain requires a {self.expected!r} composite axis"


class DomainCompositeCoordinates(
    _Issue, frozen=True, tag="domain.composite-coordinates"
):
    """The ``composite`` axis's coordinate identifiers are wrong for the type.

    The Common Domain Types spec fixes each composite type's coordinate
    identifiers (Section is ``["t","x","y"]``), offering alternatives for some
    (Trajectory is ``["t","x","y","z"]`` or ``["t","x","y"]``). ``expected``
    carries every allowed ordering. ``actual`` echoes what was found.
    """

    domain_type: str
    expected: tuple[tuple[str, ...], ...]
    actual: tuple[str, ...]

    def __str__(self) -> str:
        allowed = " or ".join(str(list(option)) for option in self.expected)
        return (
            f"{self.domain_type} domain composite axis requires coordinate "
            f"identifiers {allowed}, but got {list(self.actual)}"
        )


class DomainCompositeOrdering(_Issue, frozen=True, tag="domain.composite-ordering"):
    """The ``composite`` axis's values break the order of their ``t`` coordinate.

    Common Domain Types Sections 2.7 (Trajectory) and 2.8 (Section) state, with
    an RFC 2119 keyword: "The value ordering of the axis `"composite"` MUST
    follow the ordering of its `"t"` coordinate as defined in the corresponding
    reference system." So this is an error (per ADR-0002). Unlike Spec 6.1.1,
    the sentence does not say "increasing or decreasing". It is read the same
    way, because this error aborts ``validate(mode="raise")`` and the text does
    not rule out a trajectory that runs backwards in time (ADR-0011, Amendment
    (#193)). So only a change of direction is a break, and ``at`` points at the
    ``t`` component of the value where it happens.

    The domain type's `DomainTypeRule.composite_ordered_by` selects the
    coordinate, carried here as ``ordered_by``. The `validate`
    ``axis_order_checker`` that governs a primitive axis decides the order.
    """

    domain_type: str
    ordered_by: str

    def __str__(self) -> str:
        return (
            f"{self.domain_type} domain composite axis values must follow the "
            f"ordering of their {self.ordered_by!r} coordinate"
        )


class DomainExtraAxisNotSingle(_Issue, frozen=True, tag="domain.extra-axis-not-single"):
    """A surplus axis outside the domain type's set is multi-valued (MUST be single)."""

    domain_type: str
    axis: str

    def __str__(self) -> str:
        return (
            f"{self.domain_type} domain may only add single-valued axes, "
            f"but {self.axis!r} has multiple values"
        )


class DomainDuplicateCoordinate(_Issue, frozen=True, tag="domain.duplicate-coordinate"):
    """One coordinate identifier is defined more than once across a domain's axes.

    Spec 6.1.1 states it with an RFC 2119 keyword: "A coordinate identifier
    SHALL NOT be defined more than once in all axis objects of a domain
    object." The rule counts definitions, so one axis can violate it alone.
    [RFC 2119](https://www.rfc-editor.org/rfc/rfc2119) section 2 defines
    "MUST NOT" as: "This phrase, or the phrase 'SHALL NOT', mean that the
    definition is an absolute prohibition of the specification", so this is an
    error rather than a warning (per ADR-0002).

    Identifiers are resolved through `coordinate_identifiers`, so an axis
    omitting ``coordinates`` contributes the section's default, its own
    [`axes`][covjson_msgspec.Domain.axes] key. Two axes cannot collide by
    default alone (object keys are unique), so at least one collides by writing
    ``coordinates`` explicitly.

    ``definitions`` holds one axis key per definition, not per distinct axis,
    because the section scopes the rule to "all axis objects" rather than to
    pairs of them. A ``"tuple"`` axis keyed ``"composite"`` whose
    ``coordinates`` reads ``["x", "x"]`` defines ``x`` twice on its own, so it
    yields ``("composite", "composite")``. Naming the field for the axes would
    assert two of them where there is one.

    The rule is intrinsic to a domain, so nothing gates it: no ``domainType`` is
    required (Spec 6.1 only RECOMMENDS one), and no other finding suppresses it.
    ``axis.coordinates-not-omitted`` is independent, since an axis keyed ``"x"``
    writing ``coordinates: ["x"]`` restates its default yet still defines ``x``
    exactly once.
    """

    coordinate: str
    definitions: tuple[str, ...]

    def __str__(self) -> str:
        return (
            f"coordinate identifier {self.coordinate!r} is defined "
            f"{len(self.definitions)} times (by {list(self.definitions)}), but "
            f"must not be defined more than once"
        )


class DomainCoordinateNotReferenced(
    _Issue, frozen=True, tag="domain.coordinate-not-referenced"
):
    """A reserved coordinate is not listed by any referencing connection.

    Common Domain Types Section 2 states, with RFC 2119 keywords, that ``x``,
    ``y``, and ``z`` "MUST be referenced by a spatial coordinate reference
    system", and that ``t`` "MUST refer to temporal coordinates and be
    referenced by a temporal reference system". So this is an error (per
    ADR-0002). `DomainCoordinateReferencingKind` explains which system types
    each coordinate accepts and which domain types are checked.
    ``expected_types`` contains the types ``coordinate`` accepts.

    ``at`` points at the definition of the coordinate: the axis, when it omits
    ``coordinates`` and so defines its own key, else the entry in the axis's
    ``coordinates``. An identifier defined more than once (which
    ``domain.duplicate-coordinate`` also reports) is flagged at each definition.

    A domain without ``referencing`` gets ``domain.missing-referencing``
    instead, rather than one finding per reserved coordinate.
    """

    domain_type: str
    coordinate: str
    expected_types: tuple[str, ...]

    def __str__(self) -> str:
        return (
            f"{self.domain_type} domain requires coordinate {self.coordinate!r} "
            f"to be referenced by {' or '.join(self.expected_types)}, but no "
            f"referencing connection lists it"
        )


class DomainMissingReferencing(_Issue, frozen=True, tag="domain.missing-referencing"):
    """The domain carries no ``referencing`` in scope."""

    def __str__(self) -> str:
        return "domain must have a 'referencing' member"


class DomainCoordinateReferencingKind(
    _Issue, frozen=True, tag="domain.coordinate-referencing-kind"
):
    """A reserved coordinate is referenced by a system of the wrong kind.

    Common Domain Types Section 2 states, with RFC 2119 keywords: "The axis and
    coordinate identifiers `"x"` and `"y"` MUST refer to horizontal spatial
    coordinates, `"z"` to vertical spatial coordinates, and all of `"x"`,
    `"y"`, and `"z"` MUST be referenced by a spatial coordinate reference
    system." and "The axis and coordinate identifier `"t"` MUST refer to
    temporal coordinates and be referenced by a temporal reference system." So
    this is an error (per ADR-0002).

    Which spatial CRS types are horizontal or vertical is entailed by Spec 5.1,
    which describes each kind without a keyword. A geographic CRS has
    "coordinate axes of geodetic longitude and geodetic latitude, and perhaps
    height above the ellipsoid" (5.1.1), a projected CRS uses "two coordinates
    to denote positions on a Cartesian plane" (5.1.2), and a vertical CRS uses
    "a single coordinate to denote some measure of height or depth" (5.1.3). So
    ``x`` and ``y`` accept a GeographicCRS or a ProjectedCRS, ``z`` accepts a
    GeographicCRS or a VerticalCRS, and ``t`` accepts a TemporalRS.
    ``expected_types`` contains the types ``coordinate`` accepts, and
    ``system_type`` the stored ``type`` of the system that references it.

    Section 2 scopes these rules, without a keyword, with "Requirements for all
    domain types defined in this specification:", so `validate` checks a
    domain whose effective type has an entry in
    [`DOMAIN_TYPE_RULES`][covjson_msgspec.DOMAIN_TYPE_RULES]. A custom type that
    a caller registers there gets the same check. That goes beyond the
    section's scope by this library's choice, the same opt-in that
    `DomainTypeRule.composite_ordered_by` offers.

    A system's kind comes from its stored ``type``, so a TemporalRS without a
    ``calendar`` is still temporal, although
    [`refine`][covjson_msgspec.ReferenceSystem.refine] projects it to
    [`OpaqueRS`][covjson_msgspec.OpaqueRS]. Spec 7.2 states that "Custom types
    MAY be used with" a reference system's ``"type"``, and the library cannot
    know a custom type's kind, so a custom type is never flagged. Flagging it
    would abort ``validate(mode="raise")`` on a document that may conform, the
    reasoning ADR-0011 applies to ordering.

    ``at`` points at the entry in a connection's ``coordinates`` that lists the
    coordinate, because the fix goes there: move the coordinate to a
    connection of the right kind, or change the system. The connection states
    what references the coordinate, so the check applies whether or not an
    axis defines it.

    Each entry is judged on its own, so a second connection of the right kind
    does not excuse a wrong one. Spec 6.1.2 states, without a keyword, that a
    connection links axis values to a reference system "to be able to interpret
    those values". So a TemporalRS connection that lists ``x`` interprets ``x``
    as temporal, contradicting Section 2's "MUST refer to horizontal spatial
    coordinates" whatever else lists ``x``. The finding is entailed by those two
    statements rather than stated by either.
    """

    domain_type: str
    coordinate: str
    expected_types: tuple[str, ...]
    system_type: str

    def __str__(self) -> str:
        return (
            f"{self.domain_type} domain requires coordinate {self.coordinate!r} "
            f"to be referenced by {' or '.join(self.expected_types)}, but it is "
            f"referenced by {self.system_type}"
        )


class DomainMissingDomainType(_Issue, frozen=True, tag="domain.missing-domain-type"):
    """The domain declares no ``domainType`` and none is inherited in scope.

    Spec 6.1 RECOMMENDS a domain object carry ``domainType`` for
    interoperability, so this is a warning, not an error (per ADR-0002). The
    effective type may be supplied by the domain itself, a coverage's own
    ``domainType``, or a collection's. This fires only when none is in scope.
    """

    severity: Severity = Severity.WARNING

    def __str__(self) -> str:
        return "domain should have a 'domainType' member"


class AxisNotMonotonic(_Issue, frozen=True, tag="axis.not-monotonic"):
    """A primitive axis's ``values`` are not ordered monotonically.

    Spec 6.1.1 (Axis Objects): when an axis is ``primitive`` and its reference
    system defines a natural ordering, its ``values`` MUST be ordered
    monotonically (increasing or decreasing), so this is an error (per ADR-0002).
    Which systems order, and whether equal-adjacent values are permitted, is the
    default policy of `require_monotonic`, replaceable via `validate`'s
    ``axis_order_checker``. A custom dataType is never reported: 6.1.1 grants only
    "Custom values MAY be used" and states no ordering for one, so no MUST
    constrains it.
    """

    axis: str

    def __str__(self) -> str:
        return f"axis {self.axis!r} values must be ordered monotonically"


class AxisCompositeValueShape(_Issue, frozen=True, tag="axis.composite-value-shape"):
    """A composite axis's value is not the array its ``dataType`` demands.

    Spec 6.1.1 (Axis Objects): for ``"tuple"``, each axis value MUST be "an array
    of fixed size of primitive values in a defined order". For ``"polygon"``, "a
    GeoJSON Polygon coordinate array". A value that is not an array at all
    violates either MUST, so this is an error (per ADR-0002).

    Decode cannot catch it: [`AxisValue`][covjson_msgspec.axis.AxisValue] is one union
    serving primitive and composite axes alike, so nothing in the type ties a value's
    shape to the axis's ``dataType``. A custom dataType is never reported: 6.1.1
    grants only "Custom values MAY be used" and defines no value structure for
    one, so no MUST constrains it.
    """

    axis: str
    data_type: Literal["tuple", "polygon"]

    def __str__(self) -> str:
        shape = (
            "an array of primitive values"
            if self.data_type == "tuple"
            else "a GeoJSON Polygon coordinate array"
        )

        return (
            f"axis {self.axis!r} is {self.data_type!r}, so each value must be {shape}"
        )


class AxisCompositeArity(_Issue, frozen=True, tag="axis.composite-arity"):
    """A ``"tuple"`` axis's values do not match its coordinate identifier count.

    Spec 6.1.1 (Axis Objects): for ``"tuple"``, "the tuple size corresponds to the
    number of coordinate identifiers", so a mismatch violates a MUST and is an
    error (per ADR-0002). Left unreported, the bridges zip each tuple against the
    identifiers and silently drop every surplus component.

    The identifier count is the *resolved* one
    (`coordinate_identifiers`), which a composite axis
    always supplies explicitly (ADR-0019).

    ``"polygon"`` is deliberately outside this rule: its ``coordinates`` give "the
    order of coordinates" *within* each GeoJSON position, so a polygon value's
    length is its ring count and bears no relation to the identifier count. The
    position-length rule a polygon does obey lives in `AxisPolygonPositionArity`.
    """

    axis: str
    expected: int
    got: int

    def __str__(self) -> str:
        return (
            f"axis {self.axis!r} has {self.got}-tuple values but "
            f"{self.expected} coordinate identifiers"
        )


class AxisPolygonPositionArity(_Issue, frozen=True, tag="axis.polygon-position-arity"):
    """A ``"polygon"`` axis position's length differs from its coordinate count.

    Spec 6.1.1 (Axis Objects): for ``"polygon"``, each value is a GeoJSON Polygon
    coordinate array "where the order of coordinates is given by the
    ``"coordinates"`` array", so a position's components *are* those coordinates and
    its length MUST equal the coordinate identifier count. A mismatch violates that
    MUST and is an error (per ADR-0002). This is the ``"polygon"`` twin of
    `AxisCompositeArity`: a tuple's arity is its value length (depth 1), a polygon's
    is its *position* length (depth 3).

    Left unreported, the geo bridge indexes each position by coordinate name, so a
    position shorter than the identifiers raises an ``IndexError`` and a longer one
    silently drops the surplus components. The identifier count is the *resolved*
    one (`coordinate_identifiers`).
    """

    axis: str
    expected: int
    got: int

    def __str__(self) -> str:
        return (
            f"axis {self.axis!r} polygon position has {self.got} components but "
            f"{self.expected} coordinate identifiers"
        )


class AxisPolygonRingTooShort(_Issue, frozen=True, tag="axis.polygon-ring-too-short"):
    """A ``"polygon"`` axis ring has fewer than the four positions a ring needs.

    Common Domain Types 2.9 states it directly, as a definition rather than with a
    keyword: "A LinearRing is an array of 4 or more ``[x,y]`` arrays". The same rule
    reaches it the long way round, since spec 6.1.1 defers to GeoJSON for a polygon
    value's structure and RFC 7946 (section 3.1.6) defines a linear ring as "a
    closed LineString with four or more positions". A ring with fewer is not a
    linear ring, so it fails to be a GeoJSON Polygon at all: an error (per
    ADR-0002), the same "fails to be the thing" shape as `AxisBoundsLength`.

    The geo bridge tolerates some of these (shapely auto-closes a three-position
    ring) but rejects a ring of two, so the rule is a spec-conformance check that
    also heads off the ``ValueError`` shapely raises for a degenerate ring.
    """

    axis: str
    got: int

    def __str__(self) -> str:
        return (
            f"axis {self.axis!r} polygon ring has {self.got} positions but "
            "a linear ring needs four or more"
        )


class AxisPolygonRingNotClosed(_Issue, frozen=True, tag="axis.polygon-ring-not-closed"):
    """A ``"polygon"`` axis ring's first and last positions are not identical.

    Common Domain Types 2.9 states it directly, as a definition rather than with a
    keyword: "The first and last ``[x,y]`` elements are identical." The same rule
    reaches it the long way round, since spec 6.1.1 defers to GeoJSON for a polygon
    value's structure and RFC 7946 (section 3.1.6) requires a linear ring to be
    closed: "The first and last positions are equivalent, and they MUST contain
    identical values." A ring whose first and last positions differ violates that
    MUST and is an error (per ADR-0002).

    The geo bridge silently repairs this (shapely auto-closes the ring), so nothing
    downstream breaks: the rule is a pure spec-conformance check.
    """

    axis: str

    def __str__(self) -> str:
        return (
            f"axis {self.axis!r} polygon ring is not closed: its first and last "
            "positions must be identical"
        )


class AxisBoundsLength(_Issue, frozen=True, tag="axis.bounds-length"):
    """An axis's ``bounds`` array is not twice the axis length.

    Spec 6.1.1 (Axis Objects): "An axis object MAY have axis value bounds defined
    in the member ``"bounds"`` where the value is an array of values of length
    ``len*2`` with ``len`` being the length of the ``"values"`` array." The MAY
    governs whether ``bounds`` is *present*. Once present, the spec *defines* its
    length (two per axis value, a lower and an upper), so a wrong-length array
    fails to be a bounds array at all. There is nothing to interpret and the one
    repair is to drop it, which makes it an error (per ADR-0002), exactly as
    `Axis.__post_init__` rejects an empty ``values`` on the equally keyword-free
    "The value of ``"values"`` is a non-empty array of axis values".

    The length is stated over ``values``, and the regular (``start`` / ``stop`` /
    ``num``) form inherits it by derivation: a regular axis has no ``values``
    array, so ``len`` is read as ``num`` (the axis length), making the expected
    length ``2 * num``. That reading is a sound derivation, not 6.1.1 text, and
    the code labels it as derived rather than presenting it as spec wording.
    """

    axis: str
    expected: int
    got: int

    def __str__(self) -> str:
        return (
            f"axis {self.axis!r} has {self.got} bounds but must have "
            f"{self.expected} (two per axis value)"
        )


class AxisFormConflict(_Issue, frozen=True, tag="axis.form-conflict"):
    """An axis carries ``values`` alongside part or all of the regular form.

    Spec 6.1.1 (Axis Objects) requires "either a ``"values"`` member or, as a
    compact notation for a regularly spaced numeric axis, all the members
    ``"start"``, ``"stop"``, and ``"num"``". It never says "exactly one", and
    never says which form wins when both are present, so exclusivity is entailed
    rather than stated. Three things the section does say entail it: the triple
    is introduced "as a compact notation for a regularly spaced numeric axis",
    i.e. an alternative encoding of the same content. The elements of
    ``"values"`` "MAY be reconstructed with the formula ..." and, for ``num`` of
    1, ``"values"`` "is ``[start]``", both of which presuppose ``values`` is
    absent and derivable, and it supplies no tiebreak for a document carrying
    both inconsistently, which a specification permitting both would have to.

    An axis carrying both stays readable, since
    [`coordinate_values`][covjson_msgspec.Axis.coordinate_values] takes
    ``values``, so it is reported here rather than rejected at construction
    (ADR-0023).

    It is an error rather than a warning because of one shape in the class: a
    *complete* triple that contradicts ``values`` is not interoperable, since
    the JavaScript reference reader materializes the triple and discards
    ``values`` while this library and covjson-pydantic keep ``values``, so the
    same document is read as different data. The other mixed shapes (a partial
    triple, or a complete one that reproduces ``values``) are read identically
    by all three. Telling them apart means reconstructing the triple and
    comparing floats, which this O(1) check cannot do, so the whole class is
    reported at error severity (ADR-0002, ADR-0023).
    """

    axis: str
    members: tuple[RegularAxisMember, ...]

    def __str__(self) -> str:
        listed = ", ".join(f"`{member}`" for member in self.members)

        return (
            f"axis {self.axis!r} carries `values` and {listed}; "
            f"use one form or the other"
        )


class AxisCoordinatesNotOmitted(
    _Issue, frozen=True, tag="axis.coordinates-not-omitted"
):
    """An axis includes default ``coordinates`` explicitly. The default MUST be
    omitted (left implicit).

    An axis's ``coordinates`` member names the coordinate identifiers for its
    values. Spec 6.1.1 (Axis Objects) makes it optional: when absent it defaults to
    a one-element array holding the axis's own identifier (its key in the
    [`axes`][covjson_msgspec.Domain.axes] mapping), and MUST NOT be written out for
    that default case. So an axis at key ``"x"`` may write ``coordinates: ["y"]`` or
    omit the member, but ``coordinates: ["x"]`` restates the default and is
    forbidden. That is a MUST NOT, so this is an error (per ADR-0002).

    The rule covers every axis except the composite ``"tuple"`` and ``"polygon"``
    types, which are excluded for two different reasons. A ``"polygon"`` value is a
    GeoJSON coordinate array whose positions hold at least two components, so its
    ``coordinates`` structurally cannot be the one-element default: a
    single-identifier polygon cannot be constructed at all (ADR-0019). A
    ``"tuple"`` is subtler, since a one-wide tuple could carry a one-element
    ``coordinates``. §6.1.1 leaves it ambiguous whether a composite axis's
    ``coordinates`` is required (its size defines the tuple width) or defaultable
    like a primitive's. ADR-0019 settles it as required at construction, so a
    composite axis has no default case to restate and is excluded. A
    ``primitive`` axis and a custom-``dataType`` axis both can carry a one-element
    ``coordinates``, and §6.1.1 states the default generally, so both are in scope.

    Neither decode nor [`Axis`][covjson_msgspec.Axis] construction can catch it: the
    identifier is the ``axes`` key, not a field on the axis, so an axis alone does
    not know its own name. The builders do not see the key either, so ``encode`` can
    emit the violation. Consistent with the permissive core, the library reports it
    rather than rewriting the axis at construction time.
    """

    axis: str

    def __str__(self) -> str:
        return (
            f"axis {self.axis!r} must omit coordinates [{self.axis!r}], "
            "which equals the default"
        )


class TemporalMissingCalendar(_Issue, frozen=True, tag="temporal.missing-calendar"):
    """A temporal RS carries no ``calendar``.

    Spec 5.2: a temporal RS object MUST have a ``calendar`` member
    (``"Gregorian"`` or a URI), so this is an error (per ADR-0002). Decode stays
    permissive: a temporal system missing ``calendar`` still loads and refines
    to [`OpaqueRS`][covjson_msgspec.OpaqueRS], and this check reports it.
    """

    def __str__(self) -> str:
        return "temporal reference system must have a 'calendar' member"


class TemporalGregorianCalendarForm(
    _Issue, frozen=True, tag="temporal.gregorian-calendar-form"
):
    """A temporal RS writes the Gregorian calendar other than as ``"Gregorian"``.

    Spec 5.2 states it with MUST: "If the Gregorian calender is used, then
    ``"calendar"`` MUST have the value ``"Gregorian"`` and cannot be a URI." So this
    is an error (per ADR-0002). A calendar counts as Gregorian when its final path
    segment, lower-cased, is ``"gregorian"``, the reading the export bridges use to
    recognize it. So both ``"gregorian"`` and ``".../calendars/Gregorian"`` are
    reported. CF's ``"standard"`` and ``"proleptic_gregorian"`` are not, because
    the check does not map another vocabulary onto the spec's name for the
    calendar.
    """

    calendar: str

    def __str__(self) -> str:
        return f"Gregorian calendar must be written 'Gregorian', not {self.calendar!r}"


class TemporalTimeScaleNotOmitted(
    _Issue, frozen=True, tag="temporal.time-scale-not-omitted"
):
    """A temporal RS states the UTC time scale, which it must omit.

    Spec 5.2 states it with MUST: "If the time scale is UTC, the ``"timeScale"``
    member MUST be omitted." So this is an error (per ADR-0002). The spec identifies
    UTC by the URI ``http://www.opengis.net/def/trs/BIPM/0/UTC`` alone, so exactly
    that value is reported.
    """

    def __str__(self) -> str:
        return "temporal reference system must omit 'timeScale' when it is UTC"


class IdentifierMissingTargetConcept(
    _Issue, frozen=True, tag="identifier.missing-target-concept"
):
    """An identifier RS carries no ``targetConcept``.

    Spec 5.3: an identifier RS object MUST have a ``targetConcept`` member, so
    this is an error (per ADR-0002). Decode stays permissive: an identifier
    system missing ``targetConcept`` still loads and refines to
    [`OpaqueRS`][covjson_msgspec.OpaqueRS], and this check reports it.
    """

    def __str__(self) -> str:
        return "identifier reference system must have a 'targetConcept' member"


class NdArrayShapeRank(_Issue, frozen=True, tag="ndarray.shape-rank"):
    """An `NdArray`'s ``shape`` and ``axisNames`` differ in length.

    Spec 6.2 states it outright: ``axisNames`` is "a string array of the same
    length as ``"shape"``".
    """

    def __str__(self) -> str:
        return "shape and axisNames must have the same length"


class NdArrayValueCount(_Issue, frozen=True, tag="ndarray.value-count"):
    """An `NdArray`'s value count disagrees with the product of its ``shape``.

    Spec 6.2 never states the count. It is entailed by the encoding the section
    does define: an NdArray "represents a multidimensional (>= 0D) array ...
    encoded as a flat one-dimensional array in row-major order", and such an
    encoding of a ``shape`` holds exactly ``prod(shape)`` elements.
    """

    expected: int
    shape: tuple[int, ...]
    got: int

    def __str__(self) -> str:
        return (
            f"expected {self.expected} value(s) for shape {self.shape}, got {self.got}"
        )


class TiledNdArrayShapeRank(_Issue, frozen=True, tag="tiled-ndarray.shape-rank"):
    """A `TiledNdArray`'s ``shape`` and ``axisNames`` differ in length.

    Spec 6.3, as for `NdArray`: ``axisNames`` is "a string array of the same
    length as ``"shape"``".
    """

    def __str__(self) -> str:
        return "shape and axisNames must have the same length"


class TiledNdArrayTileShapeTooLarge(
    _Issue, frozen=True, tag="tiled-ndarray.tile-shape-too-large"
):
    """A ``tileShape`` element exceeds the corresponding ``shape`` element.

    Spec 6.3: each ``tileShape`` element is "either null or an integer lower or
    equal than the corresponding element in ``"shape"``".
    """

    tile_size: int
    axis_size: int

    def __str__(self) -> str:
        return f"tile size {self.tile_size} exceeds axis size {self.axis_size}"


class TiledNdArrayTileShapeNotPositive(
    _Issue, frozen=True, tag="tiled-ndarray.tile-shape-not-positive"
):
    """A ``tileShape`` element is not a positive integer.

    Spec 6.3 says only "integer" for a non-null tile size, so positivity is
    entailed rather than stated: the section's tile-count formula divides the
    axis size by the tile size, which a value of zero or less cannot satisfy.
    """

    tile_size: int

    def __str__(self) -> str:
        return f"tile size {self.tile_size} must be a positive integer"


class TiledNdArrayUrlTemplateMissingVariable(
    _Issue, frozen=True, tag="tiled-ndarray.url-template-missing-variable"
):
    """The ``urlTemplate`` omits a variable for a subdivided axis.

    Spec 6.3: "The URI template MUST contain a variable for each axis name whose
    corresponding element in ``"tileShape"`` is not null."
    """

    axis: str

    def __str__(self) -> str:
        return (
            f"urlTemplate must contain a variable for the subdivided {self.axis!r} axis"
        )


class TiledNdArrayUrlTemplateUnknownVariable(
    _Issue, frozen=True, tag="tiled-ndarray.url-template-unknown-variable"
):
    """The ``urlTemplate`` names a variable that is not a subdivided axis.

    The converse of `TiledNdArrayUrlTemplateMissingVariable`, which spec 6.3 does
    not state: such a variable has no tile ordinal to expand it with, so
    `TiledNdArray.assemble` would raise on it.
    """

    variable: str

    def __str__(self) -> str:
        return (
            f"urlTemplate references {self.variable!r}, which is not a subdivided axis"
        )


class TiledNdArrayDuplicateSubdividedAxis(
    _Issue, frozen=True, tag="tiled-ndarray.duplicate-subdivided-axis"
):
    """A tile set subdivides same-named axes whose tile ordinals can differ.

    Spec 6.3 states no uniqueness rule for ``axisNames``, so this is entailed
    rather than stated. It follows from the same section's ``urlTemplate`` MUST,
    "The URI template MUST contain a variable for each axis name whose
    corresponding element in ``"tileShape"`` is not null", whose next sentence
    fixes that variable's value from *one* axis's ``shape`` and ``tileShape``
    elements. A tile whose two same-named axes sit at different ordinals would
    need one variable to hold both, so the MUST is unsatisfiable rather than
    merely unmet, which is what makes this an error: no edit to the
    ``urlTemplate`` can settle it.

    Reported per tile set, since the ``tileShape`` decides both which axes are
    subdivided and how many tiles each yields. Same-named axes that each yield a
    single tile share the ordinal ``0``, so one variable holds them all and the
    document conforms.
    """

    axis: str
    axis_indices: tuple[int, ...]

    def __str__(self) -> str:
        return (
            f"subdivided axes {self.axis_indices} share the name {self.axis!r}, so no "
            f"urlTemplate variable can carry each one's tile ordinal"
        )


class CoverageMissingParameters(_Issue, frozen=True, tag="coverage.missing-parameters"):
    """The coverage carries no ``parameters`` in scope."""

    def __str__(self) -> str:
        return "coverage must have a 'parameters' member"


class CoverageRangeWithoutParameter(
    _Issue, frozen=True, tag="coverage.range-without-parameter"
):
    """A range name matches no parameter in scope."""

    key: str

    def __str__(self) -> str:
        return f"range {self.key!r} has no matching parameter"


class CoverageRangeAxisNotInDomain(
    _Issue, frozen=True, tag="coverage.range-axis-not-in-domain"
):
    """A range axis names no axis of the domain."""

    axis: str

    def __str__(self) -> str:
        return f"range axis {self.axis!r} is not a domain axis"


class CoverageRangeShapeMismatch(
    _Issue, frozen=True, tag="coverage.range-shape-mismatch"
):
    """A range's size along an axis differs from the domain axis's length."""

    axis: str
    range_size: int
    domain_size: int

    def __str__(self) -> str:
        return (
            f"range axis {self.axis!r} has size {self.range_size} "
            f"but the domain axis has {self.domain_size}"
        )


# kw_only restated: overriding the inherited `severity` default drops the base's
# kw_only, which msgspec needs to allow the required `domain_type` after a
# defaulted field.
class CoverageDomainTypeNotOmitted(
    _Issue, frozen=True, kw_only=True, tag="coverage.domain-type-not-omitted"
):
    """A collection member repeats a ``domainType`` its collection already sets.

    Spec 6.4 says that when a coverage is part of a collection carrying
    ``domainType``, that member SHOULD be omitted in the coverage, so this is a
    warning (per ADR-0002). The member's value equals the collection's here. A
    *differing* value falsifies the collection's type claim and is the error
    `CoverageDomainTypeConflict` instead.
    """

    domain_type: str
    severity: Severity = Severity.WARNING

    def __str__(self) -> str:
        return (
            f"coverage should omit domainType {self.domain_type!r}; "
            "its collection already provides it"
        )


class CoverageDomainTypeConflict(
    _Issue, frozen=True, tag="coverage.domain-type-conflict"
):
    """A collection member's declared ``domainType`` contradicts its collection's.

    A collection's ``domainType`` indicates it contains only coverages of that
    type (Spec 6.5). A member whose declared type (at the coverage level or on its
    inline domain) differs falsifies that claim, so this is an error, not a mere
    SHOULD-omit warning. An equal, redundant coverage-level value is the warning
    `CoverageDomainTypeNotOmitted` instead.
    """

    domain_type: str
    collection_domain_type: str

    def __str__(self) -> str:
        return (
            f"coverage domainType {self.domain_type!r} conflicts with its "
            f"collection's {self.collection_domain_type!r}"
        )


class RangeValueTypeMismatch(_Issue, frozen=True, tag="range.value-type-mismatch"):
    """A range value does not match the declared ``dataType``."""

    value: float | int | str
    data_type: str

    def __str__(self) -> str:
        return f"value {self.value!r} is not a valid {self.data_type} value"


class RangeInvalidCategoryCode(_Issue, frozen=True, tag="range.invalid-category-code"):
    """A categorical range value is not a defined category code."""

    value: float | int | str

    def __str__(self) -> str:
        return f"value {self.value!r} is not a defined category code"


# kw_only restated: overriding the inherited `severity` default drops the base's
# kw_only, which msgspec needs to allow the required `value` after a defaulted field.
class TemporalLexicalForm(
    _Issue, frozen=True, kw_only=True, tag="temporal.lexical-form"
):
    """A time value uses none of the Gregorian calendar's recommended forms.

    The value is on a time axis, or is the time component of a composite value.
    Spec 5.2 says these values SHOULD use one of the five ISO 8601 lexical forms,
    so this is a warning, not an error (per ADR-0002).

    A custom dataType is never reported. Spec Section 6.1.1 states, without an
    RFC 2119 keyword, that "The value of `"dataType"` determines the structure of
    an axis value", and it defines no structure for a custom type, so none of its
    values is known to be a time value.
    """

    value: str
    severity: Severity = Severity.WARNING

    def __str__(self) -> str:
        return (
            f"value {self.value!r} does not use a recommended Gregorian temporal form"
        )


class ParameterGroupUnknownMember(
    _Issue, frozen=True, tag="parameter-group.unknown-member"
):
    """A parameter group references a member absent from ``parameters``."""

    member: str

    def __str__(self) -> str:
        return f"parameter group references unknown member {self.member!r}"


class ParameterCategoryEncodingUnknownId(
    _Issue, frozen=True, tag="parameter.category-encoding-unknown-id"
):
    """A ``categoryEncoding`` key is not the id of any defined category.

    Spec 3 states each ``categoryEncoding`` key "is equal to an id value of the
    categories array". This is an error to match its sibling
    `range.invalid-category-code`, the other half of the same constraint.
    """

    key: str

    def __str__(self) -> str:
        return f"category encoding key {self.key!r} is not a defined category id"


class I18nInvalidLanguageTag(_Issue, frozen=True, tag="i18n.invalid-language-tag"):
    """An i18n object key is not a valid BCP 47 language tag.

    Spec 2 states no RFC 2119 keyword. It *defines* an i18n object as "a string
    in multiple languages where each key is a language tag as defined in BCP 47"
    (RFC 5646). This rule is entailed by that definition rather than stated by
    it: a key that is not a language tag tags no language, so the object is not
    the one section 2 defines. The special tag ``"und"`` is an ordinary 3-letter
    subtag, so it needs no special case.
    """

    lang: str

    def __str__(self) -> str:
        return f"{self.lang!r} is not a valid BCP 47 language tag"


class I18nEmpty(_Issue, frozen=True, tag="i18n.empty"):
    """A present i18n object has no language-tagged entries.

    Entailed by the same keyword-free section 2 definition as
    `I18nInvalidLanguageTag`: an object with no entries carries the string in no
    language, so it is not the "string in multiple languages" that section
    defines.
    """

    def __str__(self) -> str:
        return "i18n object must have at least one language-tagged entry"


# The closed set of validation findings. `validate` returns a `ValidationReport`
# whose ``issues`` are these. A consumer matches on the concrete variant (`match`
# / `assert_never` for exhaustiveness, or `isinstance` to read a variant's typed
# payload) and uses `code` only for stringly work (aggregation, logging, the wire
# tag).
# The union is a msgspec tagged union keyed on ``code``, so a report encodes to
# JSON and decodes back to these exact types.
Issue = (
    DomainMissingAxis
    | DomainAxisNotSingle
    | DomainCompositeDataType
    | DomainCompositeCoordinates
    | DomainCompositeOrdering
    | DomainExtraAxisNotSingle
    | DomainDuplicateCoordinate
    | DomainCoordinateNotReferenced
    | DomainMissingReferencing
    | DomainCoordinateReferencingKind
    | DomainMissingDomainType
    | AxisNotMonotonic
    | AxisCompositeValueShape
    | AxisCompositeArity
    | AxisPolygonPositionArity
    | AxisPolygonRingTooShort
    | AxisPolygonRingNotClosed
    | AxisBoundsLength
    | AxisFormConflict
    | AxisCoordinatesNotOmitted
    | TemporalMissingCalendar
    | TemporalGregorianCalendarForm
    | TemporalTimeScaleNotOmitted
    | IdentifierMissingTargetConcept
    | NdArrayShapeRank
    | NdArrayValueCount
    | TiledNdArrayShapeRank
    | TiledNdArrayTileShapeTooLarge
    | TiledNdArrayTileShapeNotPositive
    | TiledNdArrayUrlTemplateMissingVariable
    | TiledNdArrayUrlTemplateUnknownVariable
    | TiledNdArrayDuplicateSubdividedAxis
    | CoverageMissingParameters
    | CoverageRangeWithoutParameter
    | CoverageRangeAxisNotInDomain
    | CoverageRangeShapeMismatch
    | CoverageDomainTypeNotOmitted
    | CoverageDomainTypeConflict
    | RangeValueTypeMismatch
    | RangeInvalidCategoryCode
    | TemporalLexicalForm
    | ParameterGroupUnknownMember
    | ParameterCategoryEncodingUnknownId
    | I18nInvalidLanguageTag
    | I18nEmpty
)
