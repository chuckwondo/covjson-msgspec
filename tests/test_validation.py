"""Behavioral tests for document-level validation."""

from collections.abc import Iterable, Sequence
from typing import Literal, assert_never, get_args

import msgspec
import pytest

from covjson_msgspec import (
    Axis,
    Category,
    Concept,
    Coverage,
    CoverageCollection,
    CovJSONValidationError,
    Domain,
    Issue,
    NdArray,
    ObservedProperty,
    Parameter,
    ParameterGroup,
    ReferenceSystemConnection,
    Severity,
    TiledNdArray,
    Unit,
    ValidationReport,
    i18n,
    validate,
)
from covjson_msgspec.axis import AxisValue
from covjson_msgspec.findings import (
    AxisBoundsLength,
    AxisCompositeArity,
    AxisCompositeValueShape,
    AxisCoordinatesNotOmitted,
    AxisFormConflict,
    AxisNotMonotonic,
    AxisPolygonPositionArity,
    AxisPolygonRingNotClosed,
    AxisPolygonRingTooShort,
    CoverageDomainTypeConflict,
    CoverageDomainTypeNotOmitted,
    CoverageMissingParameters,
    CoverageRangeAxisNotInDomain,
    CoverageRangeShapeMismatch,
    CoverageRangeWithoutParameter,
    DomainAxisNotSingle,
    DomainCompositeCoordinates,
    DomainCompositeDataType,
    DomainCompositeOrdering,
    DomainCoordinateNotReferenced,
    DomainCoordinateReferencingKind,
    DomainDuplicateCoordinate,
    DomainExtraAxisNotSingle,
    DomainMissingAxis,
    DomainMissingDomainType,
    DomainMissingReferencing,
    I18nEmpty,
    I18nInvalidLanguageTag,
    IdentifierMissingTargetConcept,
    NdArrayShapeRank,
    NdArrayValueCount,
    ParameterCategoryEncodingUnknownId,
    ParameterGroupUnknownMember,
    RangeInvalidCategoryCode,
    RangeValueTypeMismatch,
    TemporalGregorianCalendarForm,
    TemporalLexicalForm,
    TemporalMissingCalendar,
    TemporalTimeScaleNotOmitted,
    TiledNdArrayDuplicateSubdividedAxis,
    TiledNdArrayShapeRank,
    TiledNdArrayTileShapeNotPositive,
    TiledNdArrayTileShapeTooLarge,
    TiledNdArrayUrlTemplateMissingVariable,
    TiledNdArrayUrlTemplateUnknownVariable,
)
from covjson_msgspec.range import TileSet
from covjson_msgspec.referencing import (
    OpaqueRS,
    ReferenceSystem,
    ResolvedReferenceSystem,
)
from covjson_msgspec.validation import AxisOrderChecker, require_monotonic
from fetchers import store_fetcher

# A minimal valid referencing array. Domains and coverages built for the
# axis/range checks below carry it so they isolate the one issue under test
# rather than also tripping the spec-required referencing/parameters presence
# checks (see test_missing_referencing / test_missing_parameters for those).
_REF = (
    ReferenceSystemConnection(
        coordinates=("x", "y"), system=ReferenceSystem.geographic()
    ),
)


def test_valid_grid_has_no_issues() -> None:
    grid = Domain.grid(
        x=Axis.regular(0, 10, 3), y=Axis.regular(0, 10, 3), referencing=_REF
    )

    assert validate(grid).issues == ()


def test_missing_required_axis() -> None:
    domain = Domain(
        axes={"x": Axis.listed((1.0,))}, domain_type="Grid", referencing=_REF
    )
    (issue,) = validate(domain).issues

    assert issue.code == "domain.missing-axis"
    assert issue.at == "/axes/y"
    assert issue.severity is Severity.ERROR


def test_axis_not_single_valued() -> None:
    # A Point domain requires single-valued x/y, so only the two-valued x is
    # flagged.
    domain = Domain(
        axes={"x": Axis.listed((1.0, 2.0)), "y": Axis.listed((3.0,))},
        domain_type="Point",
    )
    (issue,) = [
        i for i in validate(domain).issues if isinstance(i, DomainAxisNotSingle)
    ]

    assert issue.axis == "x"
    assert issue.at == "/axes/x"
    assert issue.severity is Severity.ERROR


def test_composite_data_type_mismatch() -> None:
    # Trajectory needs a "tuple" composite axis. A polygon one is wrong.
    composite = Axis(
        values=((0.0, 1.0, 2.0),), data_type="polygon", coordinates=("t", "x", "y")
    )
    domain = Domain(axes={"composite": composite}, domain_type="Trajectory")
    codes = {i.code for i in validate(domain).issues}

    assert "domain.composite-data-type" in codes


def test_composite_coordinates_mismatch() -> None:
    # A Trajectory's composite identifiers must be ("t","x","y","z") or
    # ("t","x","y"). ("x","y") is a well-formed tuple axis that is still wrong.
    composite = Axis(values=((0.0, 1.0),), data_type="tuple", coordinates=("x", "y"))
    domain = Domain(
        axes={"composite": composite}, domain_type="Trajectory", referencing=_REF
    )
    (issue,) = [
        i for i in validate(domain).issues if isinstance(i, DomainCompositeCoordinates)
    ]

    assert issue.code == "domain.composite-coordinates"
    assert issue.at == "/axes/composite"
    assert issue.severity is Severity.ERROR
    assert issue.actual == ("x", "y")
    assert issue.expected == (("t", "x", "y", "z"), ("t", "x", "y"))


@pytest.mark.parametrize(
    ("domain_type", "coordinates"),
    [
        ("Trajectory", ("t", "x", "y", "z")),
        ("Trajectory", ("t", "x", "y")),
        ("MultiPoint", ("x", "y", "z")),
        ("MultiPoint", ("x", "y")),
        ("Section", ("t", "x", "y")),
    ],
)
def test_composite_coordinates_conformant_alternatives_not_reported(
    domain_type: str, coordinates: tuple[str, ...]
) -> None:
    # Every ordering the spec permits for a type (both of Trajectory's, both of
    # MultiPoint's) must pass. A single-tuple rule would falsely flag the longer
    # forms.
    composite = Axis(
        values=(tuple(float(i) for i in range(len(coordinates))),),
        data_type="tuple",
        coordinates=coordinates,
    )
    domain = Domain(axes={"composite": composite}, domain_type=domain_type)
    codes = {i.code for i in validate(domain).issues}

    assert "domain.composite-coordinates" not in codes


def test_composite_coordinates_gated_on_data_type() -> None:
    # A primitive "composite" axis is the wrong dataType for a Polygon, so it
    # draws the dataType finding. The identifier check is gated on the dataType
    # already matching, so it stays silent rather than piling a second,
    # consequential finding on the same axis.
    domain = Domain(axes={"composite": Axis.listed((1.0, 2.0))}, domain_type="Polygon")
    codes = {i.code for i in validate(domain).issues}

    assert "domain.composite-data-type" in codes
    assert "domain.composite-coordinates" not in codes


def test_surplus_multi_valued_axis_is_an_error() -> None:
    domain = Domain(
        axes={
            "x": Axis.regular(0, 1, 2),
            "y": Axis.regular(0, 1, 2),
            "bogus": Axis.listed((1.0, 2.0)),
        },
        domain_type="Grid",
        referencing=_REF,
    )
    (issue,) = validate(domain).issues

    assert issue.code == "domain.extra-axis-not-single"
    assert issue.severity is Severity.ERROR
    assert issue.at == "/axes/bogus"


def test_surplus_single_valued_axis_is_conformant() -> None:
    # The spec permits any number of additional one-coordinate axes.
    domain = Domain(
        axes={
            "x": Axis.regular(0, 1, 2),
            "y": Axis.regular(0, 1, 2),
            "extra": Axis.listed((1.0,)),
        },
        domain_type="Grid",
        referencing=_REF,
    )

    assert validate(domain).issues == ()


def test_unknown_domain_type_is_not_checked() -> None:
    domain = Domain(
        axes={"x": Axis.listed((1.0,))},
        domain_type="http://example/Custom",
        referencing=_REF,
    )

    assert validate(domain).issues == ()


@pytest.mark.parametrize("domain_type", [None, "http://example/Custom"])
def test_duplicate_coordinate_across_two_axes(domain_type: str | None) -> None:
    # An axis may name an identifier other than its own key, so the axis keyed
    # "x" defines "y", which the axis keyed "y" defines again by default. The
    # rule is Spec 6.1.1's, not a domain-type rule, so it does not ride on
    # `_domain_issues` (which only runs for a recognized `domainType`).
    domain = Domain(
        axes={
            "x": Axis(values=(1.0, 2.0), coordinates=("y",)),
            "y": Axis.listed((3.0, 4.0)),
        },
        domain_type=domain_type,
        referencing=_REF,
    )
    (issue,) = [
        i for i in validate(domain).issues if isinstance(i, DomainDuplicateCoordinate)
    ]

    assert issue.coordinate == "y"
    assert issue.definitions == ("x", "y")
    assert issue.severity is Severity.ERROR
    # The rule spans the axis set, so the pointer stops at `axes`.
    assert issue.at == "/axes"


def test_duplicate_coordinate_between_composite_and_standalone_axis() -> None:
    # The shape that motivated the rule: a composite axis naming "x" among its
    # components, beside a standalone axis defining "x" by default. `to_pandas`
    # and `to_xarray` label their output by coordinate identifier, so one
    # silently shadows the other.
    composite = Axis.tuple_(
        [("2020-01-01T00:00:00Z", 1.0, 2.0)], coordinates=("t", "x", "y")
    )
    domain = Domain(
        axes={"composite": composite, "x": Axis.listed((99.0,))},
        domain_type="Trajectory",
        referencing=_REF,
    )
    (issue,) = [
        i for i in validate(domain).issues if isinstance(i, DomainDuplicateCoordinate)
    ]

    assert issue.coordinate == "x"
    assert issue.definitions == ("composite", "x")


def test_duplicate_coordinate_within_one_axis() -> None:
    # Spec 6.1.1 scopes the rule to "all axis objects", so one axis repeating an
    # identifier inside its own `coordinates` defines it twice by itself.
    # `definitions` holds one entry per definition, hence the repeated key.
    composite = Axis.tuple_([(1.0, 2.0)], coordinates=("x", "x"))
    domain = Domain(axes={"composite": composite}, referencing=_REF)
    (issue,) = [
        i for i in validate(domain).issues if isinstance(i, DomainDuplicateCoordinate)
    ]

    assert issue.coordinate == "x"
    assert issue.definitions == ("composite", "composite")


def test_distinct_coordinate_identifiers_are_conformant() -> None:
    # The negative twin: a composite axis whose components are all distinct, and
    # a standalone axis naming a fourth, collide with nothing.
    composite = Axis.tuple_(
        [("2020-01-01T00:00:00Z", 1.0, 2.0)], coordinates=("t", "x", "y")
    )
    domain = Domain(
        axes={"composite": composite, "z": Axis.listed((5.0,))},
        domain_type="Trajectory",
        referencing=_REF,
    )

    assert not [
        i for i in validate(domain).issues if isinstance(i, DomainDuplicateCoordinate)
    ]


def test_ndarray_value_count_mismatch() -> None:
    arr = NdArray(data_type="float", values=(1.0, 2.0), shape=(3,), axis_names=("x",))
    (issue,) = validate(arr).issues

    assert issue.code == "ndarray.value-count"
    assert issue.at == "/values"


def test_ndarray_shape_rank_mismatch() -> None:
    arr = NdArray(data_type="float", values=(1.0,), shape=(1, 1), axis_names=("x",))
    codes = {i.code for i in validate(arr).issues}

    assert "ndarray.shape-rank" in codes


def test_range_shape_mismatch_against_domain() -> None:
    domain = Domain.grid(x=Axis.regular(0, 10, 3), y=Axis.regular(0, 10, 2))
    # Domain x has 3 values, y has 2 -> 6 cells. Range claims 3x3.
    cov = Coverage(
        domain=domain,
        ranges={
            "t": NdArray(
                data_type="float",
                values=tuple(float(i) for i in range(9)),
                shape=(3, 3),
                axis_names=("y", "x"),
            )
        },
    )
    codes = {i.code for i in validate(cov).issues}

    assert "coverage.range-shape-mismatch" in codes


def test_range_axis_not_in_domain() -> None:
    domain = Domain.grid(x=Axis.regular(0, 10, 2), y=Axis.regular(0, 10, 2))
    cov = Coverage(
        domain=domain,
        ranges={
            "t": NdArray(
                data_type="float", values=(1.0, 2.0), shape=(2,), axis_names=("q",)
            )
        },
    )
    issues = validate(cov).issues

    assert "coverage.range-axis-not-in-domain" in {i.code for i in issues}


def test_url_domain_skips_range_vs_domain_checks() -> None:
    # An unfetched URL domain is spec-valid but exposes no inline axes, so the
    # range-vs-domain checks are skipped: a range naming an axis no domain provides
    # (and whose shape could match none) draws neither finding the inline-domain
    # cases above raise.
    cov = Coverage(
        domain="https://example.org/domain.json",
        ranges={
            "t": NdArray(
                data_type="float", values=(1.0, 2.0), shape=(2,), axis_names=("q",)
            )
        },
    )
    codes = {i.code for i in validate(cov).issues}

    assert "coverage.range-axis-not-in-domain" not in codes
    assert "coverage.range-shape-mismatch" not in codes


def test_range_without_parameter_is_an_error() -> None:
    temp = Parameter.continuous(
        ObservedProperty(label=i18n("Air temperature")), Unit(symbol="K")
    )
    cov = Coverage(
        domain=Domain.point(x=Axis.listed((1.0,)), y=Axis.listed((2.0,))),
        ranges={"unknown": NdArray(data_type="float", values=(1.0,))},
        parameters={"t": temp},
    )
    errors = validate(cov).errors

    assert "coverage.range-without-parameter" in {i.code for i in errors}


def test_pointer_escapes_special_characters_in_a_key() -> None:
    # A range key containing "/" or "~" must be escaped in the issue's JSON
    # Pointer (RFC 6901: "~" -> "~0", "/" -> "~1"), so it is not misread as extra
    # path segments. Exercises the escaping end to end, which no corpus document
    # does. The unit behavior is pinned by the `_escape` / `_ptr` doctests.
    cov = Coverage(
        domain=Domain.point(x=Axis.listed((1.0,)), y=Axis.listed((2.0,))),
        ranges={"a/b~c": NdArray(data_type="float", values=(1.0,))},
        parameters={},
    )
    (issue,) = [
        i for i in validate(cov).issues if i.code == "coverage.range-without-parameter"
    ]

    assert issue.at == "/ranges/a~1b~0c"


def test_parameter_group_unknown_member() -> None:
    temp = Parameter.continuous(
        ObservedProperty(label=i18n("Air temperature")), Unit(symbol="K")
    )
    cov = Coverage(
        domain=Domain.point(x=Axis.listed((1.0,)), y=Axis.listed((2.0,))),
        ranges={"t": NdArray(data_type="float", values=(1.0,))},
        parameters={"t": temp},
        parameter_groups=(ParameterGroup(members=("t", "missing"), label=i18n("Grp")),),
    )
    codes = {i.code for i in validate(cov).issues}

    assert "parameter-group.unknown-member" in codes


def test_categorical_code_check_is_opt_in() -> None:
    land_cover = ObservedProperty(
        label=i18n("Land cover"),
        categories=(Category(id="1", label=i18n("Water")),),
    )
    param = Parameter.categorical(land_cover, {"1": 1})
    cov = Coverage(
        domain=Domain.point(x=Axis.listed((1.0,)), y=Axis.listed((2.0,))),
        ranges={"lc": NdArray(data_type="integer", values=(1, 99))},
        parameters={"lc": param},
    )

    # Off by default: the undefined code 99 is not scanned.
    assert "range.invalid-category-code" not in {i.code for i in validate(cov).issues}

    # Opt in: the undefined code is flagged.
    issues = validate(cov, check_values=True).issues
    bad = [i for i in issues if i.code == "range.invalid-category-code"]

    assert len(bad) == 1
    assert bad[0].at == "/ranges/lc/values/1"


@pytest.mark.parametrize(
    ("value", "expected_codes"),
    [
        (1.0, set[str]()),  # xarray stores integer codes as floats alongside nulls
        (None, set[str]()),
        (1.5, {"range.invalid-category-code"}),
        (2.0, {"range.invalid-category-code"}),
        (True, {"range.invalid-category-code", "range.value-type-mismatch"}),
        ("1", {"range.invalid-category-code", "range.value-type-mismatch"}),
    ],
)
def test_categorical_code_uses_numeric_equality(
    value: float | str | None, expected_codes: set[str]
) -> None:
    land_cover = ObservedProperty(
        label=i18n("Land cover"),
        categories=(Category(id="1", label=i18n("Water")),),
    )
    cov = Coverage(
        domain=Domain.point(
            x=Axis.listed((1.0,)), y=Axis.listed((2.0,)), referencing=_REF
        ),
        ranges={"lc": NdArray(data_type="float", values=(value,))},
        parameters={"lc": Parameter.categorical(land_cover, {"1": 1})},
    )

    errors = validate(cov, check_values=True).errors

    assert {i.code for i in errors} == expected_codes


def test_category_encoding_unknown_id_fires_without_a_referencing_range() -> None:
    # The key check is parameter-intrinsic (encoding keys vs the parameter's own
    # categories), so it runs in the default tier: it fires without check_values
    # and even when no range references the parameter.
    land_cover = ObservedProperty(
        label=i18n("Land cover"),
        categories=(Category(id="1", label=i18n("Water")),),
    )
    param = Parameter.categorical(land_cover, {"99": 5})  # key "99" is not an id
    cov = Coverage(
        domain=Domain.point(x=Axis.listed((1.0,)), y=Axis.listed((2.0,))),
        ranges={},
        parameters={"lc": param},
    )

    bad = _encoding_key_issues(validate(cov).issues)

    assert [i.key for i in bad] == ["99"]
    assert bad[0].at == "/parameters/lc/categoryEncoding/99"
    assert bad[0].severity is Severity.ERROR


def test_category_encoding_unknown_id_closes_the_false_negative() -> None:
    # Issue #162 repro: the only encoding entry is a phantom key, so its code (5)
    # must not count as valid. Both findings fire: the phantom key, and the range
    # value that referenced only that phantom key.
    land_cover = ObservedProperty(
        label=i18n("Land cover"),
        categories=(Category(id="1", label=i18n("Water")),),
    )
    param = Parameter.categorical(land_cover, {"99": 5})
    cov = Coverage(
        domain=Domain.point(x=Axis.listed((1.0,)), y=Axis.listed((2.0,))),
        ranges={"lc": NdArray(data_type="integer", values=(5,))},
        parameters={"lc": param},
    )

    issues = validate(cov, check_values=True).issues
    val_bad = [i for i in issues if i.code == "range.invalid-category-code"]

    assert [i.at for i in _encoding_key_issues(issues)] == [
        "/parameters/lc/categoryEncoding/99"
    ]
    assert [i.at for i in val_bad] == ["/ranges/lc/values/0"]


def test_code_shared_by_real_and_phantom_key_stays_valid() -> None:
    # Breaking edge: code 5 is backed by BOTH a real key ("1") and a phantom key
    # ("99"). Value 5 stays valid via the real key, while the phantom key is still
    # flagged. Narrowing must not reject a code some real key also backs.
    land_cover = ObservedProperty(
        label=i18n("Land cover"),
        categories=(Category(id="1", label=i18n("Water")),),
    )
    param = Parameter.categorical(land_cover, {"1": 5, "99": 5})
    cov = Coverage(
        domain=Domain.point(x=Axis.listed((1.0,)), y=Axis.listed((2.0,))),
        ranges={"lc": NdArray(data_type="integer", values=(5,))},
        parameters={"lc": param},
    )

    issues = validate(cov, check_values=True).issues

    # Value 5 is valid via real key "1": no range finding.
    assert "range.invalid-category-code" not in {i.code for i in issues}
    # The phantom key is still reported.
    assert [i.key for i in _encoding_key_issues(issues)] == ["99"]


def test_category_encoding_array_values_are_handled() -> None:
    # An encoding entry may be an array of codes. A real key's array contributes
    # every code (6 is valid). A phantom key's array legitimizes none (7 is not).
    land_cover = ObservedProperty(
        label=i18n("Land cover"),
        categories=(Category(id="1", label=i18n("Water")),),
    )
    param = Parameter.categorical(land_cover, {"1": (5, 6), "99": (7,)})
    cov = Coverage(
        domain=Domain.point(x=Axis.listed((1.0,)), y=Axis.listed((2.0,))),
        ranges={"lc": NdArray(data_type="integer", values=(6, 7))},
        parameters={"lc": param},
    )

    issues = validate(cov, check_values=True).issues
    val_bad = [i for i in issues if i.code == "range.invalid-category-code"]

    assert [i.at for i in val_bad] == ["/ranges/lc/values/1"]
    assert [i.key for i in _encoding_key_issues(issues)] == ["99"]


def test_multiple_unknown_encoding_keys_reported_in_order() -> None:
    # One finding per unknown key, in encoding (insertion) order.
    land_cover = ObservedProperty(
        label=i18n("Land cover"),
        categories=(Category(id="1", label=i18n("Water")),),
    )
    param = Parameter.categorical(land_cover, {"99": 5, "1": 1, "98": 2})
    cov = Coverage(
        domain=Domain.point(x=Axis.listed((1.0,)), y=Axis.listed((2.0,))),
        ranges={"lc": NdArray(data_type="integer", values=(1,))},
        parameters={"lc": param},
    )

    bad = _encoding_key_issues(validate(cov).issues)

    assert [i.key for i in bad] == ["99", "98"]
    assert [i.at for i in bad] == [
        "/parameters/lc/categoryEncoding/99",
        "/parameters/lc/categoryEncoding/98",
    ]


def test_conformant_encoding_yields_no_key_finding() -> None:
    # Every key is a category id: neither the key finding, nor any change to
    # range.invalid-category-code behavior (both codes remain valid).
    land_cover = ObservedProperty(
        label=i18n("Land cover"),
        categories=(
            Category(id="1", label=i18n("Water")),
            Category(id="2", label=i18n("Forest")),
        ),
    )
    param = Parameter.categorical(land_cover, {"1": 1, "2": 2})
    cov = Coverage(
        domain=Domain.point(x=Axis.listed((1.0,)), y=Axis.listed((2.0,))),
        ranges={"lc": NdArray(data_type="integer", values=(1, 2))},
        parameters={"lc": param},
    )

    issues = validate(cov, check_values=True).issues

    assert _encoding_key_issues(issues) == []
    assert "range.invalid-category-code" not in {i.code for i in issues}


def test_value_data_type_check_is_opt_in() -> None:
    cov = _coverage_with_range(NdArray(data_type="integer", values=(1, 1.5)))

    # Off by default: the float in an integer range is not scanned.
    assert _value_type_paths(validate(cov).issues) == []

    # Opt in: the float is flagged, with its index in the path.
    issues = validate(cov, check_values=True).issues
    bad = [i for i in issues if i.code == "range.value-type-mismatch"]

    assert len(bad) == 1
    assert bad[0].at == "/ranges/v/values/1"
    assert bad[0].severity is Severity.ERROR


def test_integer_range_rejects_floats_including_whole_valued() -> None:
    # Strict: a fractional float AND a whole-valued float (1.0) are both flagged.
    cov = _coverage_with_range(NdArray(data_type="integer", values=(1, 1.0, 1.5)))
    paths = _value_type_paths(validate(cov, check_values=True).issues)

    assert paths == ["/ranges/v/values/1", "/ranges/v/values/2"]


def test_float_range_accepts_int_and_float() -> None:
    # A JSON integer like 5 decodes to a Python int but is a valid float value.
    cov = _coverage_with_range(NdArray(data_type="float", values=(5, 5.0)))

    assert _value_type_paths(validate(cov, check_values=True).issues) == []


def test_float_range_rejects_string() -> None:
    cov = _coverage_with_range(NdArray(data_type="float", values=(1.0, "x")))
    paths = _value_type_paths(validate(cov, check_values=True).issues)

    assert paths == ["/ranges/v/values/1"]


def test_string_range_accepts_str_rejects_number() -> None:
    cov = _coverage_with_range(NdArray(data_type="string", values=("a", 1)))
    paths = _value_type_paths(validate(cov, check_values=True).issues)

    assert paths == ["/ranges/v/values/1"]


def test_bool_rejected_in_integer_and_float_ranges() -> None:
    # bool is an int subclass, so it must be excluded explicitly.
    for data_type in ("integer", "float"):
        cov = _coverage_with_range(NdArray(data_type=data_type, values=(True,)))
        paths = _value_type_paths(validate(cov, check_values=True).issues)

        assert paths == ["/ranges/v/values/0"], data_type


def test_none_is_always_allowed() -> None:
    cov = _coverage_with_range(NdArray(data_type="integer", values=(1, None, 3)))

    assert _value_type_paths(validate(cov, check_values=True).issues) == []


def test_standalone_ndarray_value_types_checked() -> None:
    arr = NdArray(data_type="integer", values=(1, 1.5))

    # Off by default, on with check_values. Path is relative to the array root.
    assert _value_type_paths(validate(arr).issues) == []
    assert _value_type_paths(validate(arr, check_values=True).issues) == ["/values/1"]


@pytest.mark.parametrize(
    ("data_type", "values"),
    [
        ("float", (1.5, 2, None, 3.0)),  # all valid (int, float, None)
        ("float", (1.0, "x", 2.0, "y")),  # two string mismatches
        ("float", (True, 1.0)),  # a bool, at index 0
        ("integer", (1, 2, 3, None)),  # all valid
        ("integer", (1, 1.0, 1.5)),  # whole-valued and fractional float
        ("integer", (1, "x", 2.0, True)),  # three mismatches, one per kind
        ("string", ("a", None, "b")),  # all valid
        ("string", ("a", 1, 2.0, True)),  # three mismatches
    ],
)
def test_value_screen_matches_reference_scan(
    data_type: Literal["float", "integer", "string"],
    values: tuple[float | int | str | None, ...],
) -> None:
    """The fast value screen flags exactly what an independent scan flags.

    The differential guard for #74: the native screen and its per-element
    fallback must agree with a from-scratch oracle on every shape. The
    multi-mismatch rows in particular prove the fallback enumerates *all*
    offenders, not just the first (which is where ``convert`` stops).
    """
    arr = NdArray(data_type=data_type, values=values)

    assert _value_type_paths(
        validate(arr, check_values=True).issues
    ) == _expected_value_type_paths(data_type, values)


def test_collection_validates_resolved_members() -> None:
    # The member inherits domainType="Point" from the collection, which then
    # makes its multi-valued x axis an error.
    member = Coverage(
        domain=Domain(
            axes={"x": Axis.listed((1.0, 2.0)), "y": Axis.listed((3.0,))},
        ),
        ranges={},
    )
    collection = CoverageCollection(coverages=(member,), domain_type="Point")
    issues = validate(collection).issues

    assert "domain.axis-not-single" in {i.code for i in issues}
    wrong_prefix = [i.at for i in issues if not i.at.startswith("/coverages/0/")]
    assert not wrong_prefix, "every issue must point under /coverages/0/"


def test_missing_referencing_on_standalone_domain() -> None:
    domain = Domain(
        axes={"x": Axis.listed((1.0,)), "y": Axis.listed((2.0,))},
        domain_type="Point",
    )
    (issue,) = validate(domain).issues

    assert issue.code == "domain.missing-referencing"
    assert issue.at == "/referencing"
    assert issue.severity is Severity.ERROR


def test_missing_domain_type_on_standalone_domain_is_a_warning() -> None:
    # A domain carrying referencing but no domainType isolates the SHOULD
    # (Spec 6.1 RECOMMENDS domainType): a warning, not an error.
    domain = Domain(axes={"x": Axis.listed((1.0,))}, referencing=_REF)
    (issue,) = validate(domain).issues

    assert isinstance(issue, DomainMissingDomainType)
    assert issue.at == "/domainType"
    assert issue.severity is Severity.WARNING


def test_empty_string_domain_type_is_treated_as_missing() -> None:
    # An empty-string domainType is present but meaningless, so it draws the same
    # recommended-member warning as an absent one.
    domain = Domain(axes={"x": Axis.listed((1.0,))}, domain_type="", referencing=_REF)
    (issue,) = validate(domain).issues

    assert isinstance(issue, DomainMissingDomainType)
    assert issue.severity is Severity.WARNING


def test_coverage_domain_type_suppresses_the_inline_domain_warning() -> None:
    # The inline domain omits domainType, but the coverage supplies it, so the
    # effective type is known and no missing-domainType warning fires.
    coverage = Coverage(
        domain=Domain(
            axes={"x": Axis.listed((1.0,)), "y": Axis.listed((2.0,))},
            referencing=_REF,
        ),
        domain_type="Point",
        ranges={},
        parameters={},
    )

    assert "domain.missing-domain-type" not in {
        i.code for i in validate(coverage).issues
    }


def test_collection_member_repeating_domain_type_warns() -> None:
    # The collection provides domainType="Point". A member restating it at the
    # coverage level SHOULD have omitted it (Spec 6.4): a warning.
    member = Coverage(
        domain=Domain(
            axes={"x": Axis.listed((1.0,)), "y": Axis.listed((2.0,))},
            referencing=_REF,
        ),
        domain_type="Point",
        ranges={},
    )
    collection = CoverageCollection(
        coverages=(member,), domain_type="Point", parameters={}
    )

    (issue,) = [
        i
        for i in validate(collection).issues
        if isinstance(i, CoverageDomainTypeNotOmitted)
    ]
    assert issue.at == "/coverages/0/domainType"
    assert issue.domain_type == "Point"
    assert issue.severity is Severity.WARNING


def test_collection_member_conflicting_domain_type_is_an_error() -> None:
    # The collection indicates it holds only "Point" coverages. A member declaring
    # "Grid" falsifies that claim (Spec 6.5): an error, not a SHOULD-omit warning.
    member = Coverage(
        domain=Domain(
            axes={"x": Axis.listed((1.0,)), "y": Axis.listed((2.0,))},
            referencing=_REF,
        ),
        domain_type="Grid",
        ranges={},
    )
    collection = CoverageCollection(
        coverages=(member,), domain_type="Point", parameters={}
    )

    (issue,) = [
        i
        for i in validate(collection).issues
        if isinstance(i, CoverageDomainTypeConflict)
    ]
    assert issue.at == "/coverages/0/domainType"
    assert issue.domain_type == "Grid"
    assert issue.collection_domain_type == "Point"
    assert issue.severity is Severity.ERROR


def test_collection_member_conflict_declared_on_inline_domain() -> None:
    # The member omits its coverage-level domainType but its inline domain declares
    # "Grid", conflicting with the "Point" collection. The conflict is caught from
    # the declared (effective) type, and the finding points at the domain.
    member = Coverage(
        domain=Domain(
            axes={"x": Axis.listed((1.0,)), "y": Axis.listed((2.0,))},
            domain_type="Grid",
            referencing=_REF,
        ),
        ranges={},
    )
    collection = CoverageCollection(
        coverages=(member,), domain_type="Point", parameters={}
    )

    (issue,) = [
        i
        for i in validate(collection).issues
        if isinstance(i, CoverageDomainTypeConflict)
    ]
    assert issue.at == "/coverages/0/domain/domainType"
    assert issue.domain_type == "Grid"
    assert issue.collection_domain_type == "Point"
    assert issue.severity is Severity.ERROR


def test_collection_member_matching_inline_domain_type_is_not_flagged() -> None:
    # The agreeing twin of the conflict case above: the member omits its
    # coverage-level domainType but its inline domain declares "Point", which
    # matches the "Point" collection. Matching the collection is no conflict, and
    # with no coverage-level member to omit, the SHOULD-omit warning does not apply
    # either, so the member draws no domain-type finding at all.
    member = Coverage(
        domain=Domain(
            axes={"x": Axis.listed((1.0,)), "y": Axis.listed((2.0,))},
            domain_type="Point",
            referencing=_REF,
        ),
        ranges={},
    )
    collection = CoverageCollection(
        coverages=(member,), domain_type="Point", parameters={}
    )
    codes = {i.code for i in validate(collection).issues}

    assert "coverage.domain-type-conflict" not in codes
    assert "coverage.domain-type-not-omitted" not in codes


def test_collection_member_omitting_domain_type_is_not_flagged() -> None:
    # A member that omits domainType inherits the collection's. The raw-vs-resolved
    # split means it draws neither the not-omitted warning nor a missing-domainType
    # warning.
    member = Coverage(
        domain=Domain(
            axes={"x": Axis.listed((1.0,)), "y": Axis.listed((2.0,))},
            referencing=_REF,
        ),
        ranges={},
    )
    collection = CoverageCollection(
        coverages=(member,), domain_type="Point", parameters={}
    )
    codes = {i.code for i in validate(collection).issues}

    assert "coverage.domain-type-not-omitted" not in codes
    assert "domain.missing-domain-type" not in codes


def test_temporal_lexical_form_check_is_opt_in() -> None:
    # A Gregorian time axis carrying a full-precision value, a reduced-precision
    # value, an unrepresentable-but-valid expanded year, and a malformed value.
    domain = Domain(
        axes={
            "t": Axis.listed(("2020-01-01T00:00:00Z", "2020", "+102020", "nope")),
        },
        referencing=(
            ReferenceSystemConnection(
                coordinates=("t",),
                system=ReferenceSystem.temporal(calendar="Gregorian"),
            ),
        ),
    )

    # Off by default: no value scanning.
    assert "temporal.lexical-form" not in {i.code for i in validate(domain).issues}

    # Opt in: only the malformed value is flagged. The reduced-precision "2020"
    # and the unrepresentable "+102020" are legal forms and pass.
    issues = validate(domain, check_values=True).issues
    (issue,) = [i for i in issues if i.code == "temporal.lexical-form"]

    assert isinstance(issue, TemporalLexicalForm)
    assert issue.value == "nope"
    assert issue.at == "/axes/t/values/3"
    # Spec 5.2 makes the lexical forms a SHOULD, so this is a warning (ADR-0002).
    assert issue.severity is Severity.WARNING


def test_temporal_check_flags_malformed_year_zero_date() -> None:
    # A year-0000 date with an invalid month is malformed, not an
    # unrepresentable-but-valid form, so check_values must flag it (it would slip
    # through if resolve mislabeled it Unrepresentable).
    domain = Domain(
        axes={"t": Axis.listed(("0000-13-01",))},
        referencing=(
            ReferenceSystemConnection(
                coordinates=("t",),
                system=ReferenceSystem.temporal(calendar="Gregorian"),
            ),
        ),
    )

    issues = validate(domain, check_values=True).issues
    (issue,) = [i for i in issues if i.code == "temporal.lexical-form"]

    assert isinstance(issue, TemporalLexicalForm)
    assert issue.value == "0000-13-01"
    assert issue.at == "/axes/t/values/0"


def test_temporal_check_skips_non_gregorian_calendar() -> None:
    # "2020-02-30" is malformed under Gregorian but valid in a 360_day calendar.
    # temporal_coordinates excludes non-standard calendars, so it is never scanned.
    domain = Domain(
        axes={"t": Axis.listed(("2020-02-30",))},
        referencing=(
            ReferenceSystemConnection(
                coordinates=("t",), system=ReferenceSystem.temporal(calendar="360_day")
            ),
        ),
    )

    issues = validate(domain, check_values=True).issues

    assert "temporal.lexical-form" not in {i.code for i in issues}


def test_temporal_checks_follow_a_renamed_time_coordinate() -> None:
    """A time axis whose coordinate has another identifier is still checked.

    Spec 6.1.1 lets an axis list a coordinate identifier other than its key, and
    the referencing names that identifier. Guards against looking the system up by
    the axis key, which leaves the axis with no system and so unchecked. The
    findings point at the axis key, where the values are.
    """
    domain = Domain(
        axes={
            "t": Axis.listed(
                ("2020-01-01", "2020-01-03", "2020-01-02", "nope"),
                coordinates=("time",),
            )
        },
        referencing=(
            ReferenceSystemConnection(
                coordinates=("time",),
                system=ReferenceSystem.temporal(calendar="Gregorian"),
            ),
        ),
    )

    issues = validate(domain, check_values=True).issues

    assert [
        i for i in issues if isinstance(i, (TemporalLexicalForm, AxisNotMonotonic))
    ] == [
        TemporalLexicalForm(at="/axes/t/values/3", value="nope"),
        AxisNotMonotonic(at="/axes/t/values/2", axis="t"),
    ]


def test_monotonic_check_follows_a_renamed_spatial_coordinate() -> None:
    """A spatial axis whose coordinate has another identifier is still ordered.

    Guards against looking the geographic system up by the axis key, which leaves
    the renamed axis with no system and so no ordering to check.
    """
    domain = Domain(
        axes={
            "x": Axis.listed((0.0, 2.0, 1.0), coordinates=("lon",)),
            "y": Axis.listed((0.0,)),
        },
        referencing=(
            ReferenceSystemConnection(
                coordinates=("lon", "y"), system=ReferenceSystem.geographic()
            ),
        ),
    )

    issues = validate(domain, check_values=True).issues

    assert [i for i in issues if isinstance(i, AxisNotMonotonic)] == [
        AxisNotMonotonic(at="/axes/x/values/2", axis="x")
    ]


@pytest.mark.parametrize(
    ("coordinates", "values", "at", "value"),
    [
        pytest.param(
            ("t", "x", "y"),
            (("2020-01-01", 1.0, 2.0), ("January 2, 2020", 1.5, 2.5)),
            "/axes/composite/values/1/0",
            "January 2, 2020",
            id="t-first",
        ),
        pytest.param(
            ("x", "y", "t"),
            ((1.0, 2.0, "2020-01-01"), (1.5, 2.5, "nope")),
            "/axes/composite/values/1/2",
            "nope",
            id="t-last",
        ),
    ],
)
def test_lexical_form_checks_a_composite_time_component(
    coordinates: tuple[str, ...], values: tuple[AxisValue, ...], at: str, value: str
) -> None:
    """A composite value's time component is checked like a time axis value.

    Spec 5.2's SHOULD covers the values a temporal system references, and a
    connection that names ``t`` references a composite's ``t`` component too.
    Guards against resolving only identifiers that are also axis keys, which never
    checks a Trajectory's times. The finding points at the component.
    """
    domain = _composite_domain("Trajectory", values, coordinates)

    issues = validate(domain, check_values=True).issues

    assert [i for i in issues if isinstance(i, TemporalLexicalForm)] == [
        TemporalLexicalForm(at=at, value=value)
    ]


def test_lexical_form_skips_a_non_standard_calendar_component() -> None:
    """A composite time component on a non-standard calendar is not checked.

    The recommended lexical forms are Gregorian, and "2020-02-30" is a valid
    360-day date. Guards against checking a component without asking whether its
    calendar is standard, as the check already asks for a time axis.
    """
    domain = Domain(
        axes={
            "composite": Axis(
                values=(("2020-02-30", 1.0, 2.0),),
                data_type="tuple",
                coordinates=("t", "x", "y"),
            )
        },
        domain_type="Trajectory",
        referencing=(
            ReferenceSystemConnection(
                coordinates=("t",), system=ReferenceSystem.temporal(calendar="360_day")
            ),
        ),
    )

    issues = validate(domain, check_values=True).issues

    assert "temporal.lexical-form" not in {i.code for i in issues}


@pytest.mark.parametrize(
    "bad",
    [
        pytest.param((1.0, 2.0), id="too-short"),
        pytest.param(7.0, id="not-a-tuple"),
        pytest.param((1.0, 2.0, None), id="null"),
        pytest.param((1.0, 2.0, 5), id="number"),
    ],
)
def test_lexical_form_skips_a_component_that_is_not_a_string(bad: AxisValue) -> None:
    """A composite value with no time string draws no lexical-form finding.

    A number on a time axis is not reported, so neither is a value whose time
    component is missing, ``null``, or a number. The ``axis.composite-*`` checks
    own the value's shape. Guards against reporting, or crashing on, a component
    that is not a string.
    """
    domain = _composite_domain(
        "Trajectory", ((1.0, 2.0, "2020-01-01"), bad), ("x", "y", "t")
    )

    issues = validate(domain, check_values=True).issues

    assert "temporal.lexical-form" not in {i.code for i in issues}


def test_lexical_form_reports_each_site_of_a_duplicated_identifier() -> None:
    """Both definitions of a duplicated time identifier are checked, in axis order.

    Spec 6.1.1 forbids defining ``t`` twice (``domain.duplicate-coordinate``), but
    each definition still carries time values. Guards against keying the parse by
    identifier, which checks only one of them, and against listing primitive
    sites before composite ones, which breaks document order.
    """
    domain = Domain(
        axes={
            "composite": Axis(
                values=(("bad-composite", 1.0, 2.0),),
                data_type="tuple",
                coordinates=("t", "x", "y"),
            ),
            "t": Axis.listed(("bad-primitive",)),
        },
        referencing=(
            ReferenceSystemConnection(
                coordinates=("t",),
                system=ReferenceSystem.temporal(calendar="Gregorian"),
            ),
        ),
    )

    issues = validate(domain, check_values=True).issues

    assert [i.at for i in issues if isinstance(i, TemporalLexicalForm)] == [
        "/axes/composite/values/0/0",
        "/axes/t/values/0",
    ]


@pytest.mark.parametrize(
    ("data_type", "expected"),
    [
        pytest.param(None, ["/axes/t/values/0"], id="omitted"),
        pytest.param("primitive", ["/axes/t/values/0"], id="primitive"),
        pytest.param("uor:Interval", [], id="custom"),
    ],
)
def test_lexical_form_skips_a_custom_data_type(
    data_type: str | None, expected: list[str]
) -> None:
    """A time axis is checked only when its ``dataType`` defines its values.

    Spec Section 6.1.1 states, without an RFC 2119 keyword, that 'The value of
    "dataType" determines the structure of an axis value', and defines none for a
    custom type. Guards against reading each value of a custom-type axis as one
    time value, which warns on a time interval that the custom type may define.
    """
    domain = _axis_domain(
        Axis(values=("2020-01-01/2020-01-02",), data_type=data_type),
        ReferenceSystem.temporal(calendar="Gregorian"),
        coord="t",
    )

    issues = validate(domain, check_values=True).issues

    assert [i.at for i in issues if isinstance(i, TemporalLexicalForm)] == expected


def test_collection_referencing_is_inherited_into_member_domain() -> None:
    # The collection supplies referencing. The member's inline domain has none,
    # so resolution injects it and no missing-referencing issue is raised.
    member = Coverage(
        domain=Domain(
            axes={"x": Axis.listed((1.0,)), "y": Axis.listed((2.0,))},
            domain_type="Point",
        ),
        ranges={},
        parameters={},
    )
    collection = CoverageCollection(coverages=(member,), referencing=_REF)

    assert validate(collection).issues == ()


def test_missing_parameters_on_standalone_coverage() -> None:
    cov = Coverage(
        domain=Domain.point(
            x=Axis.listed((1.0,)), y=Axis.listed((2.0,)), referencing=_REF
        ),
        ranges={},
    )
    (issue,) = validate(cov).issues

    assert issue.code == "coverage.missing-parameters"
    assert issue.at == "/parameters"
    assert issue.severity is Severity.ERROR


def test_empty_parameters_member_is_present_so_not_missing() -> None:
    # An empty (but present) parameters object satisfies the presence MUST.
    cov = Coverage(
        domain=Domain.point(
            x=Axis.listed((1.0,)), y=Axis.listed((2.0,)), referencing=_REF
        ),
        ranges={},
        parameters={},
    )

    assert validate(cov).issues == ()


def test_collection_parameters_are_inherited_by_member() -> None:
    temp = Parameter.continuous(
        ObservedProperty(label=i18n("Air temperature")), Unit(symbol="K")
    )
    member = Coverage(
        domain=Domain.point(
            x=Axis.listed((1.0,)), y=Axis.listed((2.0,)), referencing=_REF
        ),
        ranges={"t": NdArray(data_type="float", values=(280.0,))},
    )
    collection = CoverageCollection(coverages=(member,), parameters={"t": temp})
    codes = {i.code for i in validate(collection).issues}

    assert "coverage.missing-parameters" not in codes


def test_url_reference_domain_skips_referencing_but_not_parameters() -> None:
    # A URL-reference domain is unfetched, so its referencing cannot be checked.
    # The coverage's own parameters MUST is independent of the domain form.
    cov = Coverage(domain="https://example.org/domain.json", ranges={})
    codes = {i.code for i in validate(cov).issues}

    assert "domain.missing-referencing" not in codes
    assert "coverage.missing-parameters" in codes


def test_coordinate_referencing_kind_points_at_the_connection_entry() -> None:
    """A ``t`` referenced by a spatial CRS is flagged at the entry that lists it.

    Common Domain Types Section 2 requires a temporal system for ``t``. The
    pointer names the connection entry, where the fix goes, rather than the
    axis, which is fine as it is.
    """
    domain = Domain(
        axes={
            "x": Axis.listed((1.0,)),
            "y": Axis.listed((2.0,)),
            "t": Axis.listed(("2020-01-01T00:00:00Z",)),
        },
        domain_type="PointSeries",
        referencing=(
            ReferenceSystemConnection(
                coordinates=("x", "y"), system=ReferenceSystem.geographic()
            ),
            ReferenceSystemConnection(
                coordinates=("t",), system=ReferenceSystem.geographic()
            ),
        ),
    )

    assert validate(domain).issues == (
        DomainCoordinateReferencingKind(
            at="/referencing/1/coordinates/0",
            domain_type="PointSeries",
            coordinate="t",
            expected_types=("TemporalRS",),
            system_type="GeographicCRS",
        ),
    )


@pytest.mark.parametrize(
    ("coordinate", "system", "expected_types"),
    [
        (
            "x",
            ReferenceSystem.temporal(calendar="Gregorian"),
            ("GeographicCRS", "ProjectedCRS"),
        ),
        ("x", ReferenceSystem.vertical(), ("GeographicCRS", "ProjectedCRS")),
        (
            "x",
            ReferenceSystem.identifier(
                target_concept=Concept(label={"en": "land cover"})
            ),
            ("GeographicCRS", "ProjectedCRS"),
        ),
        ("z", ReferenceSystem.projected(), ("GeographicCRS", "VerticalCRS")),
        (
            "z",
            ReferenceSystem.temporal(calendar="Gregorian"),
            ("GeographicCRS", "VerticalCRS"),
        ),
        ("x", ReferenceSystem(type_="TemporalRS"), ("GeographicCRS", "ProjectedCRS")),
    ],
    ids=[
        "x-on-temporal",
        "x-on-vertical",
        "x-on-identifier",
        "z-on-projected",
        "z-on-temporal",
        "x-on-calendarless-temporal",
    ],
)
def test_coordinate_referencing_kind_flags_each_wrong_kind(
    coordinate: str, system: ReferenceSystem, expected_types: tuple[str, ...]
) -> None:
    """Each known system of the wrong kind for a reserved coordinate is flagged.

    ``x`` and ``y`` need a horizontal CRS and ``z`` a vertical-capable one, so a
    VerticalCRS on ``x`` or a ProjectedCRS on ``z`` is wrong too, not only the
    spatial/temporal swap. A TemporalRS missing its ``calendar`` is still
    temporal by its stored ``type``, though ``refine()`` would call it opaque.
    """
    issues = validate(_wired_grid(coordinate, system)).issues

    assert [
        (i.at, i.coordinate, i.expected_types, i.system_type)
        for i in issues
        if isinstance(i, DomainCoordinateReferencingKind)
    ] == [("/referencing/1/coordinates/0", coordinate, expected_types, system.type_)]


@pytest.mark.parametrize(
    ("coordinate", "system"),
    [
        ("z", ReferenceSystem.geographic()),
        ("x", ReferenceSystem.projected()),
        ("x", ReferenceSystem(type_="uor:HEALPixRS")),
        ("c", ReferenceSystem.temporal(calendar="Gregorian")),
    ],
    ids=["z-on-geographic", "x-on-projected", "x-on-custom", "c-on-temporal"],
)
def test_coordinate_referencing_kind_accepts_a_matching_or_unknown_system(
    coordinate: str, system: ReferenceSystem
) -> None:
    """A matching system, a custom one, or an unreserved coordinate passes.

    A GeographicCRS may carry height, so it can reference ``z``. A custom
    (Spec 7.2) type's kind is unknown, so flagging it would reject a document
    that may conform. ``c`` is not one of the identifiers Section 2 reserves.
    """
    assert validate(_wired_grid(coordinate, system)).issues == ()


def test_coordinate_referencing_kind_flags_a_coordinate_no_axis_defines() -> None:
    """A connection wiring ``z`` to a temporal system is wrong without a ``z`` axis.

    The connection itself states what references ``z``, so the check reads the
    connections alone. That is also what lets it run on a collection's own
    ``referencing``, where no axes are in hand.
    """
    domain = Domain(
        axes={"x": Axis.listed((1.0,)), "y": Axis.listed((2.0,))},
        domain_type="Grid",
        referencing=(
            ReferenceSystemConnection(
                coordinates=("x", "y"), system=ReferenceSystem.geographic()
            ),
            ReferenceSystemConnection(
                coordinates=("z",),
                system=ReferenceSystem.temporal(calendar="Gregorian"),
            ),
        ),
    )
    issues = validate(domain).issues

    assert [
        (i.at, i.coordinate)
        for i in issues
        if isinstance(i, DomainCoordinateReferencingKind)
    ] == [("/referencing/1/coordinates/0", "z")]


def test_coordinate_referencing_kind_flags_only_the_wrong_connection() -> None:
    """When ``t`` is listed twice, only the connection of the wrong kind is flagged.

    Guards against judging a coordinate by one system per identifier (the last
    connection wins in a coordinate-to-system lookup), which would miss this
    entry or flag the right one.
    """
    domain = Domain(
        axes={
            "x": Axis.listed((1.0,)),
            "y": Axis.listed((2.0,)),
            "t": Axis.listed(("2020-01-01T00:00:00Z",)),
        },
        domain_type="PointSeries",
        referencing=(
            ReferenceSystemConnection(
                coordinates=("x", "y", "t"), system=ReferenceSystem.geographic()
            ),
            ReferenceSystemConnection(
                coordinates=("t",),
                system=ReferenceSystem.temporal(calendar="Gregorian"),
            ),
        ),
    )
    issues = validate(domain).issues

    assert [i.at for i in issues if isinstance(i, DomainCoordinateReferencingKind)] == [
        "/referencing/0/coordinates/2"
    ]


def test_coordinate_referencing_kind_follows_the_coverage_domain_type() -> None:
    """A domain with no type of its own is checked under its coverage's type.

    Guards against gating on the domain's own ``domainType`` rather than the
    effective one.
    """
    coverage = Coverage(
        domain=Domain(
            axes={
                "x": Axis.listed((1.0,)),
                "y": Axis.listed((2.0,)),
                "t": Axis.listed(("2020-01-01T00:00:00Z",)),
            },
            referencing=(
                ReferenceSystemConnection(
                    coordinates=("x", "y", "t"), system=ReferenceSystem.geographic()
                ),
            ),
        ),
        domain_type="PointSeries",
        ranges={},
        parameters={},
    )
    codes = {i.code for i in validate(coverage).issues}

    assert "domain.coordinate-referencing-kind" in codes


def test_coordinate_not_referenced_points_at_the_axis() -> None:
    """Each reserved coordinate that no connection lists is flagged at its axis.

    Common Domain Types Section 2 requires ``x`` and ``y`` to be referenced by a
    spatial CRS, so a Grid whose only connection references ``t`` gets one
    finding per spatial axis.
    """
    domain = Domain(
        axes={
            "x": Axis.listed((1.0,)),
            "y": Axis.listed((2.0,)),
            "t": Axis.listed(("2020-01-01T00:00:00Z",)),
        },
        domain_type="Grid",
        referencing=(
            ReferenceSystemConnection(
                coordinates=("t",),
                system=ReferenceSystem.temporal(calendar="Gregorian"),
            ),
        ),
    )

    assert validate(domain).issues == (
        DomainCoordinateNotReferenced(
            at="/axes/x",
            domain_type="Grid",
            coordinate="x",
            expected_types=("GeographicCRS", "ProjectedCRS"),
        ),
        DomainCoordinateNotReferenced(
            at="/axes/y",
            domain_type="Grid",
            coordinate="y",
            expected_types=("GeographicCRS", "ProjectedCRS"),
        ),
    )


def test_coordinate_not_referenced_points_into_a_composite() -> None:
    """A composite's unreferenced ``t`` is flagged at its ``coordinates`` entry.

    A composite axis defines several identifiers, so the axis alone would not
    say which one lacks a reference system.
    """
    domain = Domain(
        axes={
            "composite": Axis.tuple_(
                [("2020-01-01T00:00:00Z", 1.0, 2.0)], coordinates=("t", "x", "y")
            ),
        },
        domain_type="Trajectory",
        referencing=(
            ReferenceSystemConnection(
                coordinates=("x", "y"), system=ReferenceSystem.geographic()
            ),
        ),
    )
    issues = validate(domain).issues

    assert [i.at for i in issues if isinstance(i, DomainCoordinateNotReferenced)] == [
        "/axes/composite/coordinates/0"
    ]


def test_coordinate_not_referenced_reports_each_definition() -> None:
    """An identifier defined by two axes is flagged at each definition.

    The fix for each site may differ (reference it, or stop redefining it), so
    one finding per identifier would hide the second site.
    """
    domain = Domain(
        axes={
            "x": Axis.listed((1.0,)),
            "lon": Axis(values=(1.0,), coordinates=("x",)),
            "y": Axis.listed((2.0,)),
        },
        domain_type="Grid",
        referencing=(
            ReferenceSystemConnection(
                coordinates=("y",), system=ReferenceSystem.geographic()
            ),
        ),
    )
    issues = validate(domain).issues

    assert [i.at for i in issues if isinstance(i, DomainCoordinateNotReferenced)] == [
        "/axes/x",
        "/axes/lon/coordinates/0",
    ]


def test_coordinate_not_referenced_stays_quiet_without_referencing() -> None:
    """A domain without ``referencing`` gets only ``domain.missing-referencing``.

    Guards against repeating that one missing member as a finding per reserved
    coordinate.
    """
    domain = Domain(
        axes={
            "x": Axis.listed((1.0,)),
            "y": Axis.listed((2.0,)),
            "t": Axis.listed(("2020-01-01T00:00:00Z",)),
        },
        domain_type="PointSeries",
    )

    assert [i.code for i in validate(domain).issues] == ["domain.missing-referencing"]


@pytest.mark.parametrize("domain_type", ["uor:Swath", None], ids=["custom", "absent"])
def test_coordinate_referencing_needs_a_registered_domain_type(
    domain_type: str | None,
) -> None:
    """Without a registered domain type, the reserved identifiers mean nothing.

    Section 2 states its rules for the spec's own domain types, so a custom or
    absent ``domainType`` leaves ``z`` unreferenced and ``t`` on a spatial CRS
    without either finding.
    """
    domain = Domain(
        axes={
            "x": Axis.listed((1.0,)),
            "y": Axis.listed((2.0,)),
            "z": Axis.listed((3.0,)),
            "t": Axis.listed((4.0,)),
        },
        domain_type=domain_type,
        referencing=(
            ReferenceSystemConnection(
                coordinates=("x", "y", "t"), system=ReferenceSystem.geographic()
            ),
        ),
    )
    codes = {i.code for i in validate(domain).issues}

    assert "domain.coordinate-not-referenced" not in codes
    assert "domain.coordinate-referencing-kind" not in codes


def test_tiled_ndarray_tile_shape_too_large() -> None:
    arr = TiledNdArray(
        data_type="float",
        axis_names=("t", "x"),
        shape=(4, 2),
        tile_sets=(TileSet(tile_shape=(5, None), url_template="{t}.covjson"),),
    )
    (issue,) = validate(arr).issues

    # A payload field name *is* its wire name (`_Issue` sets no `rename`), so a
    # rename breaks a published format. Nothing else pins one:
    # `test_report_roundtrips_through_json` compares structs, so renaming both
    # sides passes it.
    assert msgspec.json.decode(msgspec.json.encode(issue)) == {
        "code": "tiled-ndarray.tile-shape-too-large",
        "tile_size": 5,
        "axis_size": 4,
        "at": "/tileSets/0/tileShape/0",
    }


def test_tiled_ndarray_url_template_missing_variable() -> None:
    arr = TiledNdArray(
        data_type="float",
        axis_names=("t", "x"),
        shape=(4, 2),
        tile_sets=(TileSet(tile_shape=(1, None), url_template="tile.covjson"),),
    )
    (issue,) = validate(arr).issues

    assert issue.code == "tiled-ndarray.url-template-missing-variable"
    assert issue.at == "/tileSets/0/urlTemplate"


def test_tiled_ndarray_url_template_missing_variable_reports_a_name_once() -> None:
    # Spec 6.3 quantifies the variable's presence over axis *names*, so two axes
    # sharing one draw a single finding: adding `{x}` satisfies the MUST for both
    # at once, and the payload carries no index that could tell two apart anyway.
    # `shape=(1, 1)` keeps `duplicate-subdivided-axis` silent (each axis yields
    # one tile, so their ordinals cannot differ), leaving the cardinality of this
    # finding as the only thing under test: the unpack is the assertion.
    arr = TiledNdArray(
        data_type="float",
        axis_names=("x", "x"),
        shape=(1, 1),
        tile_sets=(TileSet(tile_shape=(1, 1), url_template="tile.covjson"),),
    )

    (issue,) = validate(arr).issues

    assert isinstance(issue, TiledNdArrayUrlTemplateMissingVariable)
    assert issue.axis == "x"
    assert issue.at == "/tileSets/0/urlTemplate"


def test_tiled_ndarray_shape_rank_mismatch() -> None:
    arr = TiledNdArray(
        data_type="float",
        axis_names=("t",),
        shape=(4, 2),
        tile_sets=(TileSet(tile_shape=(1, None), url_template="{t}.covjson"),),
    )
    codes = {i.code for i in validate(arr).issues}

    assert "tiled-ndarray.shape-rank" in codes


def test_tiled_ndarray_non_positive_tile_size() -> None:
    arr = TiledNdArray(
        data_type="float",
        axis_names=("t", "x"),
        shape=(4, 2),
        tile_sets=(TileSet(tile_shape=(0, None), url_template="{t}.covjson"),),
    )
    (issue,) = validate(arr).issues

    assert issue.code == "tiled-ndarray.tile-shape-not-positive"
    assert issue.at == "/tileSets/0/tileShape/0"


def test_tiled_ndarray_url_template_unknown_variable() -> None:
    arr = TiledNdArray(
        data_type="float",
        axis_names=("t", "x"),
        shape=(4, 2),
        tile_sets=(TileSet(tile_shape=(1, None), url_template="{t}-{z}.covjson"),),
    )
    (issue,) = validate(arr).issues

    assert issue.code == "tiled-ndarray.url-template-unknown-variable"
    assert issue.at == "/tileSets/0/urlTemplate"


def test_tiled_ndarray_unknown_variable_suppressed_on_rank_mismatch() -> None:
    # With axisNames/shape misaligned, "which axes are subdivided" is unreliable,
    # so the reverse check is skipped to avoid false positives: only the
    # shape-rank issue is reported.
    arr = TiledNdArray(
        data_type="float",
        axis_names=("t",),
        shape=(4, 2),
        tile_sets=(TileSet(tile_shape=(1, None), url_template="{t}-{x}.covjson"),),
    )
    codes = {i.code for i in validate(arr).issues}

    assert "tiled-ndarray.url-template-unknown-variable" not in codes
    assert "tiled-ndarray.shape-rank" in codes


def test_tiled_ndarray_duplicate_axis_suppressed_on_rank_mismatch() -> None:
    # Three `axisNames` entries but two `shape` entries, so no name can be
    # trusted to belong to any axis. That mismatch is the whole defect, reported
    # as `tiled-ndarray.shape-rank`, and the duplicate-axis check has to sit it
    # out: the two leading `x` entries look like a collision, but only because
    # pairing names with axes stops at the shorter of the two. The same `rank_ok`
    # gate guards `tiled-ndarray.url-template-unknown-variable`.
    arr = TiledNdArray(
        data_type="float",
        axis_names=("x", "x", "y"),
        shape=(2, 2),
        tile_sets=(TileSet(tile_shape=(1, 1), url_template="{x}.covjson"),),
    )
    codes = {i.code for i in validate(arr).issues}

    assert "tiled-ndarray.duplicate-subdivided-axis" not in codes
    assert "tiled-ndarray.shape-rank" in codes


def test_tiled_ndarray_well_formed_is_clean() -> None:
    arr = TiledNdArray(
        data_type="float",
        axis_names=("t", "x"),
        shape=(4, 2),
        tile_sets=(TileSet(tile_shape=(1, None), url_template="{t}.covjson"),),
    )

    assert validate(arr).issues == ()


# `tiled-ndarray.tile-shape-too-large` is deliberately absent: `assemble` does not
# refuse it, it caps the last tile to the cells the axis has left, so it is a
# validate()-only rule with no assembly counterpart to agree with.
@pytest.mark.parametrize(
    ("axis_names", "shape", "tile_shape", "url_template", "code"),
    [
        (("x", "y"), (2,), (1,), "{x}.covjson", "tiled-ndarray.shape-rank"),
        (("x",), (2,), (0,), "{x}.covjson", "tiled-ndarray.tile-shape-not-positive"),
        (
            ("x",),
            (2,),
            (1,),
            "{z}.covjson",
            "tiled-ndarray.url-template-unknown-variable",
        ),
        # A non-positive extent on a subdivided axis lays out no tiles, so only
        # an up-front template check reaches these two. Before the rules were
        # shared, `assemble` accepted both while `validate` flagged them (#221).
        (
            ("x",),
            (0,),
            (1,),
            "{z}.covjson",
            "tiled-ndarray.url-template-unknown-variable",
        ),
        (
            ("x",),
            (-1,),
            (1,),
            "{z}.covjson",
            "tiled-ndarray.url-template-unknown-variable",
        ),
        # Not one of the shared rules: `assemble` refuses this through the
        # distinct-URL check, which is deliberately its own. The two are
        # incomparable, so this row holds only because the variable-less axis
        # carries two tiles and they collide. When it carries one they do not --
        # see test_validate_reports_a_single_tile_axis_assemble_accepts.
        (
            ("t", "x"),
            (2, 2),
            (1, None),
            "tile.covjson",
            "tiled-ndarray.url-template-missing-variable",
        ),
    ],
    ids=(
        "shape-rank",
        "tile-shape-not-positive",
        "url-template-unknown-variable",
        "unknown-variable-zero-extent",
        "unknown-variable-negative-extent",
        "url-template-missing-variable",
    ),
)
def test_validate_and_assemble_agree_on_a_malformed_tiling(
    axis_names: tuple[str, ...],
    shape: tuple[int, ...],
    tile_shape: tuple[int | None, ...],
    url_template: str,
    code: str,
) -> None:
    # The invariant tying the two consumers of `_tiling`: a tiling
    # `validate` reports under a shared rule is one `assemble` refuses to lay out.
    arr = TiledNdArray(
        data_type="float",
        axis_names=axis_names,
        shape=shape,
        tile_sets=(TileSet(tile_shape=tile_shape, url_template=url_template),),
    )

    assert code in {issue.code for issue in validate(arr).issues}

    # Every rule raises before any fetch, so the store is never read.
    with pytest.raises(ValueError, match="the tiling cannot be laid out"):
        arr.assemble(store_fetcher({}))


def test_validate_reports_a_single_tile_axis_assemble_accepts() -> None:
    # The direction the distinct-URL check cannot cover. ``x`` is subdivided, so
    # spec 6.3 requires a template variable for it, but one cell at tile size 1
    # is one tile, so its ordinal never varies and no two URLs collide. The two
    # consumers answer different questions here and both answer correctly:
    # `validate` judges conformance and reports the MUST, while `assemble` judges
    # whether a tiling lays out, and this one lays out to the right array.
    arr = TiledNdArray(
        data_type="float",
        axis_names=("t", "x"),
        shape=(2, 1),
        tile_sets=(TileSet(tile_shape=(1, 1), url_template="{t}.cov"),),
    )

    assert "tiled-ndarray.url-template-missing-variable" in {
        issue.code for issue in validate(arr).issues
    }

    store = {
        f"{ordinal}.cov": msgspec.json.encode(
            NdArray(
                data_type="float",
                values=(value,),
                shape=(1, 1),
                axis_names=("t", "x"),
            )
        )
        for ordinal, value in enumerate((10.0, 20.0))
    }
    report = arr.assemble(store_fetcher(store))

    assert report.array.values == (10.0, 20.0)
    assert report.failures == ()


def test_validate_reports_two_subdivided_axes_sharing_a_name() -> None:
    # Every existing finding passes: `axisNames` rank-matches `shape`, both tile
    # sizes are positive and within bounds, and the template does carry a variable
    # for each subdivided axis name. What no template can satisfy is spec 6.3's
    # `urlTemplate` MUST, since `{x}` would have to carry axis 0's ordinal and
    # axis 1's at once. So the pointer blames the `tileShape` that subdivides
    # both, not the template, which has no value it could be corrected to.
    arr = TiledNdArray(
        data_type="float",
        axis_names=("x", "x"),
        shape=(2, 2),
        tile_sets=(TileSet(tile_shape=(1, 1), url_template="{x}.covjson"),),
    )

    (issue,) = validate(arr).issues

    assert isinstance(issue, TiledNdArrayDuplicateSubdividedAxis)
    assert (issue.axis, issue.axis_indices) == ("x", (0, 1))
    assert issue.at == "/tileSets/0/tileShape"

    # `assemble` reads the same rule, so it rejects the tiling before any fetch
    # rather than discovering the collapse in the URLs it expands to. Its own
    # distinct-URL check stays, for the cause this finding cannot see: a template
    # that omits a variable outright.
    with pytest.raises(ValueError, match="cannot address subdivided"):
        arr.assemble(store_fetcher({}))


def test_validate_reports_each_offending_tile_set_separately() -> None:
    # The property the `/tileSets/{ts}/tileShape` pointer was chosen for, and what
    # ruled out `/axisNames`: the rule is per tile set, so two tile sets colliding
    # on the same repeated name are two findings, not one. An `/axisNames` pointer
    # would have had to collapse them, losing which tile set to fix.
    #
    # Deliberately narrower than "names the right index among several", which is
    # the generic gap #227 covers for every finding carrying a tile-set index.
    arr = TiledNdArray(
        data_type="float",
        axis_names=("x", "x"),
        shape=(2, 2),
        tile_sets=(
            TileSet(tile_shape=(1, 1), url_template="a{x}.covjson"),
            TileSet(tile_shape=(1, 1), url_template="b{x}.covjson"),
        ),
    )

    assert [issue.at for issue in validate(arr).issues] == [
        "/tileSets/0/tileShape",
        "/tileSets/1/tileShape",
    ]


@pytest.mark.parametrize(
    ("shape", "tile_shape", "tile_values", "expected"),
    [
        # Both `x` axes are subdivided, but each into a single tile, so spec
        # 6.3's per-axis variable value is 0 for both and one `{x}` satisfies it.
        # This is the case that makes the rule about ordinals rather than about a
        # repeated name.
        ((1, 1), (1, 1), ((7.0,),), (7.0,)),
        # Axis 1 spans whole, so it contributes no variable at all and `{x}`
        # carries axis 0's ordinal alone: a repeated name is unsatisfiable only
        # once two or more of its axes are subdivided.
        ((2, 2), (1, None), ((1.0, 2.0), (3.0, 4.0)), (1.0, 2.0, 3.0, 4.0)),
    ],
    ids=("each-axis-one-tile", "only-one-subdivided"),
)
def test_validate_is_silent_on_a_conformant_repeated_axis_name(
    shape: tuple[int, ...],
    tile_shape: tuple[int | None, ...],
    tile_values: tuple[tuple[float, ...], ...],
    expected: tuple[float, ...],
) -> None:
    arr = TiledNdArray(
        data_type="float",
        axis_names=("x", "x"),
        shape=shape,
        tile_sets=(TileSet(tile_shape=tile_shape, url_template="{x}.covjson"),),
    )

    # Both consumers agree the document is fine, so neither narrowing is a
    # finding `assemble` then has to disagree with.
    assert validate(arr).issues == ()

    store = {
        f"{ordinal}.covjson": msgspec.json.encode(
            NdArray(
                data_type="float",
                values=values,
                # A null tileShape entry spans the whole axis (spec 6.3), so the
                # tile document's shape is not the tile shape verbatim.
                shape=tuple(
                    axis if tile is None else tile
                    for tile, axis in zip(tile_shape, shape, strict=True)
                ),
                axis_names=("x", "x"),
            )
        )
        for ordinal, values in enumerate(tile_values)
    }
    report = arr.assemble(store_fetcher(store))

    assert report.array.values == expected
    assert report.failures == ()


def test_tiled_ndarray_range_inside_coverage_is_validated() -> None:
    temp = Parameter.continuous(
        ObservedProperty(label=i18n("Air temperature")), Unit(symbol="K")
    )
    cov = Coverage(
        domain=Domain.point(
            x=Axis.listed((1.0,)), y=Axis.listed((2.0,)), referencing=_REF
        ),
        ranges={
            "t": TiledNdArray(
                data_type="float",
                axis_names=("t", "x"),
                shape=(4, 2),
                tile_sets=(TileSet(tile_shape=(5, None), url_template="{t}.covjson"),),
            )
        },
        parameters={"t": temp},
    )
    issue = next(
        i
        for i in validate(cov).issues
        if i.code == "tiled-ndarray.tile-shape-too-large"
    )

    assert issue.at == "/ranges/t/tileSets/0/tileShape/0"


def test_raise_on_errors_raises_the_errors() -> None:
    """The warning stays behind, so passing every issue would fail the guard."""
    error = DomainMissingAxis(at="/axes/y", domain_type="Grid", axis="y")
    warning = TemporalLexicalForm(at="/axes/t/values/0", value="2020-13-01")
    report = ValidationReport(issues=(error, warning))

    with pytest.raises(CovJSONValidationError) as excinfo:
        report.raise_on_errors()

    assert excinfo.value.issues == (error,)


@pytest.mark.parametrize(
    "issues",
    [(), (TemporalLexicalForm(at="/axes/t/values/0", value="2020-13-01"),)],
)
def test_raise_on_errors_returns_a_report_without_errors(
    issues: tuple[Issue, ...],
) -> None:
    """A valid report passes through, so a call can chain on it."""
    report = ValidationReport(issues=issues)

    assert report.raise_on_errors() is report


def test_i18n_invalid_tag_in_parameter_label() -> None:
    temp = Parameter.continuous(
        ObservedProperty(label=i18n("Air temperature")),
        Unit(symbol="K"),
        label={"en_US": "Air temperature"},
    )
    cov = Coverage(
        domain=Domain.point(
            x=Axis.listed((1.0,)), y=Axis.listed((2.0,)), referencing=_REF
        ),
        ranges={},
        parameters={"t": temp},
    )
    (issue,) = validate(cov).issues

    assert issue.code == "i18n.invalid-language-tag"
    assert issue.at == "/parameters/t/label/en_US"


def test_i18n_invalid_tag_in_category_label() -> None:
    land_cover = ObservedProperty(
        label=i18n("Land cover"),
        categories=(Category(id="1", label={"en_US": "Water"}),),
    )
    cov = Coverage(
        domain=Domain.point(
            x=Axis.listed((1.0,)), y=Axis.listed((2.0,)), referencing=_REF
        ),
        ranges={},
        parameters={"lc": Parameter.categorical(land_cover, {"1": 1})},
    )
    (issue,) = validate(cov).issues

    assert issue.code == "i18n.invalid-language-tag"
    assert issue.at == "/parameters/lc/observedProperty/categories/0/label/en_US"


def test_i18n_invalid_tag_in_identifier_rs_description() -> None:
    # Only an identifier RS carries a ``description`` (Spec 5.3). The CRS types do
    # not (Spec 5.1), so this is the reference-system ``description`` i18n path.
    # The identifier RS references an extra ``c`` axis, because a Point's ``x``
    # and ``y`` need a horizontal CRS (Common Domain Types Section 2).
    ref = (
        ReferenceSystemConnection(
            coordinates=("x", "y"), system=ReferenceSystem.geographic()
        ),
        ReferenceSystemConnection(
            coordinates=("c",),
            system=ReferenceSystem.identifier(
                target_concept=Concept(label={"en": "land cover"}),
                description={"en_US": "WGS 84"},
            ),
        ),
    )
    domain = Domain(
        axes={
            "x": Axis.listed((1.0,)),
            "y": Axis.listed((2.0,)),
            "c": Axis.listed(("forest",)),
        },
        domain_type="Point",
        referencing=ref,
    )
    (issue,) = validate(domain).issues

    assert issue.code == "i18n.invalid-language-tag"
    assert issue.at == "/referencing/1/system/description/en_US"


@pytest.mark.parametrize(
    ("system", "code", "member"),
    [
        (ReferenceSystem(type_="TemporalRS"), "temporal.missing-calendar", "calendar"),
        (
            ReferenceSystem(type_="IdentifierRS"),
            "identifier.missing-target-concept",
            "targetConcept",
        ),
    ],
)
def test_refine_and_validate_agree_on_a_malformed_known_rs(
    system: ReferenceSystem, code: str, member: str
) -> None:
    # One rule (missing_required_member) drives both sides, so they cannot
    # disagree: refine renders a malformed known type opaque (is_custom() False, a
    # malformed known type rather than a custom one), and validate reports the same
    # missing member. A custom domainType isolates the reference-system error from
    # any axis-rule checks.
    refined = system.refine()
    assert isinstance(refined, OpaqueRS)
    assert not refined.is_custom()

    domain = Domain(
        axes={"x": Axis.listed(("a",))},
        domain_type="http://example/Custom",
        referencing=(ReferenceSystemConnection(coordinates=("x",), system=system),),
    )
    (issue,) = validate(domain).issues

    assert issue.code == code
    assert issue.at == f"/referencing/0/system/{member}"
    assert issue.severity is Severity.ERROR


def test_malformed_identifier_rs_still_reports_i18n() -> None:
    # A missing required member does not suppress the i18n checks: a bad language
    # tag on a targetConcept-less identifier RS is reported alongside the structural
    # error, since i18n validity is independent of the missing member.
    domain = Domain(
        axes={"x": Axis.listed(("a",))},
        domain_type="http://example/Custom",
        referencing=(
            ReferenceSystemConnection(
                coordinates=("x",),
                system=ReferenceSystem(type_="IdentifierRS", label={"en_US": "x"}),
            ),
        ),
    )

    codes = {i.code for i in validate(domain).issues}

    assert codes == {"identifier.missing-target-concept", "i18n.invalid-language-tag"}


@pytest.mark.parametrize(
    "calendar", ["gregorian", "http://example.org/calendars/Gregorian"]
)
def test_gregorian_calendar_in_another_form_is_reported(calendar: str) -> None:
    # Spec 5.2: "If the Gregorian calender is used, then "calendar" MUST have the
    # value "Gregorian" and cannot be a URI." Each value identifies that calendar in
    # a form the MUST excludes: lower-cased, or as a URI.
    domain = _temporal_domain(ReferenceSystem.temporal(calendar=calendar))
    (issue,) = validate(domain).issues

    assert isinstance(issue, TemporalGregorianCalendarForm)
    assert issue.calendar == calendar
    assert issue.at == "/referencing/0/system/calendar"
    assert issue.severity is Severity.ERROR


@pytest.mark.parametrize("calendar", ["Gregorian", "standard", "proleptic_gregorian"])
def test_gregorian_literal_and_cf_calendar_names_are_silent(calendar: str) -> None:
    # "Gregorian" is the required form. Only the spec's own name for the calendar
    # triggers the rule, because the check does not map another vocabulary onto the
    # spec's Gregorian. "standard" and "proleptic_gregorian" are CF names (and CF's
    # "standard" is a mixed Julian/Gregorian calendar).
    domain = _temporal_domain(ReferenceSystem.temporal(calendar=calendar))
    codes = {i.code for i in validate(domain).issues}

    assert "temporal.gregorian-calendar-form" not in codes


def test_utc_time_scale_is_reported() -> None:
    # Spec 5.2: "If the time scale is UTC, the "timeScale" member MUST be omitted."
    # The spec identifies UTC by this URI alone.
    system = ReferenceSystem.temporal(
        calendar="Gregorian", time_scale="http://www.opengis.net/def/trs/BIPM/0/UTC"
    )
    (issue,) = validate(_temporal_domain(system)).issues

    assert isinstance(issue, TemporalTimeScaleNotOmitted)
    assert issue.at == "/referencing/0/system/timeScale"
    assert issue.severity is Severity.ERROR


def test_non_utc_time_scale_is_silent() -> None:
    # Spec 5.2 lets a temporal RS state any other time scale, here TAI.
    system = ReferenceSystem.temporal(
        calendar="Gregorian", time_scale="http://www.opengis.net/def/trs/BIPM/0/TAI"
    )

    assert validate(_temporal_domain(system)).issues == ()


def test_malformed_temporal_rs_still_reports_utc_time_scale() -> None:
    # A missing calendar does not suppress the time-scale check, because the two
    # Spec 5.2 MUSTs are independent. So a calendar-less temporal RS stating UTC
    # draws both. It refines to OpaqueRS, so a check reading only the refined
    # TemporalRS would drop the time-scale finding.
    system = ReferenceSystem(
        type_="TemporalRS", time_scale="http://www.opengis.net/def/trs/BIPM/0/UTC"
    )
    codes = {i.code for i in validate(_temporal_domain(system)).issues}

    assert codes == {"temporal.missing-calendar", "temporal.time-scale-not-omitted"}


def test_i18n_invalid_tag_in_identifier_rs_identifiers() -> None:
    # A custom-URI domain_type satisfies the domainType SHOULD (else a
    # domain.missing-domain-type warning) without imposing the axis-rule checks a
    # well-known type like "Point" would, isolating the i18n check.
    ref = (
        ReferenceSystemConnection(
            coordinates=("x",),
            system=ReferenceSystem.identifier(
                target_concept=Concept(label=i18n("Land cover")),
                identifiers={"1": Concept(label={"en_US": "Water"})},
            ),
        ),
    )
    domain = Domain(
        axes={"x": Axis.listed((1.0,))},
        domain_type="http://example/Custom",
        referencing=ref,
    )
    (issue,) = validate(domain).issues

    assert issue.code == "i18n.invalid-language-tag"
    assert issue.at == "/referencing/0/system/identifiers/1/label/en_US"


def test_i18n_valid_tags_including_und_are_not_flagged() -> None:
    temp = Parameter.continuous(
        ObservedProperty(label=i18n("Air temperature", en="Air temperature")),
        Unit(label={"en": "kelvin"}, symbol="K"),
    )
    # A custom-URI domain_type keeps the document clean (no missing-domainType
    # warning) without triggering axis rules, so this isolates the i18n check.
    domain = Domain(
        axes={"x": Axis.listed((1.0,))},
        domain_type="http://example/Custom",
        referencing=_REF,
    )
    cov = Coverage(domain=domain, ranges={}, parameters={"t": temp})

    assert validate(cov).issues == ()


def test_i18n_invalid_tag_in_parameter_group_checked_even_without_parameters() -> None:
    domain = Domain(axes={"x": Axis.listed((1.0,))}, referencing=_REF)
    cov = Coverage(
        domain=domain,
        ranges={},
        parameter_groups=(ParameterGroup(members=("a",), label={"en_US": "grp"}),),
    )
    issues = validate(cov).issues
    codes = {i.code for i in issues}

    assert "coverage.missing-parameters" in codes
    assert "i18n.invalid-language-tag" in codes
    assert [i.at for i in issues if isinstance(i, I18nInvalidLanguageTag)] == [
        "/parameterGroups/0/label/en_US"
    ]


def test_i18n_empty_map_is_flagged() -> None:
    # Built via the raw constructor (bypassing the `i18n()` builder, which
    # itself rejects an empty map) to exercise validate()'s own check.
    temp = Parameter.continuous(
        ObservedProperty(label=i18n("Air temperature")),
        Unit(label={}, symbol="K"),
    )
    cov = Coverage(
        domain=Domain.point(
            x=Axis.listed((1.0,)), y=Axis.listed((2.0,)), referencing=_REF
        ),
        ranges={},
        parameters={"t": temp},
    )
    (issue,) = validate(cov).issues

    assert issue.code == "i18n.empty"
    assert issue.at == "/parameters/t/unit/label"


def test_report_roundtrips_through_json() -> None:
    # A report encodes to JSON (each finding tagged by its `code`) and decodes
    # back to the exact concrete variants: the serialization payoff of the
    # tagged-union model.
    domain = Domain(axes={"x": Axis.listed((1.0,))}, domain_type="Grid")
    report = validate(domain)

    restored = msgspec.json.decode(msgspec.json.encode(report), type=ValidationReport)

    assert restored == report
    assert [type(i) for i in restored.issues] == [type(i) for i in report.issues]


def test_report_ok_and_empty_for_valid_document() -> None:
    grid = Domain.grid(
        x=Axis.regular(0, 10, 3), y=Axis.regular(0, 10, 3), referencing=_REF
    )
    report = validate(grid)

    assert report.ok is True
    assert report.issues == ()
    assert report.errors == ()
    assert report.warnings == ()


def test_report_not_ok_when_an_error_is_present() -> None:
    domain = Domain(
        axes={"x": Axis.listed((1.0,))}, domain_type="Grid", referencing=_REF
    )
    report = validate(domain)

    assert report.ok is False
    # The one missing-axis error is the whole report. No warnings.
    assert report.errors == report.issues
    assert report.warnings == ()


def test_report_ok_when_only_warnings_are_present() -> None:
    # A domain with referencing but no domainType draws only the
    # `domain.missing-domain-type` warning. A warnings-only document is valid.
    domain = Domain(axes={"x": Axis.listed((1.0,))}, referencing=_REF)
    report = validate(domain)

    assert [i.severity for i in report.issues] == [Severity.WARNING]
    assert report.ok is True
    assert report.errors == ()
    assert report.warnings == report.issues


def test_report_has_no_truth_value() -> None:
    # `if report` conflates "has findings" with "is valid" (a __len__-based
    # truthiness would answer the former while reading like the latter), so the
    # report refuses a boolean and directs callers to `ok`.
    grid = Domain.grid(
        x=Axis.regular(0, 10, 3), y=Axis.regular(0, 10, 3), referencing=_REF
    )
    report = validate(grid)

    with pytest.raises(ValueError, match="ambiguous"):
        bool(report)


def test_every_finding_kind_is_exhaustively_matchable() -> None:
    # `_describe` matches every `Issue` variant with an `assert_never` default,
    # so adding a finding kind without handling it is a (strict) type error.
    # This document produces two `domain.*` findings.
    domain = Domain(axes={"x": Axis.listed((1.0,))}, domain_type="Grid")

    assert {_describe(i) for i in validate(domain).issues} == {"domain"}


# One instance of every `Issue` variant, for the `__str__` render tests below.
# Payloads are distinctive but arbitrary. The `at` pointer is the whole-document
# root throughout. Kept complete by `test_issue_samples_cover_every_variant`.
_ISSUE_SAMPLES: tuple[Issue, ...] = (
    DomainMissingAxis(at="/", domain_type="Grid", axis="y"),
    DomainAxisNotSingle(at="/", domain_type="Point", axis="x"),
    DomainCompositeDataType(at="/", domain_type="Trajectory", expected="tuple"),
    DomainCompositeCoordinates(
        at="/",
        domain_type="Trajectory",
        expected=(("t", "x", "y"), ("t", "x", "y", "z")),
        actual=("t", "x"),
    ),
    DomainCompositeOrdering(at="/", domain_type="Trajectory", ordered_by="t"),
    DomainExtraAxisNotSingle(at="/", domain_type="Grid", axis="z"),
    DomainDuplicateCoordinate(at="/", coordinate="x", definitions=("a", "x")),
    DomainCoordinateNotReferenced(
        at="/",
        domain_type="Grid",
        coordinate="x",
        expected_types=("GeographicCRS", "ProjectedCRS"),
    ),
    DomainMissingReferencing(at="/"),
    DomainCoordinateReferencingKind(
        at="/",
        domain_type="Grid",
        coordinate="x",
        expected_types=("GeographicCRS", "ProjectedCRS"),
        system_type="VerticalCRS",
    ),
    DomainMissingDomainType(at="/"),
    AxisNotMonotonic(at="/", axis="x"),
    AxisCompositeValueShape(at="/", axis="composite", data_type="tuple"),
    AxisCompositeArity(at="/", axis="composite", expected=3, got=2),
    AxisPolygonPositionArity(at="/", axis="composite", expected=2, got=3),
    AxisPolygonRingTooShort(at="/", axis="composite", got=3),
    AxisPolygonRingNotClosed(at="/", axis="composite"),
    AxisBoundsLength(at="/", axis="x", expected=4, got=3),
    AxisFormConflict(at="/", axis="x", members=("start", "num")),
    AxisCoordinatesNotOmitted(at="/", axis="x"),
    TemporalMissingCalendar(at="/"),
    TemporalGregorianCalendarForm(at="/", calendar="gregorian"),
    TemporalTimeScaleNotOmitted(at="/"),
    IdentifierMissingTargetConcept(at="/"),
    NdArrayShapeRank(at="/"),
    NdArrayValueCount(at="/", expected=6, shape=(2, 3), got=5),
    TiledNdArrayShapeRank(at="/"),
    TiledNdArrayTileShapeTooLarge(at="/", tile_size=8, axis_size=4),
    TiledNdArrayTileShapeNotPositive(at="/", tile_size=0),
    TiledNdArrayUrlTemplateMissingVariable(at="/", axis="x"),
    TiledNdArrayUrlTemplateUnknownVariable(at="/", variable="q"),
    TiledNdArrayDuplicateSubdividedAxis(at="/", axis="x", axis_indices=(0, 1)),
    CoverageMissingParameters(at="/"),
    CoverageRangeWithoutParameter(at="/", key="temperature"),
    CoverageRangeAxisNotInDomain(at="/", axis="q"),
    CoverageRangeShapeMismatch(at="/", axis="x", range_size=3, domain_size=2),
    CoverageDomainTypeNotOmitted(at="/", domain_type="Point"),
    CoverageDomainTypeConflict(
        at="/", domain_type="Grid", collection_domain_type="Point"
    ),
    RangeValueTypeMismatch(at="/", value="NaN", data_type="integer"),
    RangeInvalidCategoryCode(at="/", value=7),
    TemporalLexicalForm(at="/", value="yesterday"),
    ParameterGroupUnknownMember(at="/", member="humidity"),
    ParameterCategoryEncodingUnknownId(at="/", key="99"),
    I18nInvalidLanguageTag(at="/", lang="english"),
    I18nEmpty(at="/"),
)


@pytest.mark.parametrize("issue", _ISSUE_SAMPLES, ids=lambda issue: issue.code)
def test_every_issue_variant_renders_a_message(issue: Issue) -> None:
    # Each variant's `__str__` builds a human-readable message from its payload.
    # basedpyright-strict already rejects a `__str__` that reads a field the variant
    # lacks, so this guards the runtime side the checker cannot see (a bad format
    # spec, or a join over the wrong shape) by rendering one sample of every kind.
    assert str(issue)


def test_issue_samples_cover_every_variant() -> None:
    # The render test is exhaustive only with one sample per variant, so tie the
    # sample set to the `Issue` union: a new finding kind fails here until a sample
    # is added (mirroring how `_describe`'s `assert_never` forces a new match arm).
    assert {type(i) for i in _ISSUE_SAMPLES} == set(get_args(Issue))


def test_axis_monotonic_check_is_opt_in() -> None:
    domain = _axis_domain(Axis.listed((0.0, 2.0, 1.0)), ReferenceSystem.geographic())

    # Off by default: the value array is not scanned.
    assert "axis.not-monotonic" not in {i.code for i in validate(domain).issues}

    # Opt in: the reversal is flagged as an error, at the offending index.
    (issue,) = [
        i
        for i in validate(domain, check_values=True).issues
        if isinstance(i, AxisNotMonotonic)
    ]
    assert issue.axis == "x"
    assert issue.at == "/axes/x/values/2"
    assert issue.severity is Severity.ERROR


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ((0.0, 1.0, 2.0), []),  # increasing
        ((2.0, 1.0, 0.0), []),  # decreasing is monotonic too
        ((0.0, 2.0, 1.0), ["/axes/x/values/2"]),  # reversal at index 2
        ((0.0, 1.0, 1.0, 3.0), []),  # equal-adjacent ok (non-strict default)
        ((5.0,), []),  # a single value is trivially ordered
    ],
)
def test_numeric_axis_monotonicity(
    values: tuple[float, ...], expected: list[str]
) -> None:
    domain = _axis_domain(Axis.listed(values), ReferenceSystem.geographic())

    assert _not_monotonic_paths(domain) == expected


def test_regular_axis_is_skipped() -> None:
    # A regular (start/stop/num) axis has `values is None`, so the check skips it
    # (it is monotonic by construction regardless). This guards that skip: without
    # it the checker would reach `enumerate(None)` and raise.
    domain = _axis_domain(Axis.regular(10.0, 0.0, 5), ReferenceSystem.geographic())

    assert _not_monotonic_paths(domain) == []


def test_numeric_axis_with_nan_is_not_falsely_flagged() -> None:
    # NaN is unordered and not equal to itself, so it is skipped rather than
    # corrupting the walk: an otherwise-increasing axis is not flagged, and a real
    # reversal elsewhere is still reported at its true index.
    increasing = _axis_domain(
        Axis.listed((1.0, 2.0, float("nan"), 3.0)), ReferenceSystem.geographic()
    )
    assert _not_monotonic_paths(increasing) == []

    reversal = _axis_domain(
        Axis.listed((float("nan"), 1.0, 3.0, 2.0)), ReferenceSystem.geographic()
    )
    assert _not_monotonic_paths(reversal) == ["/axes/x/values/3"]


def test_strict_checker_flags_equal_adjacent_values() -> None:
    domain = _axis_domain(Axis.listed((0.0, 0.0, 1.0)), ReferenceSystem.geographic())

    # The default is non-strict, so equal-adjacent values pass.
    assert _not_monotonic_paths(domain) == []

    # A strict checker treats the repeat as a break, at the second value.
    assert _not_monotonic_paths(domain, require_monotonic(strict=True)) == [
        "/axes/x/values/1"
    ]


def test_time_axis_reversal_is_flagged() -> None:
    domain = _axis_domain(
        Axis.listed(
            (
                "2020-01-01T00:00:00Z",
                "2020-01-03T00:00:00Z",
                "2020-01-02T00:00:00Z",
            )
        ),
        ReferenceSystem.temporal(calendar="Gregorian"),
        coord="t",
    )

    assert _not_monotonic_paths(domain) == ["/axes/t/values/2"]


def test_time_axis_ordered_by_instant_not_string() -> None:
    # The instants 05:00Z, 07:00Z, 09:00Z increase, though the raw strings
    # ("05", "02", "09") do not: proof the check compares resolved instants, not
    # the lexical values (which would flag a reversal at index 2).
    domain = _axis_domain(
        Axis.listed(
            (
                "2020-01-01T05:00:00Z",
                "2020-01-01T02:00:00-05:00",
                "2020-01-01T09:00:00Z",
            )
        ),
        ReferenceSystem.temporal(calendar="Gregorian"),
        coord="t",
    )

    assert _not_monotonic_paths(domain) == []


def test_non_standard_calendar_time_axis_is_skipped() -> None:
    domain = _axis_domain(
        Axis.listed(
            (
                "2020-01-01T00:00:00Z",
                "2020-01-03T00:00:00Z",
                "2020-01-02T00:00:00Z",
            )
        ),
        ReferenceSystem.temporal(calendar="360_day"),
        coord="t",
    )

    assert _not_monotonic_paths(domain) == []


def test_mixed_awareness_time_axis_is_skipped() -> None:
    # An aware second-precision moment and naive day-precision moments are not
    # comparable, so the axis is skipped rather than raising or fabricating a
    # zone. Comparing a naive and an aware datetime would raise TypeError.
    domain = _axis_domain(
        Axis.listed(("2020-01-01", "2020-01-03T00:00:00Z", "2020-01-02")),
        ReferenceSystem.temporal(calendar="Gregorian"),
        coord="t",
    )

    assert _not_monotonic_paths(domain) == []


def test_malformed_temporal_value_is_not_double_reported() -> None:
    # A malformed value is the temporal.lexical-form check's finding. The
    # monotonic check compares only resolvable moments, so it is not re-reported.
    domain = _axis_domain(
        Axis.listed(("2020-01-01T00:00:00Z", "nope", "2020-01-02T00:00:00Z")),
        ReferenceSystem.temporal(calendar="Gregorian"),
        coord="t",
    )

    codes = {i.code for i in validate(domain, check_values=True).issues}

    assert "temporal.lexical-form" in codes
    assert "axis.not-monotonic" not in codes


def test_identifier_axis_with_integer_codes_is_not_flagged() -> None:
    # An identifier system defines no ordering, so integer codes in an arbitrary
    # order are conformant (keying on "the value is numeric" would false-positive).
    ids = ReferenceSystem.identifier(target_concept=Concept(label=i18n("class")))
    domain = _axis_domain(Axis.listed((3, 1, 2)), ids, coord="c")

    assert _not_monotonic_paths(domain) == []


def test_axis_without_reference_system_is_skipped() -> None:
    # The MUST is conditional on a reference system that defines an ordering, so a
    # numeric axis with no system in scope is not flagged.
    domain = Domain(axes={"x": Axis.listed((0.0, 2.0, 1.0))})

    assert _not_monotonic_paths(domain) == []


def test_custom_axis_order_checker_overrides_the_default() -> None:
    # The seam can flag what the default skips: here, an identifier axis, held to
    # a strictly-descending order by a caller-supplied policy.
    def strictly_descending(
        values: Sequence[AxisValue], system: ResolvedReferenceSystem | None
    ) -> int | None:
        for i in range(1, len(values)):
            previous, current = values[i - 1], values[i]

            if (
                isinstance(previous, (int, float))
                and isinstance(current, (int, float))
                and current >= previous
            ):
                return i

        return None

    ids = ReferenceSystem.identifier(target_concept=Concept(label=i18n("class")))
    domain = _axis_domain(Axis.listed((3, 2, 5)), ids, coord="c")

    assert _not_monotonic_paths(domain, strictly_descending) == ["/axes/c/values/2"]


@pytest.mark.parametrize(
    ("data_type", "expected"),
    [
        pytest.param(None, ["/axes/z/values/2"], id="omitted"),
        pytest.param("primitive", ["/axes/z/values/2"], id="primitive"),
        pytest.param("uor:Layer", [], id="custom"),
    ],
)
def test_monotonic_check_applies_only_to_a_primitive_data_type(
    data_type: str | None, expected: list[str]
) -> None:
    """Only an axis whose ``dataType`` is primitive must be ordered.

    Spec Section 6.1.1 states the ordering MUST only 'If "dataType" is
    "primitive"', the default, and states no ordering for a custom type. Guards
    against reporting ``axis.not-monotonic``, an error, on a custom-type axis.
    """
    domain = _axis_domain(
        Axis(values=(2.0, 0.0, 1.0), data_type=data_type),
        ReferenceSystem.vertical(),
        coord="z",
    )

    assert _not_monotonic_paths(domain) == expected


def test_custom_axis_order_checker_is_not_asked_about_a_custom_data_type() -> None:
    """A caller's ``axis_order_checker`` sees only primitive axes, as the default.

    The checker receives ``(values, system)`` and cannot tell a custom-type axis
    from a primitive one. Guards against it reporting ``axis.not-monotonic`` for an
    ordering the spec leaves open, and against the default and a custom checker
    disagreeing about which axes are checked.
    """
    domain = Domain(
        axes={
            "x": Axis.listed((0.0, 1.0)),
            "layer": Axis(values=(0.0, 1.0), data_type="uor:Layer"),
        }
    )

    # A checker that reports a break at index 1 on every axis it is asked about.
    assert _not_monotonic_paths(domain, lambda values, system: 1) == [
        "/axes/x/values/1"
    ]


@pytest.mark.parametrize(
    ("times", "expected"),
    [
        (("2020-01-01T00:00:00Z", "2020-01-02T00:00:00Z", "2020-01-03T00:00:00Z"), []),
        (("2020-01-03T00:00:00Z", "2020-01-02T00:00:00Z", "2020-01-01T00:00:00Z"), []),
        (
            ("2020-01-03T00:00:00Z", "2020-01-01T00:00:00Z", "2020-01-02T00:00:00Z"),
            ["/axes/composite/values/2/0"],
        ),
    ],
    ids=["monotonic-increasing", "monotonic-decreasing", "non-monotonic"],
)
def test_trajectory_composite_follows_its_t_ordering(
    times: tuple[str, ...], expected: list[str]
) -> None:
    """A Trajectory's composite values must stay in the order of their ``t``.

    Common Domain Types Section 2.7 requires it. Read like Spec 6.1.1's
    "increasing or decreasing", a trajectory may run backwards in time
    throughout, so only a change of direction is flagged, at the ``t`` component
    that breaks the order. Without the check, a zigzag in time validates cleanly.
    """
    domain = _composite_domain(
        "Trajectory", tuple((t, float(i), 20.0) for i, t in enumerate(times))
    )

    assert _composite_ordering_paths(domain) == expected


def test_section_composite_t_reversal_is_flagged() -> None:
    """Common Domain Types Section 2.8 states the Trajectory ordering rule again.

    The break is a domain-type finding that carries the type and the ordering
    coordinate, and it is not also filed as an ``axis.*`` finding. Guards against
    the check applying to Trajectory alone.
    """
    domain = _composite_domain(
        "Section",
        (
            ("2020-01-03T00:00:00Z", 1.0, 20.0),
            ("2020-01-01T00:00:00Z", 2.0, 21.0),
            ("2020-01-02T00:00:00Z", 3.0, 22.0),
        ),
    )

    issues = validate(domain, check_values=True).issues

    assert [i for i in issues if isinstance(i, DomainCompositeOrdering)] == [
        DomainCompositeOrdering(
            at="/axes/composite/values/2/0", domain_type="Section", ordered_by="t"
        )
    ]
    assert "axis.not-monotonic" not in {i.code for i in issues}


def test_composite_t_ordering_is_skipped_for_an_unregistered_domain_type() -> None:
    """Only a domain type whose rule sets ``composite_ordered_by`` is checked.

    The ordering MUST is stated for Trajectory and Section alone, so a custom
    domain type with a ``t`` in its composite is not held to it. Guards against
    flagging every tuple axis that includes ``t``, which would make
    ``raise_on_errors()`` raise on a document the spec does not constrain.
    """
    domain = _composite_domain(
        "https://example.org/Flight",
        (
            ("2020-01-03T00:00:00Z", 1.0, 20.0),
            ("2020-01-01T00:00:00Z", 2.0, 21.0),
            ("2020-01-02T00:00:00Z", 3.0, 22.0),
        ),
    )

    assert _composite_ordering_paths(domain) == []


def test_composite_t_ordering_follows_the_axis_order_checker() -> None:
    """The injected ``axis_order_checker`` governs the composite ``t`` too.

    A strict checker flags a repeated time the default accepts, and a checker
    that never reports silences a real reversal. Guards against the composite
    check bypassing the seam that governs every other axis.
    """
    repeat = _composite_domain(
        "Trajectory",
        (
            ("2020-01-01T00:00:00Z", 1.0, 20.0),
            ("2020-01-01T00:00:00Z", 2.0, 21.0),
            ("2020-01-02T00:00:00Z", 3.0, 22.0),
        ),
    )
    zigzag = _composite_domain(
        "Trajectory",
        (
            ("2020-01-03T00:00:00Z", 1.0, 20.0),
            ("2020-01-01T00:00:00Z", 2.0, 21.0),
            ("2020-01-02T00:00:00Z", 3.0, 22.0),
        ),
    )

    assert _composite_ordering_paths(repeat, require_monotonic(strict=True)) == [
        "/axes/composite/values/1/0"
    ]
    assert _composite_ordering_paths(zigzag) == ["/axes/composite/values/2/0"]
    assert _composite_ordering_paths(zigzag, lambda values, system: None) == []


def test_malformed_composite_values_keep_the_break_index() -> None:
    """A malformed composite value is skipped without shifting the pointer.

    An empty tuple and a bare number have no ``t`` component, and the
    ``axis.composite-*`` checks report them. The reversal after them is still
    flagged at its own index, not at its position among the well-formed values.
    """
    domain = _composite_domain(
        "Trajectory",
        (
            ("2020-01-03T00:00:00Z", 1.0, 20.0),
            (),
            7.0,
            ("2020-01-01T00:00:00Z", 2.0, 21.0),
            ("2020-01-02T00:00:00Z", 3.0, 22.0),
        ),
    )

    assert _composite_ordering_paths(domain) == ["/axes/composite/values/4/0"]


def test_composite_t_is_found_by_its_identifier() -> None:
    """The ``t`` component is located by ``coordinates``, not assumed first.

    A Trajectory whose identifiers are out of spec order draws
    ``domain.composite-coordinates``, and its time order is still checked at the
    ``t`` component's real position.
    """
    domain = _composite_domain(
        "Trajectory",
        (
            (1.0, 20.0, "2020-01-03T00:00:00Z"),
            (2.0, 21.0, "2020-01-01T00:00:00Z"),
            (3.0, 22.0, "2020-01-02T00:00:00Z"),
        ),
        coordinates=("x", "y", "t"),
    )

    assert _composite_ordering_paths(domain) == ["/axes/composite/values/2/2"]


def test_composite_without_t_is_skipped() -> None:
    """A Trajectory composite that lacks ``t`` has no time order to check.

    ``domain.composite-coordinates`` reports the missing identifier. Guards
    against the projection failing to find ``t`` and raising.
    """
    domain = _composite_domain(
        "Trajectory", ((2.0, 21.0), (1.0, 20.0), (3.0, 22.0)), coordinates=("x", "y")
    )

    assert _composite_ordering_paths(domain) == []


def test_composite_checker_receives_only_axis_values() -> None:
    """A custom checker receives only ``AxisValue`` components, as it is typed.

    Decoded from JSON, a ``null`` or nested-array ``t`` component is ``None`` or
    a ``list``, outside ``Sequence[AxisValue]``. Guards against handing those to
    a caller's checker, which trusts the declared type.
    """
    domain = msgspec.json.decode(
        b'{"type": "Domain", "domainType": "Trajectory",'
        b' "axes": {"composite": {"dataType": "tuple", "coordinates": ["t", "x", "y"],'
        b' "values": [["2020-01-01", 1, 2], [null, 2, 3], [["2020-01-02"], 3, 4]]}},'
        b' "referencing": [{"coordinates": ["t"],'
        b' "system": {"type": "TemporalRS", "calendar": "Gregorian"}}]}',
        type=Domain,
    )
    received: list[AxisValue] = []

    def spy(
        values: Sequence[AxisValue], system: ResolvedReferenceSystem | None
    ) -> int | None:
        received.extend(values)
        return None

    validate(domain, check_values=True, axis_order_checker=spy)

    assert received == ["2020-01-01", (), ()]


def test_tuple_axis_arity_mismatch_is_reported() -> None:
    axis = Axis(
        values=((1.0, 2.0), (3.0, 4.0)), data_type="tuple", coordinates=("t", "x", "y")
    )

    issues = _composite_issues(axis)

    assert [i.code for i in issues] == ["axis.composite-arity"] * 2
    assert isinstance(issues[0], AxisCompositeArity)
    assert (issues[0].expected, issues[0].got) == (3, 2)
    assert issues[0].at == "/axes/composite/values/0"


def test_tuple_axis_surplus_arity_is_reported() -> None:
    # validate()'s arity check compares each value's size to the coordinate
    # identifier count: a 3-tuple against one identifier is `axis.composite-arity`.
    axis = Axis(values=((1.0, 2.0, 3.0),), data_type="tuple", coordinates=("t",))

    issues = _composite_issues(axis)

    assert isinstance(issues[0], AxisCompositeArity)
    assert (issues[0].expected, issues[0].got) == (1, 3)


def test_tuple_axis_matching_arity_is_silent() -> None:
    # A legal tuple axis whose values match its coordinate count draws nothing.
    axis = Axis(values=((1.0,), (2.0,)), data_type="tuple", coordinates=("x",))

    assert _composite_issues(axis) == []


def test_tuple_axis_string_value_is_reported_as_shape_not_arity() -> None:
    # A str satisfies len() and indexing, so `len("abc") == 3` passes an arity
    # check against three identifiers and the bridges then read 'a'/'b'/'c' as
    # the components. Shape gates arity, so shape alone is reported: an arity
    # check over an unshaped value certifies the garbage rather than catching it.
    axis = Axis(values=("abc",), data_type="tuple", coordinates=("t", "x", "y"))

    issues = _composite_issues(axis)

    assert [i.code for i in issues] == ["axis.composite-value-shape"]
    assert isinstance(issues[0], AxisCompositeValueShape)
    assert issues[0].data_type == "tuple"


def test_legal_polygon_decoded_from_the_wire_is_silent() -> None:
    # Decoded from bytes rather than built from literals, deliberately: only
    # `AxisValue`'s outermost level is annotated (`tuple[Any, ...]`), so a
    # decoded polygon is a tuple of *lists* of lists. A shape check expecting a
    # tuple at every depth fires on this legal document, and a Python-literal
    # fixture would hide that.
    axis = msgspec.json.decode(
        b'{"values": [[[[100.0, 0.0], [101.0, 0.0], [101.0, 1.0], [100.0, 0.0]]]],'
        b' "dataType": "polygon", "coordinates": ["x", "y"]}',
        type=Axis,
    )

    assert _composite_issues(axis) == []


# A ring with no positions, typed so strict pyright sees a known element type
# rather than `list[Unknown]`. Defined before its use in the parametrize below.
_EMPTY_RING: list[list[float]] = []


@pytest.mark.parametrize(
    "value",
    [
        pytest.param((), id="no-rings"),
        pytest.param((_EMPTY_RING,), id="empty-ring"),
    ],
)
def test_polygon_axis_with_an_empty_array_is_reported(value: AxisValue) -> None:
    # `all()` over an empty sequence is vacuously true, so a polygon with no
    # rings, or a ring with no positions, would slip through a naive shape check
    # and reach shapely as an unpack error or an empty geometry. RFC 7946 (which
    # 6.1.1 defers to) requires a non-empty array at each level.
    axis = Axis(values=(value,), data_type="polygon", coordinates=("x", "y"))

    issues = _composite_issues(axis)

    assert [i.code for i in issues] == ["axis.composite-value-shape"]


def test_polygon_axis_given_a_bare_ring_is_reported() -> None:
    # One nesting level short: a ring supplied where a polygon (a sequence of
    # rings) belongs, so the ring's positions are read as rings.
    axis = Axis(
        values=(((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 0.0)),),
        data_type="polygon",
        coordinates=("x", "y"),
    )

    issues = _composite_issues(axis)

    assert [i.code for i in issues] == ["axis.composite-value-shape"]
    assert isinstance(issues[0], AxisCompositeValueShape)
    assert issues[0].data_type == "polygon"


@pytest.mark.parametrize("data_type", [None, "knmi:range"])
def test_non_composite_axis_draws_no_composite_issue(data_type: str | None) -> None:
    # Spec 6.1.1 defines no value structure for a custom dataType (it grants only
    # "Custom values MAY be used"), so no MUST constrains one and neither rule
    # applies. A primitive axis is likewise out of scope.
    assert _composite_issues(Axis(values=(1.0, 2.0), data_type=data_type)) == []


def test_composite_issues_are_gated_by_check_values() -> None:
    # Both rules scan every value, so they belong behind `check_values` (ADR-0002)
    # rather than in the default pass.
    axis = Axis(values=("abc",), data_type="tuple", coordinates=("t", "x", "y"))
    domain = Domain(axes={"composite": axis}, referencing=_REF)

    assert not [
        i for i in validate(domain).issues if i.code.startswith("axis.composite-")
    ]


# `_polygon_axis` is called at module-load time by the parametrize decorators
# below, so it precedes them (test helpers otherwise live after the tests).
def _polygon_axis(polygon: str, coords: str = '["x", "y"]') -> Axis:
    """Decode a one-value ``"polygon"`` axis from a wire polygon (a list of rings).

    Building from bytes rather than nested tuples mirrors production: only
    ``AxisValue``'s outermost level is annotated, so a decoded polygon is a tuple
    of *lists* of lists, the exact shape the depth-3 reads must handle.
    """
    wire = f'{{"values": [{polygon}], "dataType": "polygon", "coordinates": {coords}}}'

    return msgspec.json.decode(wire.encode(), type=Axis)


@pytest.mark.parametrize(
    ("axis", "codes"),
    [
        # A position longer than the two identifiers: surplus the bridge would drop.
        pytest.param(
            _polygon_axis(
                "[[[0.0,0.0,5.0],[1.0,0.0,5.0],[1.0,1.0,5.0],[0.0,0.0,5.0]]]"
            ),
            {"axis.polygon-position-arity"},
            id="position-too-long",
        ),
        # A position shorter than three identifiers: the bridge would IndexError.
        pytest.param(
            _polygon_axis(
                "[[[0.0,0.0],[1.0,0.0],[1.0,1.0],[0.0,0.0]]]", '["x", "y", "z"]'
            ),
            {"axis.polygon-position-arity"},
            id="position-too-short",
        ),
        # A ring of three positions (closed): fewer than the four a ring needs.
        pytest.param(
            _polygon_axis("[[[0.0,0.0],[1.0,0.0],[0.0,0.0]]]"),
            {"axis.polygon-ring-too-short"},
            id="ring-too-short",
        ),
        # Four positions but the first and last differ: an unclosed ring.
        pytest.param(
            _polygon_axis("[[[0.0,0.0],[1.0,0.0],[1.0,1.0],[0.0,1.0]]]"),
            {"axis.polygon-ring-not-closed"},
            id="ring-not-closed",
        ),
        # A three-position unclosed ring trips both ring rules (both are reported).
        pytest.param(
            _polygon_axis("[[[0.0,0.0],[1.0,0.0],[1.0,1.0]]]"),
            {"axis.polygon-ring-too-short", "axis.polygon-ring-not-closed"},
            id="too-short-and-unclosed",
        ),
    ],
)
def test_polygon_ring_violation_is_reported(axis: Axis, codes: set[str]) -> None:
    assert {i.code for i in _polygon_deep_issues(axis)} == codes


@pytest.mark.parametrize(
    "axis",
    [
        pytest.param(
            _polygon_axis("[[[0.0,0.0],[1.0,0.0],[1.0,1.0],[0.0,0.0]]]"), id="2d"
        ),
        # A 3D polygon: coordinates ["x","y","z"] and three-component positions.
        pytest.param(
            _polygon_axis(
                "[[[0.0,0.0,5.0],[1.0,0.0,5.0],[1.0,1.0,5.0],[0.0,0.0,5.0]]]",
                '["x", "y", "z"]',
            ),
            id="3d",
        ),
    ],
)
def test_conformant_polygon_draws_no_deep_issue(axis: Axis) -> None:
    assert _polygon_deep_issues(axis) == []


def test_shape_invalid_polygon_reaches_no_deep_check() -> None:
    # Shape gates the depth-3 reads: a value that is not a polygon array is a
    # `composite-value-shape` issue and never reaches an arity or ring rule.
    axis = _polygon_axis("[[0.0,0.0],[1.0,0.0]]")  # a bare ring, one level short

    assert _polygon_deep_issues(axis) == []
    assert [i.code for i in _composite_issues(axis)] == ["axis.composite-value-shape"]


def test_polygon_position_arity_reports_expected_got_and_position() -> None:
    # Arity points at the offending position (depth 3) and carries the counts.
    axis = _polygon_axis("[[[0.0,0.0],[1.0,0.0,9.0],[1.0,1.0],[0.0,0.0]]]")

    (issue,) = _polygon_deep_issues(axis)

    assert isinstance(issue, AxisPolygonPositionArity)
    assert (issue.expected, issue.got) == (2, 3)
    assert issue.at == "/axes/composite/values/0/0/1"  # value 0, ring 0, position 1


def test_polygon_ring_rule_points_at_the_ring() -> None:
    # A ring rule points at the ring (depth 2), one level above a position.
    axis = _polygon_axis("[[[0.0,0.0],[1.0,0.0],[0.0,0.0]]]")

    (issue,) = _polygon_deep_issues(axis)

    assert isinstance(issue, AxisPolygonRingTooShort)
    assert issue.got == 3
    assert issue.at == "/axes/composite/values/0/0"


def test_polygon_deep_checks_are_gated_by_check_values() -> None:
    # The depth-3 reads scan every vertex, so they sit behind `check_values`
    # (ADR-0002) like the other value-scans, not in the default pass.
    axis = _polygon_axis("[[[0.0,0.0],[1.0,0.0],[0.0,0.0]]]")
    domain = Domain(axes={"composite": axis}, referencing=_REF)

    assert [
        i for i in validate(domain).issues if i.code.startswith("axis.polygon-")
    ] == []


@pytest.mark.parametrize(
    ("axis", "expected", "got"),
    [
        # A value-listing axis: `len` is the spec's own length of `values`.
        (Axis.listed((0.0, 1.0, 2.0), bounds=(-0.5, 0.5)), 6, 2),
        (Axis.listed((0.0, 1.0), bounds=(0.0, 1.0, 1.0, 2.0, 2.0, 3.0)), 4, 6),
        # A regular axis has no `values`, so `2 * num` is the derived length.
        (Axis.regular(0.0, 2.0, 3, bounds=(-0.5, 2.5)), 6, 2),
        # A composite (tuple) axis: `len` counts the tuples, so `expected` is
        # `2 * len(values)`, unrelated to the tuple width.
        (
            Axis(
                values=((1.0, 2.0), (3.0, 4.0)),
                data_type="tuple",
                coordinates=("x", "y"),
                bounds=(0.0, 1.0),
            ),
            4,
            2,
        ),
    ],
)
def test_wrong_length_bounds_is_reported(axis: Axis, expected: int, got: int) -> None:
    issues = _bounds_issues(axis)

    assert [i.code for i in issues] == ["axis.bounds-length"]
    assert (issues[0].expected, issues[0].got) == (expected, got)
    assert issues[0].at == "/axes/a/bounds"


@pytest.mark.parametrize(
    "axis",
    [
        Axis.listed((0.0, 1.0), bounds=(-0.5, 0.5, 0.5, 1.5)),  # 2 * len(values)
        Axis.regular(0.0, 2.0, 3, bounds=(-0.5, 0.5, 0.5, 1.5, 1.5, 2.5)),  # 2 * num
        Axis.listed((0.0, 1.0)),  # bounds absent
    ],
)
def test_correct_or_absent_bounds_is_silent(axis: Axis) -> None:
    assert _bounds_issues(axis) == []


def test_bounds_length_check_runs_without_check_values() -> None:
    # The test is O(1) per axis, so it is not gated by `check_values` the way the
    # value-scans are: a wrong-length `bounds` is caught in the default pass.
    axis = Axis.listed((0.0, 1.0, 2.0), bounds=(-0.5, 0.5))

    assert [i.code for i in _bounds_issues(axis, check_values=False)] == [
        "axis.bounds-length"
    ]


# Each case pairs an axis with the `name` it is filed under, so the reader sees at
# the case site whether `coordinates` restates that name. The rule fires exactly
# when `coordinates == (name,)`: the one-element default the spec forbids stating.
@pytest.mark.parametrize(
    ("name", "axis"),
    [
        # A primitive axis restating its own name (the one-element default).
        ("x", Axis(values=(0.0, 1.0, 2.0), coordinates=("x",))),
        # A custom dataType is in scope too: 6.1.1 states the default generally and
        # defines no coordinate structure for a custom type, so a one-element
        # `coordinates` naming the axis restates the default just the same.
        ("t", Axis(values=(0.0, 1.0, 2.0), data_type="ex:custom", coordinates=("t",))),
    ],
)
def test_stated_default_coordinates_is_reported(name: str, axis: Axis) -> None:
    issues = _coordinates_issues(name, axis)

    assert [i.code for i in issues] == ["axis.coordinates-not-omitted"]
    assert issues[0].axis == name
    assert issues[0].at == f"/axes/{name}/coordinates"


@pytest.mark.parametrize(
    ("name", "axis"),
    [
        # `coordinates` names a different identifier, not the axis's own name.
        ("x", Axis(values=(0.0, 1.0, 2.0), coordinates=("y",))),
        # `coordinates` omitted (the conformant form).
        ("x", Axis.listed((0.0, 1.0, 2.0))),
        # A tuple axis's one-element `coordinates` equal to the axis name is
        # load-bearing (it fixes arity), not a restated default #137 flags.
        # Composites are excluded. A polygon's >= 2 identifiers can never equal
        # the one-element default, so only tuple can exercise the exclusion.
        ("x", Axis(values=((0.0,), (1.0,)), data_type="tuple", coordinates=("x",))),
    ],
)
def test_non_default_or_omitted_coordinates_is_silent(name: str, axis: Axis) -> None:
    assert _coordinates_issues(name, axis) == []


def test_coordinates_check_runs_without_check_values() -> None:
    # Like the bounds test, this is O(1) per axis and not gated by `check_values`:
    # a stated default is caught in the default pass.
    axis = Axis(values=(0.0, 1.0, 2.0), coordinates=("x",))

    assert [i.code for i in _coordinates_issues("x", axis, check_values=False)] == [
        "axis.coordinates-not-omitted"
    ]


@pytest.mark.parametrize(
    ("start", "stop", "num", "members"),
    [
        pytest.param(None, None, 99, ("num",), id="stray-num"),
        pytest.param(99.0, None, None, ("start",), id="stray-start"),
        pytest.param(None, 99.0, None, ("stop",), id="stray-stop"),
        pytest.param(0.0, 9.0, None, ("start", "stop"), id="start-stop"),
        pytest.param(0.0, None, 3, ("start", "num"), id="start-num"),
        pytest.param(None, 9.0, 3, ("stop", "num"), id="stop-num"),
        # The triple disagrees with `values`: the shape implementations read
        # differently (the JS reference reader materializes the triple).
        pytest.param(0.0, 900.0, 3, ("start", "stop", "num"), id="disagreeing-triple"),
        # The triple reproduces `values` exactly. Still reported: the two forms
        # still collide, and #208 asks that no mixed form pass silently.
        pytest.param(0.0, 5.0, 2, ("start", "stop", "num"), id="agreeing-triple"),
        # Strays that violate the regular-form rules. `Axis.__post_init__` gates
        # those rules on the axis's form actually being regular, so these reach
        # the finding instead of a construction raise naming the wrong member.
        pytest.param(None, None, 0, ("num",), id="stray-num-zero"),
        pytest.param(
            0.0, 900.0, 1, ("start", "stop", "num"), id="stray-triple-num-1-unequal"
        ),
    ],
)
def test_both_numeric_forms_is_reported(
    start: float | None,
    stop: float | None,
    num: int | None,
    members: tuple[str, ...],
) -> None:
    issues = _form_issues(Axis(values=(0.0, 5.0), start=start, stop=stop, num=num))

    assert [i.code for i in issues] == ["axis.form-conflict"]
    assert issues[0].members == members
    # The pointer is the axis object: no single member is at fault.
    assert issues[0].at == "/axes/a"


@pytest.mark.parametrize(
    "axis",
    [
        pytest.param(Axis.listed((0.0, 5.0)), id="values-only"),
        pytest.param(Axis.regular(0.0, 10.0, 3), id="regular-only"),
        # `bounds` is not part of either numeric form, so it never collides.
        pytest.param(
            Axis(values=(0.0, 5.0), bounds=(0.0, 2.5, 2.5, 5.0)), id="values-bounds"
        ),
    ],
)
def test_single_numeric_form_is_silent(axis: Axis) -> None:
    assert _form_issues(axis) == []


def test_form_conflict_check_runs_without_check_values() -> None:
    # O(1) per axis, so it runs in the default pass rather than under
    # `check_values`, like the bounds and coordinates checks.
    axis = Axis(values=(0.0, 5.0), num=99)

    assert [i.code for i in _form_issues(axis, check_values=False)] == [
        "axis.form-conflict"
    ]


def _composite_issues(axis: Axis) -> list[Issue]:
    """The ``axis.composite-*`` issues a one-axis domain's ``axis`` draws."""
    domain = Domain(axes={"composite": axis}, referencing=_REF)

    return [
        issue
        for issue in validate(domain, check_values=True).issues
        if issue.code.startswith("axis.composite-")
    ]


def _polygon_deep_issues(axis: Axis) -> list[Issue]:
    """The ``axis.polygon-*`` depth-3 issues a one-axis domain's ``axis`` draws."""
    domain = Domain(axes={"composite": axis}, referencing=_REF)

    return [
        issue
        for issue in validate(domain, check_values=True).issues
        if issue.code.startswith("axis.polygon-")
    ]


def _form_issues(axis: Axis, *, check_values: bool = True) -> list[AxisFormConflict]:
    """The ``axis.form-conflict`` issues a one-axis domain's ``axis`` draws."""
    domain = Domain(axes={"a": axis}, referencing=_REF)

    return [
        issue
        for issue in validate(domain, check_values=check_values).issues
        if isinstance(issue, AxisFormConflict)
    ]


def _bounds_issues(axis: Axis, *, check_values: bool = True) -> list[AxisBoundsLength]:
    """The ``axis.bounds-length`` issues a one-axis domain's ``axis`` draws."""
    domain = Domain(axes={"a": axis}, referencing=_REF)

    return [
        issue
        for issue in validate(domain, check_values=check_values).issues
        if isinstance(issue, AxisBoundsLength)
    ]


def _coordinates_issues(
    name: str, axis: Axis, *, check_values: bool = True
) -> list[AxisCoordinatesNotOmitted]:
    """The ``axis.coordinates-not-omitted`` issues a domain's ``axis`` draws when
    filed under ``name``. ``name`` is the identifier the check compares
    ``coordinates`` against."""
    domain = Domain(axes={name: axis}, referencing=_REF)

    return [
        issue
        for issue in validate(domain, check_values=check_values).issues
        if isinstance(issue, AxisCoordinatesNotOmitted)
    ]


def _value_type_paths(issues: Iterable[Issue]) -> list[str]:
    """Paths of the value-type-mismatch issues, in document order."""
    return [i.at for i in issues if i.code == "range.value-type-mismatch"]


def _encoding_key_issues(
    issues: Iterable[Issue],
) -> list[ParameterCategoryEncodingUnknownId]:
    """The unknown-category-encoding-key findings, in document order.

    Narrows via `isinstance` so callers can read the variant's ``key`` payload.
    """
    return [i for i in issues if isinstance(i, ParameterCategoryEncodingUnknownId)]


def _expected_value_type_paths(
    data_type: Literal["float", "integer", "string"],
    values: tuple[float | int | str | None, ...],
) -> list[str]:
    """Independent oracle: which value indices a from-scratch scan flags.

    Restates the spec rule directly rather than calling the library's own
    matcher, so the differential test is a genuine check of the fast screen and
    not a tautology: a real number for ``"float"`` (``bool`` excluded), a Python
    ``int`` for ``"integer"`` (``bool`` and any ``float`` excluded), a ``str``
    for ``"string"``. ``None`` is always allowed.

    Examples
    --------
    >>> _expected_value_type_paths("integer", (1, 1.5, None, "x"))
    ['/values/1', '/values/3']
    """

    def ok(value: float | int | str | None) -> bool:
        if value is None:
            return True

        if isinstance(value, bool):
            return False

        if data_type == "float":
            return isinstance(value, (int, float))

        if data_type == "integer":
            return isinstance(value, int)

        return isinstance(value, str)

    return [f"/values/{i}" for i, value in enumerate(values) if not ok(value)]


def _coverage_with_range(arr: NdArray) -> Coverage:
    return Coverage(
        domain=Domain.point(x=Axis.listed((1.0,)), y=Axis.listed((2.0,))),
        ranges={"v": arr},
    )


def _describe(issue: Issue) -> str:
    """Group a finding by category via an exhaustive `match`.

    The `assert_never` default is the point: every `Issue` variant must be
    handled, so a new finding kind fails the strict type check until it is added
    here. This mirrors how a consumer groups findings by the *type*
    (compiler-checked) rather than by splitting the string ``code``.
    """
    match issue:
        case (
            DomainMissingAxis()
            | DomainAxisNotSingle()
            | DomainCompositeDataType()
            | DomainCompositeCoordinates()
            | DomainCompositeOrdering()
            | DomainExtraAxisNotSingle()
            | DomainDuplicateCoordinate()
            | DomainCoordinateNotReferenced()
            | DomainMissingReferencing()
            | DomainCoordinateReferencingKind()
            | DomainMissingDomainType()
        ):
            return "domain"
        case (
            AxisNotMonotonic()
            | AxisCompositeValueShape()
            | AxisCompositeArity()
            | AxisPolygonPositionArity()
            | AxisPolygonRingTooShort()
            | AxisPolygonRingNotClosed()
            | AxisBoundsLength()
            | AxisFormConflict()
            | AxisCoordinatesNotOmitted()
        ):
            return "axis"
        case NdArrayShapeRank() | NdArrayValueCount():
            return "ndarray"
        case (
            TiledNdArrayShapeRank()
            | TiledNdArrayTileShapeTooLarge()
            | TiledNdArrayTileShapeNotPositive()
            | TiledNdArrayUrlTemplateMissingVariable()
            | TiledNdArrayUrlTemplateUnknownVariable()
            | TiledNdArrayDuplicateSubdividedAxis()
        ):
            return "tiled-ndarray"
        case (
            CoverageMissingParameters()
            | CoverageRangeWithoutParameter()
            | CoverageRangeAxisNotInDomain()
            | CoverageRangeShapeMismatch()
            | CoverageDomainTypeNotOmitted()
            | CoverageDomainTypeConflict()
        ):
            return "coverage"
        case RangeValueTypeMismatch() | RangeInvalidCategoryCode():
            return "range"
        case (
            TemporalLexicalForm()
            | TemporalMissingCalendar()
            | TemporalGregorianCalendarForm()
            | TemporalTimeScaleNotOmitted()
        ):
            return "temporal"
        case IdentifierMissingTargetConcept():
            return "identifier"
        case ParameterGroupUnknownMember():
            return "parameter-group"
        case ParameterCategoryEncodingUnknownId():
            return "parameter"
        case I18nInvalidLanguageTag() | I18nEmpty():
            return "i18n"
        case _:
            assert_never(issue)


def _axis_domain(axis: Axis, system: ReferenceSystem, coord: str = "x") -> Domain:
    """A one-axis domain wiring ``coord`` to ``system`` (isolates the axis check)."""
    return Domain(
        axes={coord: axis},
        referencing=(ReferenceSystemConnection(coordinates=(coord,), system=system),),
    )


def _wired_grid(coordinate: str, system: ReferenceSystem) -> Domain:
    """A Grid wiring ``coordinate`` alone to ``system``, at index 1 of referencing.

    The ``x``, ``y``, and ``z`` axes other than ``coordinate`` share a geographic
    CRS at index 0. An unreserved ``coordinate`` gets an axis of its own.
    """
    others = tuple(name for name in ("x", "y", "z") if name != coordinate)

    return Domain(
        axes={name: Axis.listed((1.0,)) for name in (*others, coordinate)},
        domain_type="Grid",
        referencing=(
            ReferenceSystemConnection(
                coordinates=others, system=ReferenceSystem.geographic()
            ),
            ReferenceSystemConnection(coordinates=(coordinate,), system=system),
        ),
    )


def _composite_domain(
    domain_type: str,
    values: tuple[AxisValue, ...],
    coordinates: tuple[str, ...] = ("t", "x", "y"),
) -> Domain:
    """A ``composite`` domain with ``t`` on a Gregorian ``TemporalRS``.

    The single-valued ``z`` axis satisfies both Trajectory (which MAY have one)
    and Section (which MUST).
    """
    return Domain(
        axes={
            "composite": Axis(
                values=values, data_type="tuple", coordinates=coordinates
            ),
            "z": Axis.listed((5.0,)),
        },
        domain_type=domain_type,
        referencing=(
            ReferenceSystemConnection(
                coordinates=("t",),
                system=ReferenceSystem.temporal(calendar="Gregorian"),
            ),
        ),
    )


def _temporal_domain(system: ReferenceSystem) -> Domain:
    """A one-axis ``t`` domain referenced by ``system`` (isolates the RS checks).

    The custom ``domainType`` satisfies the domainType SHOULD without imposing a
    well-known type's axis rules.
    """
    return Domain(
        axes={"t": Axis.listed(("2020-01-01T00:00:00Z",))},
        domain_type="http://example/Custom",
        referencing=(ReferenceSystemConnection(coordinates=("t",), system=system),),
    )


def _not_monotonic_paths(
    domain: Domain, checker: AxisOrderChecker | None = None
) -> list[str]:
    """The ``at`` pointers of the domain's ``axis.not-monotonic`` issues."""
    issues = validate(domain, check_values=True, axis_order_checker=checker).issues
    return [i.at for i in issues if i.code == "axis.not-monotonic"]


def _composite_ordering_paths(
    domain: Domain, checker: AxisOrderChecker | None = None
) -> list[str]:
    """The ``at`` pointers of the domain's ``domain.composite-ordering`` issues."""
    issues = validate(domain, check_values=True, axis_order_checker=checker).issues
    return [i.at for i in issues if i.code == "domain.composite-ordering"]
