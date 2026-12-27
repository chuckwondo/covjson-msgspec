"""Behavioral tests for the pandas bridge (to_pandas)."""

import msgspec
import numpy as np
import pandas as pd
import pytest

from bridge_samples import gregorian_series
from covjson_msgspec import (
    Axis,
    Category,
    Coverage,
    CoverageCollection,
    Domain,
    NdArray,
    ObservedProperty,
    Parameter,
    ReferenceSystem,
    ReferenceSystemConnection,
    TiledNdArray,
    TileSet,
    Unit,
    i18n,
    to_datetime,
    to_pandas,
)


def test_point_is_single_row_with_scalar_columns() -> None:
    cov = Coverage(
        domain=Domain.point(x=Axis.listed((1.0,)), y=Axis.listed((2.0,))),
        ranges={"t": NdArray(data_type="float", values=(280.0,))},
    )
    df = to_pandas(cov)

    assert len(df) == 1
    assert df["x"].tolist() == [1.0]
    assert df["y"].tolist() == [2.0]
    assert df["t"].tolist() == [280.0]


def test_coverage_method_delegates() -> None:
    cov = Coverage(
        domain=Domain.point(x=Axis.listed((1.0,)), y=Axis.listed((2.0,))),
        ranges={"t": NdArray(data_type="float", values=(280.0,))},
    )

    assert cov.to_pandas()["t"].tolist() == [280.0]


def test_point_series_indexed_by_axis_with_constant_columns() -> None:
    cov = Coverage(
        domain=Domain.point_series(
            x=Axis.listed((1.0,)),
            y=Axis.listed((2.0,)),
            t=Axis.listed(("a", "b", "c")),
        ),
        ranges={
            "v": NdArray(
                data_type="float",
                values=(1.0, 2.0, 3.0),
                shape=(3,),
                axis_names=("t",),
            )
        },
    )
    df = to_pandas(cov)

    assert df.index.name == "t"
    assert df.index.tolist() == ["a", "b", "c"]
    assert df["v"].tolist() == [1.0, 2.0, 3.0]
    # The single-valued x / y axes become constant columns.
    assert df["x"].tolist() == [1.0, 1.0, 1.0]
    assert df["y"].tolist() == [2.0, 2.0, 2.0]


def test_standard_calendar_time_axis_parsed_to_datetime() -> None:
    cov = Coverage(
        domain=Domain.point_series(
            x=Axis.listed((1.0,)),
            y=Axis.listed((2.0,)),
            t=Axis.listed(("2020-01-01T00:00:00Z", "2020-01-02T00:00:00Z")),
            referencing=(
                ReferenceSystemConnection(
                    coordinates=("t",),
                    system=ReferenceSystem.temporal(calendar="Gregorian"),
                ),
            ),
        ),
        ranges={
            "v": NdArray(
                data_type="float", values=(1.0, 2.0), shape=(2,), axis_names=("t",)
            )
        },
    )
    df = to_pandas(cov)

    assert isinstance(df.index, pd.DatetimeIndex)
    assert df.index[0] == pd.Timestamp("2020-01-01T00:00:00")


def test_renamed_time_coordinate_parsed_to_datetime() -> None:
    """A time axis whose coordinate has another identifier is parsed.

    The referencing names the coordinate identifier ``time``, not the axis key.
    Guards against testing the axis key against the temporal coordinates, which
    leaves the axis as strings.
    """
    cov = Coverage(
        domain=Domain.point_series(
            x=Axis.listed((1.0,)),
            y=Axis.listed((2.0,)),
            t=Axis.listed(
                ("2020-01-01T00:00:00Z", "2020-01-02T00:00:00Z"),
                coordinates=("time",),
            ),
            referencing=(
                ReferenceSystemConnection(
                    coordinates=("time",),
                    system=ReferenceSystem.temporal(calendar="Gregorian"),
                ),
            ),
        ),
        ranges={
            "v": NdArray(
                data_type="float", values=(1.0, 2.0), shape=(2,), axis_names=("t",)
            )
        },
    )
    df = to_pandas(cov)

    assert isinstance(df.index, pd.DatetimeIndex)
    assert df.index[0] == pd.Timestamp("2020-01-01T00:00:00")


def test_naive_time_divergence_bridge_parses_but_resolve_rejects() -> None:
    # ADR-0015: the pandas bridge and temporal.resolve() / to_datetime are
    # different functions with different codomains, so they deliberately
    # disagree on a naive, no-designator time (not a spec form: Spec 5.2
    # requires a "Z" or "+hh:mm" designator). The bridge parses it leniently.
    # to_datetime rejects it as None. A change that makes the bridge reject
    # naive input must trip this test (and revisit ADR-0015).
    naive = "2020-01-01T00:00:00"
    assert to_datetime(naive) is None

    cov = Coverage(
        domain=Domain.point_series(
            x=Axis.listed((1.0,)),
            y=Axis.listed((2.0,)),
            t=Axis.listed((naive, "2020-01-02T00:00:00")),
            referencing=(
                ReferenceSystemConnection(
                    coordinates=("t",),
                    system=ReferenceSystem.temporal(calendar="Gregorian"),
                ),
            ),
        ),
        ranges={
            "v": NdArray(
                data_type="float", values=(1.0, 2.0), shape=(2,), axis_names=("t",)
            )
        },
    )
    df = to_pandas(cov)

    assert isinstance(df.index, pd.DatetimeIndex)
    assert df.index[0] == pd.Timestamp("2020-01-01T00:00:00")


@pytest.mark.parametrize(
    ("t_values", "expected"),
    [
        # A ±hh:mm offset (a Spec 5.2 form) is applied and flattened to naive-UTC
        # (+05:00 -> 19:00 the previous day, -08:00 -> 08:00 the same day),
        # matching the xarray bridge (ADR-0015): tz-naive, not a tz-aware
        # Timestamp.
        (
            ("2020-01-15T00:00:00+05:00", "2020-01-15T00:00:00-08:00"),
            ("2020-01-14T19:00:00", "2020-01-15T08:00:00"),
        ),
        # A single axis may mix a naive and an offset value. format="ISO8601"
        # parses both rather than raising on the inferred format and falling back
        # to raw strings.
        (
            ("2020-01-15T00:00:00", "2020-01-15T00:00:00+05:00"),
            ("2020-01-15T00:00:00", "2020-01-14T19:00:00"),
        ),
    ],
)
def test_offset_time_axis_flattens_to_naive_utc(
    t_values: tuple[str, str], expected: tuple[str, str]
) -> None:
    cov = Coverage(
        domain=Domain.point_series(
            x=Axis.listed((1.0,)),
            y=Axis.listed((2.0,)),
            t=Axis.listed(t_values),
            referencing=(
                ReferenceSystemConnection(
                    coordinates=("t",),
                    system=ReferenceSystem.temporal(calendar="Gregorian"),
                ),
            ),
        ),
        ranges={
            "v": NdArray(
                data_type="float", values=(1.0, 2.0), shape=(2,), axis_names=("t",)
            )
        },
    )
    df = to_pandas(cov)

    assert isinstance(df.index, pd.DatetimeIndex)
    assert df.index.tz is None
    assert list(df.index) == [pd.Timestamp(moment) for moment in expected]


def test_non_standard_calendar_time_stays_strings() -> None:
    cov = Coverage(
        domain=Domain.point_series(
            x=Axis.listed((1.0,)),
            y=Axis.listed((2.0,)),
            t=Axis.listed(("2020-01-01", "2020-01-30")),
            referencing=(
                ReferenceSystemConnection(
                    coordinates=("t",),
                    system=ReferenceSystem.temporal(calendar="360_day"),
                ),
            ),
        ),
        ranges={
            "v": NdArray(
                data_type="float", values=(1.0, 2.0), shape=(2,), axis_names=("t",)
            )
        },
    )
    df = to_pandas(cov)

    assert df.index.tolist() == ["2020-01-01", "2020-01-30"]


def test_malformed_time_falls_back_to_raw_strings() -> None:
    # The bridge is permissive (it does not validate), so a malformed value on a
    # standard-calendar temporal axis makes pandas raise. maybe_datetime catches
    # that and returns the raw strings rather than propagating, leaving a plain
    # (non-datetime) index.
    cov = Coverage(
        domain=Domain.point_series(
            x=Axis.listed((1.0,)),
            y=Axis.listed((2.0,)),
            t=Axis.listed(("2020-01-15T00:00:00Z", "2010-13-99")),
            referencing=(
                ReferenceSystemConnection(
                    coordinates=("t",),
                    system=ReferenceSystem.temporal(calendar="Gregorian"),
                ),
            ),
        ),
        ranges={
            "v": NdArray(
                data_type="float", values=(1.0, 2.0), shape=(2,), axis_names=("t",)
            )
        },
    )
    df = to_pandas(cov)

    assert not isinstance(df.index, pd.DatetimeIndex)
    assert df.index.tolist() == ["2020-01-15T00:00:00Z", "2010-13-99"]


def test_vertical_profile_indexed_by_z() -> None:
    cov = Coverage(
        domain=Domain.vertical_profile(
            x=Axis.listed((1.0,)),
            y=Axis.listed((2.0,)),
            z=Axis.listed((10.0, 20.0, 30.0)),
        ),
        ranges={
            "v": NdArray(
                data_type="float",
                values=(5.0, 6.0, 7.0),
                shape=(3,),
                axis_names=("z",),
            )
        },
    )
    df = to_pandas(cov)

    assert df.index.name == "z"
    assert df.index.tolist() == [10.0, 20.0, 30.0]
    assert df["v"].tolist() == [5.0, 6.0, 7.0]


def test_trajectory_composite_axis_becomes_component_columns() -> None:
    composite = Axis(
        data_type="tuple",
        coordinates=("t", "x", "y"),
        values=(
            ("2020-01-01", 1.0, 10.0),
            ("2020-01-02", 2.0, 20.0),
            ("2020-01-03", 3.0, 30.0),
        ),
    )
    cov = Coverage(
        domain=Domain.trajectory(composite),
        ranges={
            "v": NdArray(
                data_type="float",
                values=(5.0, 6.0, 7.0),
                shape=(3,),
                axis_names=("composite",),
            )
        },
    )
    df = to_pandas(cov)

    assert df.index.name == "composite"
    assert df["x"].tolist() == [1.0, 2.0, 3.0]
    assert df["y"].tolist() == [10.0, 20.0, 30.0]
    assert df["t"].tolist() == ["2020-01-01", "2020-01-02", "2020-01-03"]
    assert df["v"].tolist() == [5.0, 6.0, 7.0]


def test_grid_flattens_to_long_form_multiindex() -> None:
    cov = Coverage(
        domain=Domain.grid(x=Axis.regular(0.0, 10.0, 2), y=Axis.regular(0.0, 5.0, 2)),
        ranges={
            "v": NdArray(
                data_type="float",
                values=(1.0, 2.0, 3.0, 4.0),
                shape=(2, 2),
                axis_names=("y", "x"),
            )
        },
    )
    df = to_pandas(cov)

    assert isinstance(df.index, pd.MultiIndex)
    assert df.index.names == ["x", "y"]
    # Row-major over (x, y): the (y, x) range data is transposed to match.
    assert df.loc[(0.0, 0.0), "v"] == 1.0
    assert df.loc[(0.0, 5.0), "v"] == 3.0
    assert df.loc[(10.0, 0.0), "v"] == 2.0
    assert df.loc[(10.0, 5.0), "v"] == 4.0


def test_missing_float_values_become_nan() -> None:
    cov = Coverage(
        domain=Domain.point_series(
            x=Axis.listed((1.0,)),
            y=Axis.listed((2.0,)),
            t=Axis.listed(("a", "b", "c")),
        ),
        ranges={
            "v": NdArray(
                data_type="float",
                values=(1.0, None, 3.0),
                shape=(3,),
                axis_names=("t",),
            )
        },
    )
    df = to_pandas(cov)

    assert df["v"].tolist()[0] == 1.0
    assert np.isnan(df["v"].tolist()[1])


def test_missing_integer_values_become_nan() -> None:
    cov = Coverage(
        domain=Domain.point_series(
            x=Axis.listed((1.0,)),
            y=Axis.listed((2.0,)),
            t=Axis.listed(("a", "b")),
        ),
        ranges={
            "lc": NdArray(
                data_type="integer",
                values=(2, None),
                shape=(2,),
                axis_names=("t",),
            )
        },
    )
    df = to_pandas(cov)

    assert df["lc"].tolist()[0] == 2.0
    assert np.isnan(df["lc"].tolist()[1])


def test_categorical_codes_are_columns() -> None:
    land_cover = ObservedProperty(
        label=i18n("Land cover"),
        categories=(
            Category(id="1", label=i18n("Open water")),
            Category(id="2", label=i18n("Forest")),
        ),
    )
    cov = Coverage(
        domain=Domain.point_series(
            x=Axis.listed((1.0,)),
            y=Axis.listed((2.0,)),
            t=Axis.listed(("a", "b")),
        ),
        ranges={
            "lc": NdArray(
                data_type="integer", values=(1, 2), shape=(2,), axis_names=("t",)
            )
        },
        parameters={"lc": Parameter.categorical(land_cover, {"1": 1, "2": 2})},
    )
    df = to_pandas(cov)

    assert df["lc"].tolist() == [1, 2]


def test_multiple_parameters_become_columns() -> None:
    cov = Coverage(
        domain=Domain.point_series(
            x=Axis.listed((1.0,)),
            y=Axis.listed((2.0,)),
            t=Axis.listed(("a", "b")),
        ),
        ranges={
            "temp": NdArray(
                data_type="float", values=(1.0, 2.0), shape=(2,), axis_names=("t",)
            ),
            "humidity": NdArray(
                data_type="float", values=(3.0, 4.0), shape=(2,), axis_names=("t",)
            ),
        },
    )
    df = to_pandas(cov)

    assert df["temp"].tolist() == [1.0, 2.0]
    assert df["humidity"].tolist() == [3.0, 4.0]


def test_attrs_carry_domain_type_and_id() -> None:
    cov = Coverage(
        id="urn:cov:1",
        domain=Domain.point(x=Axis.listed((1.0,)), y=Axis.listed((2.0,))),
        ranges={"t": NdArray(data_type="float", values=(280.0,))},
    )
    df = to_pandas(cov)

    assert df.attrs["domain_type"] == "Point"
    assert df.attrs["id"] == "urn:cov:1"


def test_attrs_omit_domain_type_when_absent() -> None:
    # A domain that declares no domainType leaves the attribute off the frame
    # rather than storing None.
    cov = Coverage(
        domain=Domain(axes={"x": Axis.listed((1.0,)), "y": Axis.listed((2.0,))}),
        ranges={"t": NdArray(data_type="float", values=(280.0,))},
    )
    df = to_pandas(cov)

    assert "domain_type" not in df.attrs


def test_url_domain_is_rejected() -> None:
    cov = Coverage(domain="http://example/domain.json", ranges={})

    with pytest.raises(ValueError, match="URL reference"):
        to_pandas(cov)


def test_polygon_domain_routes_to_geopandas() -> None:
    cov = Coverage(
        domain=Domain(axes={"composite": Axis.listed((1.0,))}, domain_type="Polygon"),
        ranges={},
    )

    with pytest.raises(ValueError, match="geopandas"):
        to_pandas(cov)


def test_polygon_axis_without_polygon_domain_type_is_rejected() -> None:
    # The geopandas routing keys on domainType, so a polygon-data-type axis in a
    # domain whose domainType is not a polygon type slips past it and reaches the
    # layout. The layout's own guard rejects the vector geometry the tabular bridge
    # has no place for, rather than mislaying it.
    ring = ((0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 0.0))
    axis = Axis(values=((ring,),), data_type="polygon", coordinates=("x", "y"))
    cov = Coverage(
        domain=Domain(axes={"composite": axis}, domain_type="Grid"),
        ranges={},
    )

    with pytest.raises(ValueError, match="polygon axes are not supported"):
        to_pandas(cov)


def test_non_ndarray_range_is_rejected() -> None:
    cov = Coverage(
        domain=Domain.point(x=Axis.listed((1.0,)), y=Axis.listed((2.0,))),
        ranges={
            "v": TiledNdArray(
                data_type="float",
                axis_names=("x",),
                shape=(2,),
                tile_sets=(TileSet(tile_shape=(1,), url_template="http://ex/{x}"),),
            )
        },
    )

    with pytest.raises(ValueError, match="inline NdArray"):
        to_pandas(cov)


def test_malformed_composite_axis_raises_a_clean_error() -> None:
    # A "tuple" axis whose values are not matching tuples used to index into a
    # float and raise a bare TypeError from inside pandas. The bridge does not
    # require a validated document (validate() reports axis.composite-value-shape),
    # so it rejects the same input here with a clear message.
    cov = Coverage(
        domain=Domain(
            axes={
                "composite": Axis(
                    values=(1.0, 2.0), data_type="tuple", coordinates=("x",)
                )
            },
            domain_type="Trajectory",
        ),
        ranges={
            "v": NdArray(
                data_type="float",
                values=(1.0, 2.0),
                shape=(2,),
                axis_names=("composite",),
            )
        },
    )

    with pytest.raises(ValueError, match="composite axis 'composite' needs 1-tuple"):
        to_pandas(cov)


def test_string_parameter_values_preserved() -> None:
    cov = Coverage(
        domain=Domain.point_series(
            x=Axis.listed((1.0,)),
            y=Axis.listed((2.0,)),
            t=Axis.listed(("a", "b")),
        ),
        ranges={
            "label": NdArray(
                data_type="string",
                values=("low", "high"),
                shape=(2,),
                axis_names=("t",),
            )
        },
        parameters={
            "label": Parameter.continuous(
                ObservedProperty(label=i18n("Level")), Unit(symbol="1")
            )
        },
    )
    df = to_pandas(cov)

    assert df["label"].tolist() == ["low", "high"]


def test_collection_concatenates_members_under_coverage_level() -> None:
    collection = CoverageCollection(
        coverages=(
            _point_series_member("a", 1.0, (1.0, 2.0)),
            _point_series_member("b", 3.0, (3.0, 4.0)),
        ),
        domain_type="PointSeries",
    )
    df = to_pandas(collection)

    assert df.index.names == ["coverage", "t"]
    assert df.loc[("a", "a"), "v"] == 1.0
    assert df.loc[("b", "b"), "v"] == 4.0
    # Inherited per-member columns survive the concat.
    assert df.loc[("a", "b"), "x"] == 1.0
    assert df.loc[("b", "a"), "x"] == 3.0


def test_collection_method_delegates() -> None:
    collection = CoverageCollection(
        coverages=(_point_series_member("a", 1.0, (1.0, 2.0)),),
    )

    assert collection.to_pandas().loc[("a", "b"), "v"] == 2.0


def test_collection_keys_fall_back_to_position_without_id() -> None:
    collection = CoverageCollection(
        coverages=(
            _point_series_member(None, 1.0, (1.0, 2.0)),
            _point_series_member(None, 3.0, (3.0, 4.0)),
        ),
    )
    df = to_pandas(collection)

    assert df.index.get_level_values("coverage").unique().tolist() == [0, 1]


def test_collection_inherits_parameters_and_referencing() -> None:
    member = Coverage(
        domain=Domain.point_series(
            x=Axis.listed((1.0,)),
            y=Axis.listed((2.0,)),
            t=Axis.listed(("2020-01-01T00:00:00Z", "2020-01-02T00:00:00Z")),
        ),
        ranges={
            "v": NdArray(
                data_type="float", values=(1.0, 2.0), shape=(2,), axis_names=("t",)
            )
        },
    )
    collection = CoverageCollection(
        coverages=(member,),
        domain_type="PointSeries",
        referencing=(
            ReferenceSystemConnection(
                coordinates=("t",),
                system=ReferenceSystem.temporal(calendar="Gregorian"),
            ),
        ),
    )
    df = to_pandas(collection)

    # The collection's referencing tags t as temporal, so it parses to datetimes.
    times = df.index.get_level_values("t")
    assert isinstance(times, pd.DatetimeIndex)
    assert times[0] == pd.Timestamp("2020-01-01T00:00:00")
    assert df.attrs["domain_type"] == "PointSeries"


def test_empty_collection_is_empty_frame() -> None:
    assert to_pandas(CoverageCollection(coverages=())).empty


def test_to_pandas_propagates_a_range_value_error() -> None:
    # to_numpy projects rather than coerces, so a value that does not match its
    # dataType raises out through the bridge, as to_pandas documents. Nothing
    # else holds that docstring honest if the conversion is ever wrapped.
    cov = Coverage(
        domain=Domain.point(x=Axis.listed((1.0,)), y=Axis.listed((2.0,))),
        ranges={"t": NdArray(data_type="float", values=("1.5",))},
    )

    with pytest.raises(msgspec.ValidationError):
        to_pandas(cov)


@pytest.mark.parametrize(
    ("sources", "parsed"),
    [
        (("2013", "2014"), ("2013-01-01", "2014-01-01")),
        (("2013-06", "2013-07"), ("2013-06-01", "2013-07-01")),
        (("2013-06-15", "2013-06-16"), ("2013-06-15", "2013-06-16")),
        (
            ("2013-06-15T11:12:20Z", "2013-06-15T11:12:21Z"),
            ("2013-06-15 11:12:20", "2013-06-15 11:12:21"),
        ),
    ],
)
def test_times_raw_keeps_the_source_lexical_form(
    sources: tuple[str, ...], parsed: tuple[str, ...]
) -> None:
    # Spec 5.2's four representable Gregorian forms all parse to an instant, so
    # the default frame cannot tell the year "2013" from midnight on January 1st.
    # times="raw" is the only way to keep which form the document actually used.
    cov = gregorian_series(sources)

    assert to_pandas(cov).index.tolist() == [pd.Timestamp(v) for v in parsed]
    assert to_pandas(cov, times="raw").index.tolist() == list(sources)


def test_times_raw_applies_to_a_composite_axis() -> None:
    # A Trajectory carries t as a composite component, a separate code path from
    # the individual-axis one above (composite_columns, not axis.coordinate_values).
    cov = Coverage(
        domain=Domain.trajectory(
            composite=Axis.tuple_(
                (("2013", 1.0, 2.0), ("2014", 3.0, 4.0)),
                coordinates=("t", "x", "y"),
            ),
            referencing=(
                ReferenceSystemConnection(
                    coordinates=("t",),
                    system=ReferenceSystem.temporal(calendar="Gregorian"),
                ),
            ),
        ),
        ranges={
            "v": NdArray(
                data_type="float",
                values=(1.0, 2.0),
                shape=(2,),
                axis_names=("composite",),
            )
        },
    )

    assert to_pandas(cov)["t"].tolist() == [
        pd.Timestamp("2013-01-01"),
        pd.Timestamp("2014-01-01"),
    ]
    assert to_pandas(cov, times="raw")["t"].tolist() == ["2013", "2014"]


def test_times_raw_applies_to_every_collection_member() -> None:
    collection = CoverageCollection(
        coverages=(
            gregorian_series(("2013", "2014")),
            gregorian_series(("2015", "2016")),
        )
    )
    levels = to_pandas(collection, times="raw").index.get_level_values("t")

    assert levels.tolist() == ["2013", "2014", "2015", "2016"]


@pytest.mark.parametrize("times", ["iso", [], {"datetime": 1}])
def test_times_rejects_an_unknown_value(times: object) -> None:
    # The unhashable cases are the reason the guard compares against a tuple: a
    # frozenset would hash the argument first and raise TypeError instead of the
    # ValueError the docstring promises.
    cov = gregorian_series(("2013", "2014"))

    with pytest.raises(ValueError, match="times must be 'datetime' or 'raw'"):
        to_pandas(cov, times=times)  # type: ignore[arg-type]


def _point_series_member(
    coverage_id: str | None, x: float, values: tuple[float, ...]
) -> Coverage:
    return Coverage(
        id=coverage_id,
        domain=Domain.point_series(
            x=Axis.listed((x,)),
            y=Axis.listed((2.0,)),
            t=Axis.listed(("a", "b")),
        ),
        ranges={
            "v": NdArray(
                data_type="float", values=values, shape=(2,), axis_names=("t",)
            )
        },
    )


def test_range_extent_disagreeing_with_the_domain_is_rejected() -> None:
    # The value count happens to match the grid (four values, a 2x2 domain), so
    # nothing downstream complains and the frame silently relabels the range onto
    # cells it never described. validate reports coverage.range-shape-mismatch.
    cov = Coverage(
        domain=Domain.grid(
            x=Axis.listed((1.0, 2.0)),
            y=Axis.listed((3.0, 4.0)),
        ),
        ranges={
            "v": NdArray(
                data_type="float",
                values=(0.0, 1.0, 2.0, 3.0),
                shape=(1, 4),
                axis_names=("y", "x"),
            )
        },
    )

    with pytest.raises(
        ValueError, match=r"range 'v' axis 'y' has size 1 but the domain axis has 2"
    ):
        to_pandas(cov)
