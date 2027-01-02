"""CoverageJSON temporal axes use their declared calendar in xarray."""

from __future__ import annotations

import pytest

import covjson_msgspec as cj


@pytest.mark.parametrize(
    ("calendar", "date", "expected"),
    [
        ("360_day", "2000-02-30", "2000-02-30"),
        ("all_leap", "2001-02-29", "2001-02-29"),
        ("julian", "1900-02-29", "1900-02-29"),
        ("360_day", "0000-01-01", "0000-01-01"),
        ("360_day", "2000", "2000-01-01"),
        ("360_day", "2000-02", "2000-02-01"),
    ],
)
def test_non_gregorian_dates_keep_their_calendar(
    calendar: str, date: str, expected: str
) -> None:
    coverage = _series(calendar, (date, "2100-12-01"))
    try:
        actual = str(cj.to_xarray(coverage)["t"].values[0])
    except ValueError as err:
        message = f"{date} is valid in the {calendar} calendar"
        raise AssertionError(message) from err

    assert actual == f"{expected} 00:00:00"


@pytest.mark.parametrize("calendar", ("360_day", "all_leap", "julian", "noleap"))
def test_non_gregorian_axes_select_calendar_labels(calendar: str) -> None:
    dates = ("2000-01-19", "2000-01-20", "2000-01-21", "2000-01-22")
    dataset = cj.to_xarray(_series(calendar, dates))
    try:
        single = dataset.sel(t="2000-01-20")["v"].item()
        interval = dataset.sel(t=slice("2000-01-20", "2000-01-22"))["v"].values
    except (KeyError, TypeError) as err:
        message = f"Date labels should select values in the {calendar} calendar"
        raise AssertionError(message) from err

    assert single == 1.0
    assert interval.tolist() == [1.0, 2.0, 3.0]


def test_invalid_non_gregorian_date_still_raises() -> None:
    coverage = _series("noleap", ("2000-02-29", "2000-03-01"))
    with pytest.raises(ValueError, match="day"):
        cj.to_xarray(coverage)


def _series(calendar: str, dates: tuple[str, ...]) -> cj.Coverage:
    return cj.Coverage(
        domain=cj.Domain.point_series(
            x=cj.Axis.listed((1.0,)),
            y=cj.Axis.listed((2.0,)),
            t=cj.Axis.listed(dates),
            referencing=(
                cj.ReferenceSystemConnection(
                    coordinates=("t",),
                    system=cj.ReferenceSystem.temporal(calendar=calendar),
                ),
            ),
        ),
        ranges={
            "v": cj.NdArray(
                data_type="float",
                values=tuple(float(index) for index in range(len(dates))),
                shape=(len(dates),),
                axis_names=("t",),
            )
        },
    )
