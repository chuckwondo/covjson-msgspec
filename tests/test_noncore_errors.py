"""Tests for the exception classes and codes that 0.1.0 does not ship.

`test_errors.py` runs the same every-class tests over the classes it ships.
"""

import pickle

import pytest

from covjson_msgspec import (
    AxisNotFoundError,
    CovJSONError,
    EmptySelectionError,
    FailureKind,
    FetchError,
    FetchFailure,
    LabelNotFoundError,
    NonNumericAxisError,
    NotConvertibleError,
    NotSupportedError,
    PositionOutOfRangeError,
    ReferencedDocumentError,
    TileSetOutOfRangeError,
    UnresolvedReferenceError,
    UnsupportedMediaTypeError,
    errors,
)
from samples import CORE_ERRORS

NONCORE_ERRORS: tuple[CovJSONError, ...] = (
    FetchError((FetchFailure(url="a", kind=FailureKind.TRANSIENT, message="m"),)),
    ReferencedDocumentError("tile 0 is not an NdArray"),
    UnsupportedMediaTypeError(content_type="text/html"),
    UnresolvedReferenceError(at="/domain"),
    # The class ships in 0.1.0, but this code does not.
    NotConvertibleError("m", code=NotConvertibleError.Code.CURVILINEAR_GRID),
    LabelNotFoundError(axis="x", label=5),
    PositionOutOfRangeError(axis="x", index=5, length=5),
    TileSetOutOfRangeError(index=3, length=2),
    AxisNotFoundError(axis="z", axes=("x", "y")),
    NonNumericAxisError(axis="t"),
    EmptySelectionError(axis="x"),
    NotSupportedError("m", code=NotSupportedError.Code.COMPOSITE_SUBSET),
)


def test_cases_cover_every_class() -> None:
    """A new class fails here until one of the two tables has an instance of it."""
    covered = {type(error).__name__ for error in CORE_ERRORS + NONCORE_ERRORS}

    assert covered == set(errors.__all__)


def test_fetch_error_requires_a_failure() -> None:
    """A halted batch has at least the failure that halted it."""
    with pytest.raises(ValueError, match="failure") as excinfo:
        FetchError(())

    assert excinfo.type is ValueError


def test_pickle_round_trip() -> None:
    """A worker process can send the error back with its type, message, and data."""
    restored = tuple(pickle.loads(pickle.dumps(error)) for error in NONCORE_ERRORS)

    assert [(type(e), str(e), vars(e)) for e in restored] == [
        (type(e), str(e), vars(e)) for e in NONCORE_ERRORS
    ]


def test_payload_attributes_are_final() -> None:
    """The type checkers reject rebinding a payload attribute after construction."""
    not_final = {
        f"{type(error).__name__}.{name}"
        for error in NONCORE_ERRORS
        for name in vars(error)
        if not str(type(error).__annotations__.get(name, "")).startswith("Final[")
    }

    assert not not_final, "every payload attribute is declared Final in its class"


def test_str_of_a_key_error_subclass_is_the_message() -> None:
    """KeyError's own str() would quote the message."""
    error = LabelNotFoundError(axis="x", label=5)

    assert str(error) == (
        "label 5 not found on axis 'x'; pass method='nearest' for the closest"
    )
