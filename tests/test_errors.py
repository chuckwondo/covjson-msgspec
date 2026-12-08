"""Tests for the `CovJSONError` hierarchy: bases, exports, guards, and pickling.

The tests that check a property of every class compare their cases with
`covjson_msgspec.errors.__all__`, so a new class fails them until it is covered.
"""

import pickle

import pytest

import covjson_msgspec
from covjson_msgspec import (
    AxisNotFoundError,
    CovJSONDecodeError,
    CovJSONError,
    CovJSONValidationError,
    EmptySelectionError,
    FailureKind,
    FetchError,
    FetchFailure,
    Issue,
    LabelNotFoundError,
    NonNumericAxisError,
    NotConvertibleError,
    NotSupportedError,
    PositionOutOfRangeError,
    ReferencedDocumentError,
    TileSetOutOfRangeError,
    UnresolvedReferenceError,
    UnsupportedMediaTypeError,
    ValueOverflowError,
    errors,
)
from covjson_msgspec.findings import DomainMissingAxis, TemporalLexicalForm


def test_bases() -> None:
    """Each class lists CovJSONError first, so its __str__ comes first in the MRO."""
    bases = {name: getattr(errors, name).__bases__ for name in errors.__all__}

    assert bases == {
        "AxisNotFoundError": (CovJSONError, ValueError),
        "CovJSONDecodeError": (CovJSONError, ValueError),
        "CovJSONError": (Exception,),
        "CovJSONValidationError": (CovJSONError, ValueError),
        "EmptySelectionError": (CovJSONError, KeyError, IndexError),
        "FetchError": (CovJSONError,),
        "LabelNotFoundError": (CovJSONError, KeyError),
        "NonNumericAxisError": (CovJSONError, TypeError),
        "NotConvertibleError": (CovJSONError, ValueError),
        "NotSupportedError": (CovJSONError, NotImplementedError),
        "PositionOutOfRangeError": (CovJSONError, IndexError),
        "ReferencedDocumentError": (CovJSONError, ValueError),
        "TileSetOutOfRangeError": (CovJSONError, IndexError),
        "UnresolvedReferenceError": (CovJSONError, ValueError),
        "UnsupportedMediaTypeError": (CovJSONError, ValueError),
        "ValueOverflowError": (CovJSONError, OverflowError),
    }


def test_every_class_is_exported() -> None:
    """mypy --strict rejects a caller's import of a name missing from __all__."""
    unexported = set(errors.__all__) - set(covjson_msgspec.__all__)

    assert not unexported, "every class in covjson_msgspec.errors is exported"


@pytest.mark.parametrize(
    "issues",
    [
        (),
        (TemporalLexicalForm(at="/axes/t/values/0", value="2020-13-01"),),
        (
            DomainMissingAxis(at="/axes/y", domain_type="Grid", axis="y"),
            TemporalLexicalForm(at="/axes/t/values/0", value="2020-13-01"),
        ),
    ],
)
def test_validation_error_requires_only_error_issues(
    issues: tuple[Issue, ...],
) -> None:
    """raise_on_errors() and the conversions carry errors only, so the type does."""
    with pytest.raises(ValueError, match="error-severity") as excinfo:
        CovJSONValidationError(issues)

    assert excinfo.type is ValueError


def test_fetch_error_requires_a_failure() -> None:
    """A halted batch has at least the failure that halted it."""
    with pytest.raises(ValueError, match="failure") as excinfo:
        FetchError(())

    assert excinfo.type is ValueError


def test_pickle_round_trip() -> None:
    """A worker process can send the error back with its type, message, and data."""
    cases = (
        CovJSONError("m"),
        CovJSONValidationError(
            (DomainMissingAxis(at="/axes/y", domain_type="Grid", axis="y"),)
        ),
        FetchError((FetchFailure(url="a", kind=FailureKind.TRANSIENT, message="m"),)),
        ReferencedDocumentError("tile 0 is not an NdArray"),
        CovJSONDecodeError("m", code=CovJSONDecodeError.Code.SCHEMA_MISMATCH),
        UnsupportedMediaTypeError(content_type="text/html"),
        UnresolvedReferenceError(at="/domain"),
        NotConvertibleError("m", code=NotConvertibleError.Code.CURVILINEAR_GRID),
        ValueOverflowError(index=1, value=2**1024, target="float"),
        LabelNotFoundError(axis="x", label=5),
        PositionOutOfRangeError(axis="x", index=5, length=5),
        TileSetOutOfRangeError(index=3, length=2),
        AxisNotFoundError(axis="z", axes=("x", "y")),
        NonNumericAxisError(axis="t"),
        EmptySelectionError(axis="x"),
        NotSupportedError("m", code=NotSupportedError.Code.COMPOSITE_SUBSET),
    )
    restored = tuple(pickle.loads(pickle.dumps(error)) for error in cases)

    assert {type(error).__name__ for error in cases} == set(errors.__all__)
    assert [(type(e), str(e), vars(e)) for e in restored] == [
        (type(e), str(e), vars(e)) for e in cases
    ]


def test_payload_attributes_are_final() -> None:
    """The type checkers reject rebinding a payload attribute after construction.

    Without it, a handler could set a CovJSONValidationError's ``issues`` to
    ``()``, undoing the guard its constructor ran.
    """
    cases = (
        CovJSONError("m"),
        CovJSONValidationError(
            (DomainMissingAxis(at="/axes/y", domain_type="Grid", axis="y"),)
        ),
        FetchError((FetchFailure(url="a", kind=FailureKind.TRANSIENT, message="m"),)),
        ReferencedDocumentError("tile 0 is not an NdArray"),
        CovJSONDecodeError("m", code=CovJSONDecodeError.Code.SCHEMA_MISMATCH),
        UnsupportedMediaTypeError(content_type="text/html"),
        UnresolvedReferenceError(at="/domain"),
        NotConvertibleError("m", code=NotConvertibleError.Code.CURVILINEAR_GRID),
        ValueOverflowError(index=1, value=2**1024, target="float"),
        LabelNotFoundError(axis="x", label=5),
        PositionOutOfRangeError(axis="x", index=5, length=5),
        TileSetOutOfRangeError(index=3, length=2),
        AxisNotFoundError(axis="z", axes=("x", "y")),
        NonNumericAxisError(axis="t"),
        EmptySelectionError(axis="x"),
        NotSupportedError("m", code=NotSupportedError.Code.COMPOSITE_SUBSET),
    )
    not_final = {
        f"{type(error).__name__}.{name}"
        for error in cases
        for name in vars(error)
        if not str(type(error).__annotations__.get(name, "")).startswith("Final[")
    }

    assert {type(error).__name__ for error in cases} == set(errors.__all__)
    assert not not_final, "every payload attribute is declared Final in its class"


def test_str_of_a_key_error_subclass_is_the_message() -> None:
    """KeyError's own str() would quote the message."""
    error = LabelNotFoundError(axis="x", label=5)

    assert str(error) == (
        "label 5 not found on axis 'x'; pass method='nearest' for the closest"
    )
