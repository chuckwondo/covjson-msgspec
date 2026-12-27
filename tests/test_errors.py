"""Tests for the `CovJSONError` hierarchy: bases, exports, guards, and pickling.

The tests of a property that every class has run over `CORE_ERRORS`, the classes
that 0.1.0 ships.
"""

import pickle

import pytest

import covjson_msgspec
from covjson_msgspec import CovJSONError, CovJSONValidationError, Issue, errors
from covjson_msgspec.findings import DomainMissingAxis, TemporalLexicalForm
from samples import CORE_ERRORS


def test_bases() -> None:
    """Each class lists CovJSONError first, so its __str__ comes first in the MRO."""
    bases = {name: getattr(errors, name).__bases__ for name in errors.__all__}

    expected = {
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

    assert bases == {name: expected[name] for name in errors.__all__}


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


def test_pickle_round_trip() -> None:
    """A worker process can send the error back with its type, message, and data."""
    restored = tuple(pickle.loads(pickle.dumps(error)) for error in CORE_ERRORS)

    assert [(type(e), str(e), vars(e)) for e in restored] == [
        (type(e), str(e), vars(e)) for e in CORE_ERRORS
    ]


def test_payload_attributes_are_final() -> None:
    """The type checkers reject rebinding a payload attribute after construction.

    Without it, a handler could set a CovJSONValidationError's ``issues`` to
    ``()``, undoing the guard its constructor ran.
    """
    not_final = {
        f"{type(error).__name__}.{name}"
        for error in CORE_ERRORS
        for name in vars(error)
        if not str(type(error).__annotations__.get(name, "")).startswith("Final[")
    }

    assert not not_final, "every payload attribute is declared Final in its class"
