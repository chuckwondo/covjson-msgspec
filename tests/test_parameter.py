"""Behavioral tests for the parameter cluster (encode/decode + invariants).

Doctests in the module cover the happy-path ergonomics. These focus on
round-tripping through JSON and on the invariants holding when data arrives via
``decode`` (not just via the builders)."""

import msgspec
import pytest

from covjson_msgspec import (
    Category,
    ObservedProperty,
    Parameter,
    ParameterGroup,
    Symbol,
    Unit,
    i18n,
)


def test_continuous_parameter_roundtrips() -> None:
    param = Parameter.continuous(
        ObservedProperty(label=i18n("Air temperature")),
        Unit(symbol="K"),
    )
    data = msgspec.json.encode(param)
    # rename -> lowerCamelCase wire names. Tag present
    assert b'"type":"Parameter"' in data
    assert b'"observedProperty"' in data
    assert msgspec.json.decode(data, type=Parameter) == param


def test_symbol_object_form_roundtrips() -> None:
    unit = Unit(symbol=Symbol(value="Cel", type_="http://example/Cel"))
    back = msgspec.json.decode(msgspec.json.encode(unit), type=Unit)
    assert isinstance(back.symbol, Symbol)
    assert back.symbol.type_ == "http://example/Cel"


def test_unit_requires_label_or_symbol_on_decode() -> None:
    with pytest.raises((msgspec.ValidationError, ValueError)):
        msgspec.json.decode(b'{"id":"x"}', type=Unit)


def test_categorical_parameter_with_unit_rejected_on_decode() -> None:
    # A categorical parameter that also carries a unit must be rejected even
    # when it arrives as JSON, via __post_init__ during decode.
    payload: dict[str, object] = {
        "type": "Parameter",
        "observedProperty": {
            "label": {"en": "Land cover"},
            "categories": [{"id": "1", "label": {"en": "Water"}}],
        },
        "categoryEncoding": {"1": 1},
        "unit": {"symbol": "K"},
    }

    with pytest.raises((msgspec.ValidationError, ValueError)):
        msgspec.json.decode(msgspec.json.encode(payload), type=Parameter)


def test_category_encoding_without_categories_rejected() -> None:
    # The mirror of the unit rule: a categoryEncoding maps category ids to codes,
    # so a parameter whose observed property declares no categories has nothing to
    # encode. The __post_init__ guard rejects it (ADR-0002).
    with pytest.raises(ValueError, match="category_encoding"):
        Parameter(
            observed_property=ObservedProperty(label={"en": "Air temperature"}),
            category_encoding={"1": 1},
        )


def test_observed_property_rejects_empty_categories() -> None:
    # Spec 3: `categories`, if given, must be non-empty. A categorical property
    # of zero categories is uninterpretable, so it is rejected at construction
    # (ADR-0002), mirroring the Axis.values guard.
    with pytest.raises(ValueError, match="non-empty"):
        ObservedProperty(label={"en": "x"}, categories=())


def test_observed_property_rejects_empty_categories_on_decode() -> None:
    # The same guard fires when the empty array arrives via decode.
    with pytest.raises((msgspec.ValidationError, ValueError), match="non-empty"):
        msgspec.json.decode(
            b'{"label": {"en": "x"}, "categories": []}', type=ObservedProperty
        )


def test_parameter_group_requires_label_or_observed_property() -> None:
    with pytest.raises((msgspec.ValidationError, ValueError)):
        ParameterGroup(members=("u", "v"))


def test_parameter_group_requires_non_empty_members() -> None:
    # Spec 4: `members` MUST be a non-empty array.
    with pytest.raises(ValueError, match="`members` must be non-empty"):
        ParameterGroup(members=(), label={"en": "wind"})


def test_parameter_group_requires_non_empty_members_on_decode() -> None:
    # The guard lives in __post_init__, which msgspec runs during decoding, so
    # the rule must reject a wire document and not only a direct construction.
    # Decoding wraps the guard's ValueError in a msgspec.ValidationError, which
    # is a ValueError itself only from msgspec 0.21.
    with pytest.raises(msgspec.ValidationError, match="`members` must be non-empty"):
        msgspec.json.decode(
            '{"type": "ParameterGroup", "label": {"en": "wind"}, "members": []}',
            type=ParameterGroup,
        )


def test_symbol_is_hashable() -> None:
    # No dict members -> a frozen Symbol is hashable and usable in a set.
    a = Symbol(value="Cel", type_="http://example/Cel")
    b = Symbol(value="Cel", type_="http://example/Cel")
    assert a == b
    assert len({a, b}) == 1


def test_category_with_i18n_label_is_unhashable() -> None:
    # The i18n label is a dict, so the struct is immutable but not hashable.
    with pytest.raises(TypeError):
        hash(Category(id="1", label=i18n("Water")))


def test_continuous_builder_allows_a_dimensionless_quantity() -> None:
    # Spec 3: a parameter MAY have a unit. A dimensionless quantity omits it.
    param = Parameter.continuous(ObservedProperty(label={"en": "Ratio"}))
    assert param.unit is None
    assert param.category_encoding is None
    assert msgspec.json.decode(msgspec.json.encode(param), type=Parameter) == param


def test_categorical_builder_allows_a_missing_encoding() -> None:
    # Spec 3: categoryEncoding is optional. The builder must not require it.
    land = ObservedProperty(
        label={"en": "Land"},
        categories=(Category(id="1", label={"en": "Water"}),),
    )
    param = Parameter.categorical(land)
    assert param.unit is None
    assert param.category_encoding is None
    assert msgspec.json.decode(msgspec.json.encode(param), type=Parameter) == param


def test_categorical_builder_rejects_a_property_without_categories() -> None:
    # __post_init__ only rejects a missing categories list when an encoding is
    # present. The builder has to reject that property on its own, or omitting
    # the encoding would construct a continuous parameter.
    with pytest.raises(ValueError, match=r"Parameter\.categorical\(\) requires"):
        Parameter.categorical(ObservedProperty(label={"en": "Ratio"}))


def test_continuous_builder_rejects_categories_without_a_unit() -> None:
    # The unit/categories exclusion in __post_init__ only runs when a unit is
    # set. Omitting the unit must not let a categorical property through.
    land = ObservedProperty(
        label={"en": "Land"},
        categories=(Category(id="1", label={"en": "Water"}),),
    )
    with pytest.raises(ValueError, match="categories"):
        Parameter.continuous(land)
