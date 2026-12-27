"""Behavioral tests for coverage ranges (NdArray / TiledNdArray)."""

from typing import Literal

import msgspec
import pytest

from covjson_msgspec import (
    NdArray,
    TiledNdArray,
    TileSet,
)


def test_ndarray_roundtrips() -> None:
    arr = NdArray(
        data_type="float", values=(1.0, None, 3.0), shape=(3,), axis_names=("x",)
    )
    back = msgspec.json.decode(msgspec.json.encode(arr), type=NdArray)
    assert back == arr
    assert back.values == (1.0, None, 3.0)


@pytest.mark.parametrize(
    "blob",
    [
        '{"type":"NdArray","dataType":"float","values":[[1,2]]}',
        '{"type":"NdArray","dataType":"float","values":[true]}',
    ],
)
def test_bare_ndarray_enforces_scalar_union_on_decode(blob: str) -> None:
    # Verifies that removing Generic[T] did not loosen element-type enforcement:
    # msgspec still enforces tuple[float | int | str | None, ...] directly, so
    # nested arrays and booleans are rejected at decode time.
    with pytest.raises(msgspec.ValidationError):
        msgspec.json.decode(blob, type=NdArray)


def test_ndarray_zero_dimensional_defaults() -> None:
    arr = msgspec.json.decode(
        '{"type":"NdArray","dataType":"float","values":[42.0]}', type=NdArray
    )
    assert arr.shape == ()
    assert arr.axis_names == ()


@pytest.mark.parametrize(
    ("data_type", "dtype", "values", "expected"),
    [
        # A "float" range promotes integer-written values (5 -> 5.0).
        ("float", float, (5, 6.5, None), (5.0, 6.5, None)),
        # A large-but-representable int converts: the overflow guard must not
        # over-trigger (only a truly out-of-range int, 10**309+, raises).
        ("float", float, (10**300,), (1e300,)),
        ("integer", int, (1, 2, None), (1, 2, None)),
        ("string", str, ("a", "b", None), ("a", "b", None)),
    ],
)
def test_values_as_projects_to_precise_type(
    data_type: Literal["float", "integer", "string"],
    dtype: type[float] | type[int] | type[str],
    values: tuple[float | int | str | None, ...],
    expected: tuple[float | int | str | None, ...],
) -> None:
    result = NdArray(data_type=data_type, values=values).values_as(dtype)
    assert result == expected
    # `== expected` alone cannot catch a missing int->float promotion, since
    # ``5 == 5.0``. Assert the projected element type exactly.
    wrong_type = [
        (value, type(value))
        for value in result
        if value is not None and type(value) is not dtype
    ]
    assert not wrong_type, f"every non-None element must be {dtype.__name__}"


@pytest.mark.parametrize(
    ("data_type", "dtype", "values"),
    [
        ("integer", int, (1, 1.5)),  # a fractional float is not an int
        ("integer", int, (1, 1.0)),  # even a whole-valued float is not an int
        ("string", float, ("a",)),  # a string is not a float
        # An int too large for a float is out of range, not a valid float value.
        # Before 0.22, msgspec raises an OverflowError or SystemError here, and
        # values_as replaces it with a ValidationError. From 0.22, msgspec
        # raises the ValidationError itself.
        ("float", float, (10**400,)),
    ],
)
def test_values_as_raises_msgspec_error_on_mismatch(
    data_type: Literal["float", "integer", "string"],
    dtype: type[float] | type[int] | type[str],
    values: tuple[float | int | str | None, ...],
) -> None:
    # The error contract is msgspec.ValidationError (the same error a bare decode
    # raises).
    with pytest.raises(msgspec.ValidationError):
        NdArray(data_type=data_type, values=values).values_as(dtype)


def test_tiled_ndarray_roundtrips() -> None:
    tiled = TiledNdArray(
        data_type="float",
        axis_names=("t", "y", "x"),
        shape=(4, 100, 100),
        tile_sets=(
            TileSet(tile_shape=(1, 100, 100), url_template="http://ex/{t}.covjson"),
        ),
    )
    back = msgspec.json.decode(msgspec.json.encode(tiled), type=TiledNdArray)
    assert back == tiled
    assert back.tile_sets[0].tile_shape == (1, 100, 100)


def test_tiled_ndarray_rank_check() -> None:
    with pytest.raises(ValueError, match="same length as shape"):
        TiledNdArray(
            data_type="float",
            axis_names=("x",),
            shape=(2,),
            tile_sets=(TileSet(tile_shape=(1, 1), url_template="u"),),
        )


def test_tiled_ndarray_requires_non_empty_shape() -> None:
    # Spec 6.3: `shape` MUST be a non-empty array of integers.
    with pytest.raises(ValueError, match="`shape` must be non-empty"):
        TiledNdArray(
            data_type="float",
            axis_names=(),
            shape=(),
            tile_sets=(TileSet(tile_shape=(), url_template="u"),),
        )


def test_tiled_ndarray_requires_non_empty_tile_sets() -> None:
    # Spec 6.3: `tileSets` MUST be a non-empty array of TileSet objects.
    with pytest.raises(ValueError, match="`tileSets` must be non-empty"):
        TiledNdArray(data_type="float", axis_names=("x",), shape=(2,), tile_sets=())


@pytest.mark.parametrize(
    ("blob", "expected"),
    [
        (
            """
            {
              "type": "TiledNdArray",
              "dataType": "float",
              "axisNames": [],
              "shape": [],
              "tileSets": [{"tileShape": [], "urlTemplate": "t"}]
            }
            """,
            "`shape` must be non-empty",
        ),
        (
            """
            {
              "type": "TiledNdArray",
              "dataType": "float",
              "axisNames": ["x"],
              "shape": [1],
              "tileSets": []
            }
            """,
            "`tileSets` must be non-empty",
        ),
    ],
    ids=("empty-shape", "empty-tile-sets"),
)
def test_tiled_ndarray_non_empty_rules_apply_on_decode(
    blob: str, expected: str
) -> None:
    # Both guards live in __post_init__, which msgspec runs during decoding, so
    # each must reject a wire document and not only a direct construction.
    # Decoding wraps the guard's ValueError in a msgspec.ValidationError, which
    # is a ValueError itself only from msgspec 0.21.
    with pytest.raises(msgspec.ValidationError, match=expected):
        msgspec.json.decode(blob, type=TiledNdArray)


def test_tile_shape_allows_null() -> None:
    blob = """
    {
      "type": "TiledNdArray",
      "dataType": "float",
      "axisNames": ["t", "y", "x"],
      "shape": [4, 100, 100],
      "tileSets": [
        {
          "tileShape": [null, 100, 100],
          "urlTemplate": "http://ex/{t}.covjson"
        }
      ]
    }
    """
    tiled = msgspec.json.decode(blob, type=TiledNdArray)
    assert tiled.tile_sets[0].tile_shape == (None, 100, 100)


@pytest.mark.parametrize(
    ("blob", "typ"),
    [
        (
            """
            {
              "type": "NdArray",
              "@context": "https://ex/ctx",
              "dataType": "float",
              "values": [1.0]
            }
            """,
            NdArray,
        ),
        (
            """
            {
              "type": "TiledNdArray",
              "@context": "https://ex/ctx",
              "dataType": "float",
              "axisNames": ["x"],
              "shape": [1],
              "tileSets": [
                {
                  "tileShape": [1],
                  "urlTemplate": "t/{x}"
                }
              ]
            }
            """,
            TiledNdArray,
        ),
    ],
    ids=("ndarray", "tiled-ndarray"),
)
def test_standalone_range_root_preserves_context(
    blob: str, typ: type[NdArray] | type[TiledNdArray]
) -> None:
    # NdArray / TiledNdArray may stand alone as a document root (spec section 6),
    # so each carries the root JSON-LD @context (section 8).
    root = msgspec.json.decode(blob, type=typ)

    assert root.context == "https://ex/ctx"
    assert msgspec.json.decode(msgspec.json.encode(root), type=typ) == root
