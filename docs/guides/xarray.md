# xarray

The `[xarray]` extra bridges a `Coverage` to a CF-aware
[`xarray.Dataset`](https://docs.xarray.dev/en/stable/), and back. This is a
data-oriented conversion, not a lossless CoverageJSON serialization. Keep the
original CoverageJSON if you need its metadata or exact wire representation.

```python
ds = cov.to_xarray()          # a CF-aware xarray.Dataset (or to_xarray(cov))
cov2 = from_xarray(ds)        # xarray.Dataset -> Coverage
```

The axes become coordinates, each range becomes a data variable, and CF
conventions (units, standard names, the temporal calendar) are applied where the
model carries them. A whole collection maps to a
[`DataTree`](https://docs.xarray.dev/en/stable/):

```python
dt = collection.to_datatree()   # a CoverageCollection -> xarray.DataTree
```

## Round-trip limits

The bridge maps range data and coordinates to xarray and reconstructs a coverage
from the available CF attributes. It does not retain the full CoverageJSON model:

| CoverageJSON members | What happens on the round trip |
| --- | --- |
| Axes and bounds | A length-one dimension becomes a scalar coordinate and is not restored as a range dimension. Numeric axes may be compacted into `start` / `stop` / `num`; set `compact_regular=False` for explicit values. Axis bounds are not preserved, and CF bounds variables are not reconstructed as CoverageJSON bounds. |
| Reference systems | A single horizontal CRS can be recovered, including its ID where carried by the grid-mapping coordinate. Additional horizontal systems and identifier systems are not restored. A vertical or temporal system may be inferred again, but the original vertical CRS ID and temporal `timeScale` are not restored. |
| Parameters and units | The bridge reconstructs parameters from `units` or categorical flags. The label is reconstructed as a single `und` label from `long_name`, `standard_name`, or the variable name; translations and language tags are not recovered. Parameter IDs, labels and descriptions; observed-property IDs and descriptions; and unit labels and symbol types are not restored. A continuous unit is rebuilt from its symbol string. |
| Categories | CF flag values and meanings carry codes and display labels, not the original category identifiers or descriptions. Reconstructed categories use the codes as string IDs. |
| Grouping and JSON-LD | Parameter groups and the original `@context` on a coverage or domain are not reconstructed. |

For example, the sea-ice sample in the project's corpus keeps the unit symbol
`1`, but loses the unit label and type, the observed-property vocabulary URI,
and the parameter description; its English observed-property label becomes
`und`.

Time coordinates are parsed, so the original spelling and reduced-precision
forms are not preserved. On a standard calendar, a `±hh:mm` time offset is
normalized to UTC and represented without a timezone (NumPy has no timezone
type). A non-standard (cftime) calendar drops the offset instead, since such
calendars have no civil UTC to carry one. If you need the offset, resolve the
original axis values with [`to_datetime`](../reference/temporal.md) instead.

See the [bridges reference](../reference/bridges.md) for conversion signatures.
