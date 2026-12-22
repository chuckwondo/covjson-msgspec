# ADR-0025: Ship only the core in 0.1.0, from a stripped release branch

## Status

Accepted

## Context

The first release exists so that [titiler-covjson] can replace covjson-pydantic,
which blocks its next work in these ways:

- It changes or rejects reduced-precision times. A `t` value of `"2010"` becomes
  `1970-01-01T00:33:30Z` ([titiler-covjson#15], [covjson-pydantic#34]).
- It only stubs composite axes, which a trajectory endpoint needs
  ([titiler-covjson#57]).
- It rejects conformant documents, e.g., a domain given by URL.

None of that needs the xarray, pandas, or geo bridges, subsetting, reference
resolution, or tile assembly, because titiler-covjson builds coverages from its
own arrays and encodes them.

Those parts still held up the release. A release turns whatever it ships into a
compatibility commitment, so each defect found in a bridge's output became
something to fix before 0.1.0, and the list kept growing. An earlier decision
kept the bridges in 0.1.0 because removing code and restoring it later has a
cost of its own.

The parts are also visible from the core. `Coverage` has methods such as
`to_xarray` and `isel`, so leaving a bridge's module out of the documentation
would not hide it.

## Decision

**0.1.0 ships only the core.** The core is what a producer or consumer of
CoverageJSON needs without another data library:

- the model, with `decode`, `encode`, and `NdArray.values_as`
- `validate` and its findings
- `to_datetime`
- the OpenAPI schema helpers, `schema_ref` and `component_schemas`
- the exceptions that those functions raise

The bridges, the NumPy conversions, reference resolution, tile assembly,
subsetting, the HTML display, the HTTP helpers, and every extra are not in the
0.1.0 wheel, its source distribution, or its documentation. They are not there
as provisional features or private modules either.

**`main` keeps everything, and 0.1.0 is released from a branch.** When the core
work is done, `release/0.1` is cut from `main`, the moved parts are deleted
there, and `v0.1.0` is tagged on that branch. The documentation site for 0.1.0
is built from the tag. `release/0.1` is never merged back. 0.2.0 is released
from `main`, so nothing has to be restored.

**A part ships only when it is on a list of what ships.** A script does the
deletion, and it removes every module, exception class, `.code` member, and
extra that its keep-list does not include. Code added to `main` therefore stays
out of 0.1.0 until a pull request adds it to the keep-list. A CI job runs the
script on each pull request and tests the result, so a core change that depends
on a moved part fails before it merges. After the cut, the script and its job
stay on `release/0.1`, and `main` drops them.

**A 0.1.x release takes fixes by cherry-pick from `main`**, and only for a
problem that blocks titiler-covjson or loses data.

**titiler-covjson is the acceptance test.** `v0.1.0` is not tagged until a port
of titiler-covjson to `release/0.1` passes its own test suite.

## Alternatives considered

**Ship everything, and promise only the core.** Rejected. It moves no code, but
`cov.to_xarray()` and `cov.isel()` stay visible on the core class, with only a
docstring to say that they are provisional. Users would build on them.

**Ship the moved parts as private modules.** Rejected. The documentation would
match the chosen approach, but a curious user would find code that already works
for simple cases, and would depend on it.

**Strip `main`, and keep the moved parts on a side branch.** Rejected because of
how git merges a deletion. The first merge of `main` into the side branch would
delete, without a conflict, every moved file that the side branch had not
edited. Outside pull requests against moved code would also have to target the
side branch.

**Publish the bridges as separate packages.** Rejected. The bridges use the
core's private helpers, which would have to become public API first.

## Consequences

- A user who needs a bridge before 0.2.0 has to install from `main`.
- The one-way door in [ADR-0024] covers the classes and codes that 0.1.0 ships,
  which are the ones in `errors.py` at the `v0.1.0` tag. The exceptions for
  moved functions can still change until the release that first ships them.
- 0.1.x can add a name that 0.1.0 left out, but it cannot take back a name that
  0.1.0 shipped. A doubtful name therefore stays off the keep-list.
- `main` has to keep the core and the moved parts in separate files, tests
  included, so that the script can delete whole files.
- `main` and `release/0.1` diverge, so a cherry-picked fix can conflict. The
  limit on what 0.1.x takes keeps that rare.
- The documentation on `main` describes parts that 0.1.0 lacks. The published
  site and the README on PyPI both come from `release/0.1`.
- Revisit the scope if the titiler-covjson port needs a moved part. That part
  then joins the keep-list, and its open issues join 0.1.0.

[ADR-0024]: 0024-raise-or-report.md
[covjson-pydantic#34]: https://github.com/KNMI/covjson-pydantic/issues/34
[titiler-covjson]: https://github.com/developmentseed/titiler-covjson
[titiler-covjson#15]: https://github.com/developmentseed/titiler-covjson/issues/15
[titiler-covjson#57]: https://github.com/developmentseed/titiler-covjson/issues/57
