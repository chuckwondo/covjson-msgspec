# Contributing to covjson-msgspec

This is the contributor guide: how to set up, the conventions the code follows,
and how changes get proposed and reviewed. It is the single source of truth for
those. For the library itself, the [documentation](docs/index.md) is the
user-facing introduction. The [design decisions](docs/design/index.md) and
[design tenets](docs/design/tenets.md) explain why the code is shaped the way it
is.

The canonical task list is GitHub issues under the
`0.1.0: first public release` milestone
(`gh issue list --milestone "0.1.0: first public release"`).

## Development setup

This project uses [uv](https://docs.astral.sh/uv/).

```sh
uv sync                          # core + all bridges + dev tooling
uv sync --group typecheck        # also installs basedpyright (Node runtime)
uv sync --group bench            # also installs the benchmark deps
uv sync --group docs             # also installs the docs toolchain (ProperDocs)

uv run pytest                    # tests + doctests (--doctest-modules is on)
uv run ruff check                # lint
uv run ruff format               # format
uv run mypy                      # strict; blocking in CI
uv run basedpyright              # strict; blocking in CI (needs typecheck group)
uvx ty check                     # informational
uvx pyrefly check                # informational
uv run prek run --all-files      # the pre-commit suite

uv run --group docs properdocs build   # build the docs site (serve: ... serve)
```

Type checking runs four checkers: mypy (strict) and basedpyright (strict) are
blocking. Ty and pyrefly are informational. basedpyright bundles a Node runtime
and may not build on every local machine. Rely on CI when it cannot run locally.

The Python floor is `>=3.11`, set to match titiler's floor. Raising it is gated on
titiler moving first (see [ADR-0001](docs/adr/0001-python-3-11-floor.md)).

## Project layout

A thin core (msgspec, a small C extension, plus the pure-Python langcodes) with
opt-in bridges, each lazy-importing its own dependency.

Core model (`src/covjson_msgspec/`):

- `_base.py`: `CovJSONStruct`, the shared wire/codec base (`frozen=True`,
  `omit_defaults=True`, `rename="camel"`). Subclass it only for types that cross
  the CoverageJSON wire.
- Spec structs: `axis.py`, `domain.py`, `range.py`, `coverage.py` (with the codec
  helpers), `referencing.py`, `parameter.py`, `i18n.py`.
- `validation.py`: the opt-in, tiered `validate()`.
- `findings.py`: the findings `validate()` reports (`Issue`, one struct per
  finding kind, and `Severity`).
- `errors.py`: the `CovJSONError` hierarchy.
- `_coordinates.py`: what the spec says about a domain's coordinates, read by
  both `validate()` and the bridges.

Built on the core, which never depends on them at import time:

- `_fetch.py`: the injected-fetcher seam (`Fetch` / `AsyncFetch`). The library
  never performs I/O.
- `assembly.py`: fetches a `TiledNdArray`'s tiles through that seam and stitches
  them into one `NdArray`.
- `media_type.py` (HTTP helpers), `subset.py` (`isel` / `sel`), `_bridging.py`
  (helpers the bridges share), and `_repr.py` (the HTML display).

Bridges, each behind an extra: `numpy` (methods on `NdArray` that delegate to
`_numpy.py`), `xarray.py`, `pandas.py`, `geo.py`. The
[design decisions](docs/design/index.md) cover why a bridge is a method versus a
free function in its own module.

This layout describes `main`. The 0.1.0 release ships only the core
([ADR-0025](docs/adr/0025-core-only-first-release.md)), and the keep-list in
`scripts/strip_to_core.py` says what that is. A new module, exception class, or
docs page stays out of 0.1.0 unless you add it there. A new public method or
function in a module that ships does ship. To keep it out of 0.1.0, list a
method in `MOVED_METHODS` and put its body in a module that does not ship, or
put a function in such a module. Put a new test of a part that stays out in a
file that `MOVED_TESTS` lists, and a helper that only such tests use in a module
that `MOVED_TEST_SUPPORT` lists. CI's `core` job strips a copy of the repository
and checks that it works alone. To run the same check on your last commit,
replace `COPY` with an empty directory outside the repository:

```sh
git archive HEAD | tar -x -C COPY
scripts/strip_to_core.py strip COPY
uv sync --project COPY --no-default-groups --group core-test --all-extras
COPY/.venv/bin/python scripts/strip_to_core.py check . COPY
```

## Coding conventions

The crisp rules. Where a rule carries deeper reasoning, it links to
[Conventions, explained](docs/design/index.md#conventions-explained).

Code:

- `from __future__ import annotations` at the top of every module (after the
  docstring). Write bare annotations. Quote only the strings inside `cast()`.
- Absolute imports only (relative imports are banned by ruff).
- Do not import another module's `_private` member. To share an internal helper,
  give it a home in a `_`-prefixed module and import its non-underscore name
  ([why](docs/design/index.md#conventions-explained)).
- Place `_private` module functions after the public API. Under `src/`, give
  them full numpy-style docstrings with cheap, runnable examples. Elsewhere, one
  sentence is enough, with an example where the logic is not obvious.
- Prefer implicit iteration (comprehensions, generator expressions,
  `itertools.chain`) over explicit `for` / `while` where it stays readable.
- Build behavior from small, single-purpose, composable functions. Compose with
  the standard library rather than point-free combinators that fight the type
  checkers.
- A checker/transform helper returns an iterable rather than mutating a shared
  accumulator.
- Trust type contracts: no runtime `isinstance` check against a type the
  parameter's annotation already excludes.
- Assign an exception message to a `msg` variable before `raise X(msg)` (ruff EM).
- Name a bridge for its destination library or format (`to_pandas`, `to_xarray`,
  `to_geojson`). `to_datatree` is the type-named exception.
- Name a validation finding's payload field for the quantity it holds, and check
  that name reads right standing alone. `at` carries the location, so a payload
  never repeats it.
- snake_case attributes map to lowerCamelCase wire names via `rename="camel"`, so
  ruff N815 is intentionally not applied.
- Put blank lines around block statements (if / for / while / with / try / def /
  class).
- Prefer colons, parentheses, or a shorter sentence to em-dashes. Write a needed
  one as a double hyphen (`--`), never the Unicode character. A definition list
  uses a colon.

Docstrings and doctests:

- Keep doctest lines within 88 characters (ruff E501 checks docstrings). Wrap long
  byte blobs via implicit string concatenation.
- Multi-line JSON in docstrings uses `indent=2` with short arrays kept inline. Do
  not reformat verbatim `msgspec.json.format(indent=2)` output.
- A validation checker's doctest shows what gets flagged, not the JSON pointer
  that prefixes it: pass a root path (`()`), and assert the payload (`.axis`,
  `.key`, `.value`) where it selects the flagged item out of several. Keep `.at`
  where the pointer is itself the behavior: a branch the checker routed down, an
  index it computed, or pointer construction
  ([why](docs/design/index.md#the-pointer-in-a-checker-doctest)).

Documentation:

The docs site renders through mkdocstrings + griffe as Markdown, not
reStructuredText (see [ADR-0014](docs/adr/0014-documentation-toolchain.md)), so
docstrings and the hand-written pages share one set of conventions.

- Cross-reference an API symbol as `` [`name`][covjson_msgspec.public.path] ``:
  the display is the short `name`, and the target is its canonical public
  `__all__` path (`covjson_msgspec.validate`, not the internal
  `covjson_msgspec.validation.validate`). Do not use reStructuredText idiom.
  `` `~mod.name` `` renders as dead literal text, and a trailing `::` renders as
  a stray `::`.
- A target with no rendered anchor renders as plain inline code, not a link: a
  private member, a no-inventory external (`geopandas`, `fastapi`: only the
  numpy, xarray, pandas, and typing inventories are loaded), or an enum member
  (link its enum class instead).
- Link the CoverageJSON spec from docstrings and comments where it teaches the
  wire format. Centralize the spec and RFC links in the module docstring.
- Every section number cites `covjson/specification@2061005` (`spec.md` +
  `domain-types.md`), the revision this project conforms to
  ([ADR-0022](docs/adr/0022-pinned-specification-revision.md)). Quote the pinned
  text verbatim, and label what it does: stated with an RFC 2119 keyword, stated
  without one, or entailed by what is stated. Do not assert a requirement level
  from memory.
- For syntax this does not spell out (admonitions, cross-reference forms, the
  reference-page `:::` stubs), see the
  [mkdocstrings](https://mkdocstrings.github.io/) docs (Material for MkDocs and
  mkdocs-autorefs too). For the reasoning behind a rule,
  [Conventions, explained](docs/design/index.md#conventions-explained).

Tests:

- Place `_helper` functions after all `test_` functions (exception: a helper
  called at module-load time, for example inside a `@pytest.mark.parametrize`
  decorator, must precede its first use).
- Write a test helper as a plain function, not a fixture. A fixture cannot take
  arguments or reach a `parametrize` argument, and pytest matches it by
  parameter name rather than the type checkers verifying it. Reserve fixtures
  for a resource with teardown, such as pytest's built-in `tmp_path`. Share a
  helper across modules through a plain module under `tests/` (`fetchers.py`,
  `samples.py`), never by importing from `conftest.py`.
- Prefer `@pytest.mark.parametrize` over `for` loops inside test functions.
- Do not assert `all(...)` or `any(...)`. A generator is opaque to pytest's
  assertion rewriting, so the failure reads `assert False` and names neither the
  element that broke nor its value. Assert membership against a collected set
  (`assert "axis.form-conflict" not in {i.code for i in issues}`), which prints
  both the value sought and the whole set. For a predicate over every element,
  collect the offenders and assert the collection is empty, putting the
  expectation in the assertion message: the message says what was expected and
  pytest's introspection prints what broke it. For an exact-type check, collect
  `(value, type(value))` pairs, because a subclass such as `numpy.str_` prints
  exactly like `str` on numpy 1.x. `tests/test_conventions.py` fails on an
  `all()` or `any()` call inside an assert, or on its result assigned to a name.

## Contribution process

- Branch off `main`. Do not commit directly to `main`.
- Commit messages hard-wrap (about a 50-character subject, body wrapped at ~72).
  Repo Markdown files hard-wrap prose at 80 columns (not code blocks, tables, or
  long URLs). GitHub issue / PR / comment bodies do not hard-wrap.
- Open a pull request against `main`. PR bodies are not hard-wrapped.
- A `design`-labeled issue evaluates for an ADR at the end of its design pass. If
  one is warranted, write it under [`docs/adr/`](docs/adr/) using the
  [template](docs/adr/template.md) (Title, Status, Context, Decision, Alternatives
  considered, Consequences) and link it from the issue.
