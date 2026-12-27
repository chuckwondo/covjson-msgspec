#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Strip a checkout of this project down to the core that 0.1.0 ships.

ADR-0025 ships only the core in 0.1.0 and leaves everything else on `main`. This
script deletes the rest from a copy of the repository. What ships is a keep-list, so a
new module, exception class, extra, or docs page stays out until someone lists it here.

Run it on a copy, never on a working checkout, because it edits the tree in place:

    git archive HEAD | tar -x -C COPY
    scripts/strip_to_core.py strip COPY

Then check that the copy works alone, under a Python that has only what it needs:

    uv sync --project COPY --no-default-groups --group core-test --all-extras
    COPY/.venv/bin/python scripts/strip_to_core.py check . COPY
"""

from __future__ import annotations

import argparse
import ast
import io
import json
import re
import shutil
import subprocess
import symtable
import sys
import tomllib
from collections.abc import Iterable, Iterator, Mapping, Sequence, Set
from importlib.metadata import packages_distributions
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Final, NamedTuple

PACKAGE: Final = "covjson_msgspec"

# The modules that ship.
KEEP_MODULES: Final[Set[str]] = {
    "__init__",
    "_base",
    "_coordinates",
    "_reference_invariants",
    "_tiling",
    "axis",
    "coverage",
    "domain",
    "errors",
    "findings",
    "i18n",
    "parameter",
    "range",
    "referencing",
    "schema",
    "temporal",
    "validation",
}

# The exception classes that ship, each with the members of its `Code` that ship.
KEEP_EXCEPTIONS: Final[Mapping[str, Set[str]]] = {
    "CovJSONDecodeError": {
        "BROKEN_INVARIANT",
        "MALFORMED_JSON",
        "SCHEMA_MISMATCH",
    },
    "CovJSONError": set(),
    "CovJSONValidationError": set(),
    "NotConvertibleError": {"UNREPRESENTABLE_VALUE"},
    "ValueOverflowError": set(),
}

# The optional dependencies that ship.
KEEP_EXTRAS: Final[Set[str]] = set()

# The pages, under `docs/`, that ship.
KEEP_PAGES: Final[Set[str]] = {
    "concepts",
    "getting-started",
    "guides/validation",
    "index",
    "reference/coverage",
    "reference/domain",
    "reference/exceptions",
    "reference/index",
    "reference/media-type",
    "reference/parameter",
    "reference/range",
    "reference/referencing",
    "reference/temporal",
    "reference/validation",
}

# The methods on core classes that do not ship.
MOVED_METHODS: Final[Mapping[str, Set[str]]] = {
    "Coverage": {
        "_repr_html_",
        "from_xarray",
        "isel",
        "resolve_references",
        "resolve_references_async",
        "sel",
        "to_geojson",
        "to_geopandas",
        "to_pandas",
        "to_xarray",
    },
    "CoverageCollection": {
        "_repr_html_",
        "from_datatree",
        "resolve_references",
        "resolve_references_async",
        "to_datatree",
        "to_geojson",
        "to_geopandas",
        "to_pandas",
    },
    "Domain": {"_repr_html_"},
    "NdArray": {
        "_repr_html_",
        "from_numpy",
        "to_numpy",
    },
    "Parameter": {"_repr_html_"},
    "TiledNdArray": {
        "_repr_html_",
        "assemble",
        "assemble_async",
    },
}

# The test modules, under `tests/`, that test only what does not ship.
MOVED_TESTS: Final[Set[str]] = {
    "test_assembly",
    "test_best_effort",
    "test_fastapi",
    "test_geo",
    "test_media_type",
    "test_noncore_errors",
    "test_numpy",
    "test_pandas",
    "test_references",
    "test_repr",
    "test_subset",
    "test_xarray",
    "typing/test_typing_references",
}

# The support modules, under `tests/`, that only the moved tests import.
MOVED_TEST_SUPPORT: Final[Set[str]] = {
    "bridge_samples",
    "corpus_docs",
    "fetchers",
}

# The directories, under `docs/`, that stay in the repository but not on the site.
EXCLUDED_DOCS: Final[Set[str]] = {
    "adr",
    "comparison",
    "design",
}


def main() -> None:
    """Run the command that the arguments select."""
    parser = argparse.ArgumentParser(description="Strip a checkout to the core.")
    commands = parser.add_subparsers(dest="command", required=True)
    strip_command = commands.add_parser("strip", help="edit TREE down to the core")
    strip_command.add_argument("tree", metavar="TREE", type=Path)
    check_command = commands.add_parser(
        "check", help="check that STRIPPED, the stripped copy of ORIGINAL, works alone"
    )
    check_command.add_argument("original", metavar="ORIGINAL", type=Path)
    check_command.add_argument("stripped", metavar="STRIPPED", type=Path)
    arguments = parser.parse_args()

    if arguments.command == "strip":
        strip(arguments.tree.resolve())
    else:
        problems = check(arguments.original.resolve(), arguments.stripped.resolve())
        raise SystemExit("\n".join(problems) or None)


def strip(tree: Path) -> None:
    """Edit the checkout at ``tree`` down to the core, in place.

    Parameters
    ----------
    tree
        The root of a copy of the repository.

    Raises
    ------
    SystemExit
        If the keep-list includes a module, exception class, `Code` member, or page
        that does not exist, because a rename has then left the keep-list stale. Also if
        ``tree`` is a git checkout with uncommitted changes, untracked files included,
        because git could not restore what this deletes, or if ``git status`` fails
        there. Also if ``pyproject.toml`` or ``properdocs.yml`` does not have the form
        that this expects, because something that does not ship could then ship.
    CalledProcessError
        If ``ruff`` or ``uv lock`` fails.
    """
    if (tree / ".git").exists():
        # The option overrides a user's setting that hides untracked files.
        status = _captured(
            tree, "git", "status", "--porcelain", "--untracked-files=normal"
        )

        if status.returncode:
            msg = f"git status fails in {tree}: {_last_output_line(status)}"
            raise SystemExit(msg)

        if status.stdout:
            msg = f"{tree} has uncommitted changes, which a strip could delete"
            raise SystemExit(msg)

    package = tree / "src" / PACKAGE
    errors = (package / "errors.py").read_text(encoding="utf-8")

    if missing := [
        *(name for name in sorted(KEEP_MODULES) if not _module(package, name).exists()),
        *_missing_exceptions(errors, KEEP_EXCEPTIONS),
        *(
            f"docs/{name}.md"
            for name in sorted(KEEP_PAGES)
            if not (tree / "docs" / f"{name}.md").exists()
        ),
    ]:
        msg = f"the keep-list includes names that do not exist: {', '.join(missing)}"
        raise SystemExit(msg)

    documentable = _documentable_names(package)
    exceptions = _class_names(errors) - KEEP_EXCEPTIONS.keys()
    modules = {f"{PACKAGE}.{name}" for name in _delete_moved_modules(package)}

    for path in package.glob("*.py"):
        source = path.read_text(encoding="utf-8")
        path.write_text(core_source(source, modules, exceptions), encoding="utf-8")

    _delete_moved_tests(tree / "tests")

    pyproject = tree / "pyproject.toml"
    pyproject.write_text(
        without_extras(pyproject.read_text(encoding="utf-8"), KEEP_EXTRAS),
        encoding="utf-8",
    )

    _tidy(tree, package)
    _strip_docs(tree, documentable - _documentable_names(package))

    _run(tree, "uv", "lock", "--quiet")


def check(original: Path, stripped: Path) -> Iterator[str]:
    """Check that a stripped copy works without what the strip deleted.

    Run this under the Python of an environment that has only the stripped package and
    the ``core-test`` group, because the checks read what that environment installs.

    Parameters
    ----------
    original
        The root of the checkout that the copy was made from.
    stripped
        The root of the stripped copy.

    Yields
    ------
    str
        Each problem, as ``<check>: <what is off>; <what to change>``.

    Raises
    ------
    SystemExit
        If the Python that runs this is not in the stripped copy's environment, because
        the checks would then run against another copy of the package.
    """
    if not Path(sys.prefix).resolve().is_relative_to(stripped):
        msg = f"run this with {stripped / '.venv' / 'bin' / 'python'}"
        raise SystemExit(msg)

    checks = {
        "undeclared_imports": undeclared_imports(stripped),
        "kept_modules_of_moved_methods": kept_modules_of_moved_methods(original),
        "core_error_table": core_error_table(stripped),
        "pages_without_a_removed_name": pages_without_a_removed_name(
            original, stripped
        ),
        "failed_runs": failed_runs(stripped),
        "core_test_run": core_test_run(stripped),
        "passing_moved_tests": passing_moved_tests(original, stripped),
        "unused_test_support": unused_test_support(stripped),
        "dead_code": dead_code(stripped),
    }

    for name, problems in checks.items():
        yield from (f"{name}: {problem}" for problem in problems)


def undeclared_imports(stripped: Path) -> Iterator[str]:
    """Yield each import, in a shipped module, of a package that is not a dependency.

    Running the code cannot find these, because the tools in the environment install
    packages that a user may not have: mypy brings `typing_extensions`.
    """
    project = tomllib.loads((stripped / "pyproject.toml").read_text(encoding="utf-8"))
    table = project["project"]
    requirements = [
        *table["dependencies"],
        *chain.from_iterable(table.get("optional-dependencies", {}).values()),
    ]
    declared = {_distribution_name(requirement) for requirement in requirements}
    installed = {
        module: {_distribution_name(name) for name in names}
        for module, names in packages_distributions().items()
    }

    for path in _package_modules(stripped):
        imports = {
            (line, name.split(".")[0]) for line, name in _runtime_imports(_parsed(path))
        }
        yield from (
            f"{path.name}:{line} imports {module}, which no dependency provides;"
            " declare its distribution, or do not import it"
            for line, module in sorted(imports)
            if not _is_available(module, declared, installed)
        )


def kept_modules_of_moved_methods(original: Path) -> Iterator[str]:
    """Yield each moved method that imports only package modules that ship.

    A method that also imports a module that does not ship cannot ship itself.
    """
    methods = _moved_method_names()

    for path in _package_modules(original):
        yield from (
            f"{name} moves, but every module it imports ships:"
            f" {', '.join(sorted(modules))}; take it off MOVED_METHODS to ship it,"
            " move its body to a module that does not ship, or take one of them off"
            " KEEP_MODULES"
            for statement in _parsed(path).body
            for name, node in _named_definitions(statement)
            if name in methods
            and (modules := _package_imports(node))
            and modules <= KEEP_MODULES
        )


def core_error_table(stripped: Path) -> Iterator[str]:
    """Yield each exception class that only the tests' table or the keep-list has.

    The tests of a property that every exception class has run over the table.
    """
    names = "*(type(error).__name__ for error in samples.CORE_ERRORS)"
    run = _python(stripped / "tests", "-c", f"import samples; print({names})")

    if run.returncode:
        yield (
            f"tests/samples.py fails to import: {_last_output_line(run)};"
            " use only what ships there"
        )
        return

    listed = set(run.stdout.split())

    yield from (
        f"{name} is on the keep-list but not in CORE_ERRORS; add a case to it"
        for name in sorted(KEEP_EXCEPTIONS.keys() - listed)
    )
    yield from (
        f"{name} is in CORE_ERRORS but not on the keep-list; add it, or move its case"
        for name in sorted(listed - KEEP_EXCEPTIONS.keys())
    )


def pages_without_a_removed_name(original: Path, stripped: Path) -> Iterator[str]:
    """Yield each moved page that does not mention anything the strip removes."""
    before, after = (
        _exports(_module(tree / "src" / PACKAGE, "__init__").read_text("utf-8"))
        for tree in (original, stripped)
    )
    methods = chain.from_iterable(MOVED_METHODS.values())
    removed = re.compile(rf"\b(?:{'|'.join(sorted({*(before - after), *methods}))})\b")

    yield from (
        f"docs/{name} moves, but does not mention a removed name; add it to KEEP_PAGES"
        for name in sorted(_moved_pages(original / "docs"))
        if not removed.search((original / "docs" / name).read_text(encoding="utf-8"))
    )


def failed_runs(stripped: Path) -> Iterator[str]:
    """Yield why the package does not import, and each error that mypy reports."""
    if problem := _import_problem(stripped):
        yield problem

    run = _python(stripped, "-m", "mypy", "src", "tests")

    if run.returncode:
        yield from (
            f"mypy: {line}; ship what this uses, or list what uses it as moved"
            for line in _output_lines(run, r".*: error: .*")
        )


def core_test_run(stripped: Path) -> Iterator[str]:
    """Yield each failure of the shipped tests, or each shipped line they do not run.

    It reads lines rather than a percentage, which a partial branch would lower.
    """
    if _import_problem(stripped):
        return

    with TemporaryDirectory() as directory:
        data = f"--data-file={directory}/coverage"
        run = _python(stripped, "-m", "coverage", "run", data, "-m", "pytest")

        if run.returncode:
            yield from (
                f"{line}; ship what this test uses, or list the test as moved"
                for line in _output_lines(run, r"(?:FAILED|ERROR) .*")
            )
            return

        report = _python(stripped, "-m", "coverage", "json", data, "-q", "-o", "-")

    if report.returncode:
        yield f"coverage json failed: {_last_output_line(report)}; fix that first"
        return

    yield from (
        f"{path}:{line} does not run in the shipped tests; add a core test of it"
        for path, file in sorted(json.loads(report.stdout)["files"].items())
        for line in file["missing_lines"]
    )


def passing_moved_tests(original: Path, stripped: Path) -> Iterator[str]:
    """Yield each test in a moved file that passes without what moved."""
    files = [
        f"tests/{name}.py"
        for name in sorted(MOVED_TESTS)
        if (original / "tests" / f"{name}.py").exists()
    ]

    # Without a path, pytest runs the whole suite.
    if not files:
        return

    support = [
        f"tests/{name}.py"
        for name in MOVED_TEST_SUPPORT
        if (original / "tests" / f"{name}.py").exists()
    ]

    with TemporaryDirectory() as directory:
        copy = Path(directory) / "copy"
        shutil.copytree(stripped, copy, ignore=shutil.ignore_patterns(".venv"))

        for name in [*files, *support]:
            (copy / name).parent.mkdir(exist_ok=True)
            shutil.copy(original / name, copy / name)

        run = _python(
            copy, "-m", "pytest", "-rp", "--continue-on-collection-errors", *files
        )

    # 0 and 1 mean that pytest ran the tests. Anything else says nothing about them.
    if run.returncode not in {0, 1}:
        yield f"pytest did not run: {_last_output_line(run)}; fix that first"
        return

    yield from (
        f"{line.removeprefix('PASSED ')} passes on the stripped package; move it to a"
        " core test file"
        for line in run.stdout.splitlines()
        if line.startswith("PASSED ")
    )


def unused_test_support(stripped: Path) -> Iterator[str]:
    """Yield each public function of a test support module that no test file imports."""
    tests = stripped / "tests"
    imported = {
        name
        for path in tests.rglob("*.py")
        for _, name in _runtime_imports(_parsed(path))
    }

    yield from (
        f"tests/{path.name} defines {node.name}, which nothing imports; put it"
        " in a module that MOVED_TEST_SUPPORT lists"
        for path in sorted(tests.glob("*.py"))
        if not path.name.startswith("test_")
        for node in _parsed(path).body
        if isinstance(node, ast.FunctionDef)
        and not node.name.startswith("_")
        and f"{path.stem}.{node.name}" not in imported
    )


def dead_code(stripped: Path) -> Iterator[str]:
    """Yield each private name in a shipped module that nothing uses.

    mypy does not report code that nothing calls, so this finds a helper of a moved part
    left in a shipped module.
    """
    # Pinned, so that a new vulture release cannot fail unchanged code.
    vulture = ("uvx", "--quiet", "vulture@2.16", "--min-confidence", "60")
    run = _captured(stripped, *vulture, f"src/{PACKAGE}")

    # 0 and 3 mean that vulture ran, without and with something to report.
    if run.returncode not in {0, 3}:
        yield f"vulture did not run: {_last_output_line(run)}; fix that first"
        return

    yield from (
        f"{hit}; delete it, or move it to the module that uses it"
        for hit in _private_hits(run.stdout)
    )


def core_source(source: str, modules: Set[str], exceptions: Set[str]) -> str:
    """Drop from a shipped module everything in it that does not ship.

    Parameters
    ----------
    source
        The module's source.
    modules
        The dotted names of the modules that do not ship.
    exceptions
        The names of the exception classes that do not ship.

    Returns
    -------
    str
        The source without them. It can still have imports that nothing uses.
    """
    source = without_definitions(source, exceptions | _moved_method_names())
    source = without_code_members(source, KEEP_EXCEPTIONS)
    source = without_imports(source, modules, exceptions)

    return without_exports(source, _exports(source) - _module_names(source))


def without_definitions(source: str, names: Set[str]) -> str:
    r"""Drop classes and methods, with their decorators.

    Parameters
    ----------
    source
        A module's source.
    names
        What to drop: ``Class`` for a class, ``Class.method`` for a method.

    Returns
    -------
    str
        The source without the definitions.

    Examples
    --------
    >>> source = '''\
    ... class Kept:
    ...     def stays(self): ...
    ...     @property
    ...     def goes(self): ...
    ... class Dropped:
    ...     def stays(self): ...
    ... '''
    >>> print(without_definitions(source, {"Dropped", "Kept.goes"}), end="")
    class Kept:
        def stays(self): ...
    """
    tree = ast.parse(source)
    dropped = {
        node
        for statement in tree.body
        for name, node in _named_definitions(statement)
        if name in names
    }

    return _edited(source, _deletions(source, tree, dropped))


def without_code_members(source: str, kept: Mapping[str, Set[str]]) -> str:
    """Drop members of a class's nested `Code` enum, with their docstring entries.

    Parameters
    ----------
    source
        A module's source.
    kept
        The members to keep, by the name of the class that contains the `Code`. The
        `Code` of a class that is not a key keeps every member.

    Returns
    -------
    str
        The source without the other members.

    Examples
    --------
    >>> source = '''\\
    ... class SomeError(Exception):
    ...     class Code(enum.StrEnum):
    ...         \"\"\"Which case it is.
    ...
    ...         Attributes
    ...         ----------
    ...         DROPPED
    ...             A case that
    ...             does not ship.
    ...
    ...             Its second paragraph.
    ...         KEPT
    ...             A case that ships.
    ...         \"\"\"
    ...
    ...         DROPPED = "dropped"
    ...         KEPT = "kept"
    ... '''
    >>> print(without_code_members(source, {"SomeError": {"KEPT"}}), end="")
    class SomeError(Exception):
        class Code(enum.StrEnum):
            \"\"\"Which case it is.
    <BLANKLINE>
            Attributes
            ----------
            KEPT
                A case that ships.
            \"\"\"
    <BLANKLINE>
            KEPT = "kept"
    """
    tree = ast.parse(source)
    codes = [
        (code, kept[cls.name])
        for cls in tree.body
        if isinstance(cls, ast.ClassDef) and cls.name in kept
        for code in cls.body
        if isinstance(code, ast.ClassDef) and code.name == "Code"
    ]
    dropped = {
        member
        for code, members in codes
        for member in code.body
        if isinstance(member, ast.Assign) and not _target_names(member) <= members
    }

    return _edited(
        source,
        [
            *_deletions(source, tree, dropped),
            *(
                _docstring_edit(source, code.body[0], members)
                for code, members in codes
                if ast.get_docstring(code)
            ),
        ],
    )


def without_imports(source: str, modules: Set[str], names: Set[str]) -> str:
    r"""Drop imports, wherever in the module they are.

    A block that loses its only statement gets a ``pass``, so that the source still
    parses. An import that loses only some of its names moves to one line.

    Parameters
    ----------
    source
        A module's source.
    modules
        The dotted names of the modules whose imports to drop.
    names
        The names to drop from the imports of any other module.

    Returns
    -------
    str
        The source without the imports.

    Examples
    --------
    >>> source = '''\
    ... # Why this module needs the import.
    ... from pkg.moved import helper
    ... from pkg.errors import Dropped, Kept
    ... if TYPE_CHECKING:
    ...     from pkg.moved import Type
    ... def shipped():
    ...     from pkg.moved import other
    ...     return 1
    ... '''
    >>> print(without_imports(source, {"pkg.moved"}, {"Dropped"}), end="")
    from pkg.errors import Kept
    if TYPE_CHECKING:
        pass
    def shipped():
        return 1
    """
    tree = ast.parse(source)
    dropped: set[ast.stmt] = set()
    edits: list[_Edit] = []

    for node in ast.walk(tree):
        match node:
            case ast.Import():
                kept = [alias for alias in node.names if alias.name not in modules]
            case ast.ImportFrom():
                kept = [
                    alias
                    for alias in node.names
                    if alias.name not in names
                    and not {node.module, f"{node.module}.{alias.name}"} & modules
                ]
            case _:
                continue

        if not kept:
            dropped.add(node)
        elif len(kept) < len(node.names):
            node.names = kept
            text = " " * node.col_offset + ast.unparse(node) + "\n"
            edits.append(_Edit(node.lineno, _last_line(node), text))

    return _edited(source, [*edits, *_deletions(source, tree, dropped)])


def without_exports(source: str, names: Set[str]) -> str:
    r"""Drop names from a module's ``__all__``.

    Parameters
    ----------
    source
        A module's source, whose ``__all__`` has one name per line.
    names
        The names to drop.

    Returns
    -------
    str
        The source without the names in ``__all__``.

    Examples
    --------
    >>> source = '''\
    ... __all__ = [
    ...     "dropped",
    ...     "kept",
    ... ]
    ... '''
    >>> print(without_exports(source, {"dropped"}), end="")
    __all__ = [
        "kept",
    ]
    """
    return _edited(
        source,
        [
            _Edit(name.lineno, _last_line(name), "")
            for name in _export_nodes(source)
            if name.value in names
        ],
    )


def without_extras(pyproject: str, kept: Set[str]) -> str:
    r"""Drop optional dependencies, and the development groups' requests for them.

    The comment directly above an extra goes with it. The table's header goes too, with
    its comment, when no extra is left.

    Parameters
    ----------
    pyproject
        The text of ``pyproject.toml``.
    kept
        The names of the extras to keep.

    Returns
    -------
    str
        The text without the other extras.

    Raises
    ------
    SystemExit
        If an extra that is not in ``kept`` is left, because the table does not have the
        form that this expects. The extra would then ship.

    Examples
    --------
    >>> pyproject = '''\
    ... [project]
    ... name = "covjson-msgspec"
    ...
    ... # What the extras are for.
    ... [project.optional-dependencies]
    ... # Why this floor.
    ... numpy = [ "numpy>=1.24" ]
    ... geo = [
    ...   "shapely>=2.0",
    ... ]
    ...
    ... [dependency-groups]
    ... dev = [
    ...   "covjson-msgspec[geo,numpy]",
    ...   "covjson-msgspec[numpy]",
    ...   "ruff",
    ... ]
    ... '''
    >>> print(without_extras(pyproject, {"numpy"}), end="")
    [project]
    name = "covjson-msgspec"
    <BLANKLINE>
    # What the extras are for.
    [project.optional-dependencies]
    # Why this floor.
    numpy = [ "numpy>=1.24" ]
    <BLANKLINE>
    [dependency-groups]
    dev = [
      "covjson-msgspec[numpy]",
      "ruff",
    ]
    >>> print(without_extras(pyproject, set()), end="")
    [project]
    name = "covjson-msgspec"
    <BLANKLINE>
    [dependency-groups]
    dev = [
      "ruff",
    ]
    >>> pyproject = '''\
    ... [project.optional-dependencies] # Bridges.
    ... geo = [ "shapely>=2.0" ]
    ... '''
    >>> without_extras(pyproject, set())
    Traceback (most recent call last):
        ...
    SystemExit: pyproject.toml still has extras that do not ship: geo
    """
    lines = _lines(pyproject)
    header = "[project.optional-dependencies]\n"
    edits: list[_Edit] = []

    if header in lines:
        first = lines.index(header) + 1
        entries = list(_table_entries(lines, first + 1))
        dropped = [entry for entry in entries if entry.name not in kept]
        edits = [_deletion(lines, entry.first, entry.last) for entry in dropped]

        if len(dropped) == len(entries):
            last = entries[-1].last if entries else first
            # The blank line after the table, which would follow the one before it.
            last += lines[last : last + 1] == ["\n"]
            edits = [_deletion(lines, first, last)]

    requests = re.compile(r'\s*"covjson-msgspec\[([^\]]+)\]",?\s*')
    edits += [
        _Edit(number, number, "")
        for number, line in enumerate(lines, start=1)
        if (request := requests.fullmatch(line))
        and not {extra.strip() for extra in request[1].split(",")} <= kept
    ]

    stripped = _edited(pyproject, edits)
    project = tomllib.loads(stripped).get("project", {})

    if left := project.get("optional-dependencies", {}).keys() - kept:
        names = ", ".join(sorted(left))
        msg = f"pyproject.toml still has extras that do not ship: {names}"
        raise SystemExit(msg)

    return stripped


def without_stubs(page: str, removed: Set[str]) -> str:
    r"""Drop the ``:::`` stubs of names that do not ship.

    Parameters
    ----------
    page
        The text of an API reference page.
    removed
        The dotted names whose stubs to drop.

    Returns
    -------
    str
        The text without those stubs, each dropped with its options and the blank line
        above it. A stub of any other name stays, so that the strict docs build reports
        one that is wrong.

    Examples
    --------
    >>> page = '''\
    ... # Ranges
    ...
    ... ::: pkg.Kept
    ...
    ... ::: pkg.Dropped
    ...     options:
    ...       members: false
    ...
    ... ::: pkg.Kept.method
    ... '''
    >>> stripped = without_stubs(page, {"pkg.Dropped"})
    >>> print(stripped, end="")
    # Ranges
    <BLANKLINE>
    ::: pkg.Kept
    <BLANKLINE>
    ::: pkg.Kept.method
    >>> without_stubs(stripped, {"pkg.Dropped"}) == stripped
    True
    """
    return re.sub(
        r"^\n::: (\S+)\n(?: +\S.*\n)*",
        lambda stub: "" if stub[1] in removed else stub[0],
        page,
        flags=re.MULTILINE,
    )


def without_nav_entries(config: str, pages: Set[str]) -> str:
    r"""Drop pages from the site's navigation, with each group that they empty.

    Parameters
    ----------
    config
        The text of ``properdocs.yml``.
    pages
        The paths of the pages to drop, relative to ``docs/``.

    Returns
    -------
    str
        The text without the entries.

    Examples
    --------
    >>> config = '''\
    ... not_in_nav: |
    ...   adr/README.md
    ... nav:
    ...   - Home: index.md
    ...   - Guides:
    ...       - Bridges:
    ...           - numpy: guides/numpy.md
    ...       - Validation: guides/validation.md
    ...   - Design decisions:
    ...       - Records:
    ...           - About: adr/README.md
    ... '''
    >>> pages = {"adr/README.md", "guides/numpy.md"}
    >>> stripped = without_nav_entries(config, pages)
    >>> print(stripped, end="")
    not_in_nav: |
      adr/README.md
    nav:
      - Home: index.md
      - Guides:
          - Validation: guides/validation.md
    >>> without_nav_entries(stripped, pages) == stripped
    True
    """
    kept: list[str] = []

    # From the bottom up, so that a group's remaining entries are known at its title.
    for line in reversed(_lines(config)):
        entry = re.fullmatch(r" *- (?:.* )?(\S+)\n", line)
        is_dropped_page = entry and entry[1] in pages
        is_group = re.fullmatch(r" *- .*:\n", line)
        is_emptied = is_group and not (kept and _indent(kept[-1]) > _indent(line))

        if not is_dropped_page and not is_emptied:
            kept.append(line)

    return "".join(reversed(kept))


def with_excluded_docs(config: str) -> str:
    r"""Leave `EXCLUDED_DOCS` off the site, rather than only out of its navigation.

    A page listed in ``not_in_nav`` is still built and published, so ``exclude_docs``
    replaces that setting, along with the comment directly above it.

    Parameters
    ----------
    config
        The text of ``properdocs.yml``.

    Returns
    -------
    str
        The text with the setting replaced, or unchanged when it already was.

    Raises
    ------
    SystemExit
        If ``not_in_nav`` does not have the form that this expects, because the site
        would then publish the pages.

    Examples
    --------
    >>> config = '''\
    ... # Why these pages are not in the nav.
    ... not_in_nav: |
    ...   adr/template.md
    ...
    ... nav:
    ...   - Home: index.md
    ... '''
    >>> stripped = with_excluded_docs(config)
    >>> print(stripped, end="")
    # Kept in the repository but not published, because these pages also describe what
    # this release does not ship (ADR-0025).
    exclude_docs: |
      adr/
      comparison/
      design/
    <BLANKLINE>
    nav:
      - Home: index.md
    >>> with_excluded_docs(stripped) == stripped
    True
    >>> with_excluded_docs("not_in_nav: adr/template.md\n")
    Traceback (most recent call last):
        ...
    SystemExit: properdocs.yml has no setting of the form `not_in_nav: |`
    """
    directories = "".join(f"  {name}/\n" for name in sorted(EXCLUDED_DOCS))
    setting = (
        "# Kept in the repository but not published, because these pages also describe"
        " what\n# this release does not ship (ADR-0025).\n"
        f"exclude_docs: |\n{directories}"
    )

    stripped = re.sub(
        r"^(?:#.*\n)*not_in_nav: \|\n(?: +\S.*\n)+", setting, config, flags=re.MULTILINE
    )

    if setting not in stripped:
        msg = "properdocs.yml has no setting of the form `not_in_nav: |`"
        raise SystemExit(msg)

    return stripped


class _Edit(NamedTuple):
    """The text that replaces the lines from ``first`` to ``last``, numbered from 1."""

    first: int
    last: int
    text: str


class _Entry(NamedTuple):
    """A ``name = value`` entry of a TOML table, and the lines it is on."""

    name: str
    first: int
    last: int


def _lines(source: str) -> list[str]:
    """Split a text into lines as `ast` numbers them, line endings included.

    `str.splitlines` also splits at characters such as a form feed, which `ast` does
    not count as line endings.
    """
    return list(io.StringIO(source))


def _edited(source: str, edits: Iterable[_Edit]) -> str:
    """Apply edits that do not overlap."""
    lines = _lines(source)

    # From the bottom up, so that an edit does not renumber the lines of the next.
    for first, last, text in sorted(edits, reverse=True):
        lines[first - 1 : last] = [text]

    return "".join(lines)


def _deletions(source: str, tree: ast.AST, dropped: Set[ast.stmt]) -> Iterator[_Edit]:
    """Yield the edits that delete ``dropped`` from the ``source`` of ``tree``.

    The first statement of a block that loses every statement becomes ``pass``.
    """
    lines = _lines(source)

    for parent in ast.walk(tree):
        for block in _blocks(parent):
            is_emptied = not isinstance(parent, ast.Module) and dropped >= set(block)

            for node in dropped & set(block):
                edit = _deletion(lines, _first_line(node), _last_line(node))
                needs_pass = is_emptied and node is block[0]
                text = " " * node.col_offset + "pass\n" if needs_pass else ""
                yield edit._replace(text=text)


def _deletion(lines: list[str], first: int, last: int) -> _Edit:
    """Delete lines together with the comment directly above them."""
    while first > 1 and lines[first - 2].lstrip().startswith("#"):
        first -= 1

    return _Edit(first, last, "")


def _blocks(node: ast.AST) -> Iterator[list[ast.stmt]]:
    """Yield each non-empty list of statements directly inside a node."""
    for field in ("body", "orelse", "finalbody"):
        # A lambda's body and a conditional expression's branches are single nodes.
        if isinstance(block := getattr(node, field, None), list) and block:
            yield block


def _first_line(node: ast.stmt) -> int:
    """Return the line a statement starts on, its decorators included."""
    decorators: list[ast.expr] = getattr(node, "decorator_list", [])

    return min([node.lineno, *(decorator.lineno for decorator in decorators)])


def _last_line(node: ast.stmt | ast.expr) -> int:
    """Return the line a node ends on, which `ast.parse` always records."""
    assert node.end_lineno is not None

    return node.end_lineno


def _named_definitions(node: ast.stmt) -> Iterator[tuple[str, ast.stmt]]:
    """Yield a class and its methods, as ``Class`` and ``Class.method``."""
    if isinstance(node, ast.ClassDef):
        yield node.name, node
        yield from (
            (f"{node.name}.{method.name}", method)
            for method in node.body
            if isinstance(method, ast.FunctionDef | ast.AsyncFunctionDef)
        )


def _target_names(node: ast.Assign) -> Set[str]:
    """Return the names that an assignment binds."""
    return {target.id for target in node.targets if isinstance(target, ast.Name)}


def _docstring_edit(source: str, docstring: ast.stmt, kept: Set[str]) -> _Edit:
    """Drop from a `Code` docstring the entries of the members not in ``kept``.

    An entry is the member's name on its own line, then lines indented further,
    with blank lines between its paragraphs.
    """
    first, last = docstring.lineno, _last_line(docstring)
    text = "".join(_lines(source)[first - 1 : last])

    return _Edit(
        first,
        last,
        re.sub(
            r"^( *)([A-Z][A-Z0-9_]*)\n(?:\n*\1 +\S.*\n)+",
            lambda entry: entry[0] if entry[2] in kept else "",
            text,
            flags=re.MULTILINE,
        ),
    )


def _export_nodes(source: str) -> Sequence[ast.Constant]:
    """Return the nodes of the names in a module's ``__all__``."""
    return [
        name
        for node in ast.parse(source).body
        if isinstance(node, ast.Assign) and "__all__" in _target_names(node)
        if isinstance(node.value, ast.List)
        for name in node.value.elts
        if isinstance(name, ast.Constant)
    ]


def _exports(source: str) -> Set[str]:
    """Return the names in a module's ``__all__``."""
    return {str(name.value) for name in _export_nodes(source)}


def _module_names(source: str) -> Set[str]:
    """Return the names that a module defines or imports at its top level."""
    symbols = symtable.symtable(source, "<source>", "exec").get_symbols()

    return {
        symbol.get_name()
        for symbol in symbols
        if symbol.is_assigned() or symbol.is_imported()
    }


def _indent(line: str) -> int:
    """Return how many spaces a line starts with."""
    return len(line) - len(line.lstrip(" "))


def _table_entries(lines: list[str], start: int) -> Iterator[_Entry]:
    """Yield the entries of the TOML table whose first line after its header is given.

    An entry's value can run over several lines.
    """
    first = start

    for number in range(first, len(lines) + 1):
        if lines[number - 1].startswith("["):
            return

        try:
            entry = tomllib.loads("".join(lines[first - 1 : number]))
        except tomllib.TOMLDecodeError:
            continue

        if entry:
            [name] = entry
            yield _Entry(name, first, number)

        first = number + 1


def _class_names(source: str) -> Set[str]:
    """Return the names of a module's top-level classes."""
    return {
        node.name for node in ast.parse(source).body if isinstance(node, ast.ClassDef)
    }


def _missing_exceptions(errors: str, kept: Mapping[str, Set[str]]) -> Iterator[str]:
    """Yield each kept class, or member of its `Code`, that ``errors`` does not have."""
    classes = {
        node.name: node
        for node in ast.parse(errors).body
        if isinstance(node, ast.ClassDef)
    }

    for name, members in kept.items():
        if name not in classes:
            yield name
            continue

        defined = {
            target
            for code in classes[name].body
            if isinstance(code, ast.ClassDef) and code.name == "Code"
            for member in code.body
            if isinstance(member, ast.Assign)
            for target in _target_names(member)
        }
        yield from (f"{name}.Code.{member}" for member in sorted(members - defined))


def _module(package: Path, name: str) -> Path:
    """Return the path of a module of the package."""
    return package / f"{name}.py"


def _delete_moved_modules(package: Path) -> Set[str]:
    """Delete what the package has besides the shipped modules, and return its names."""
    kept = {
        *(_module(package, name) for name in KEEP_MODULES),
        package / "__pycache__",
        package / "py.typed",
    }
    moved = set(package.iterdir()) - kept

    for path in moved:
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()

    return {path.stem for path in moved}


def _delete_moved_tests(tests: Path) -> None:
    """Delete the moved tests and their support, and a directory left empty."""
    for name in MOVED_TESTS | MOVED_TEST_SUPPORT:
        path = tests / f"{name}.py"
        path.unlink(missing_ok=True)

        # git does not record an empty directory, so a checkout never has one.
        if path.parent.exists() and not list(path.parent.iterdir()):
            path.parent.rmdir()


def _documentable_names(package: Path) -> Set[str]:
    """Return the dotted names that a stub in the API reference can refer to.

    These are the package's exports, and each top-level name of its modules.
    """
    exports = _exports(_module(package, "__init__").read_text(encoding="utf-8"))

    return {
        *(f"{PACKAGE}.{name}" for name in exports),
        *(
            f"{PACKAGE}.{path.stem}.{name}"
            for path in package.glob("*.py")
            for name in _module_names(path.read_text(encoding="utf-8"))
        ),
    }


def _moved_pages(docs: Path) -> Set[str]:
    """Return the paths, relative to ``docs``, of the pages that do not ship.

    It leaves out the pages in `EXCLUDED_DOCS`, because they stay in the repository.
    """
    pages = {path.relative_to(docs) for path in docs.rglob("*.md")}

    return {
        page.as_posix()
        for page in pages
        if page.parts[0] not in EXCLUDED_DOCS
        and page.with_suffix("").as_posix() not in KEEP_PAGES
    }


def _strip_docs(tree: Path, removed: Set[str]) -> None:
    """Delete the moved pages, and what the rest of the site has about them."""
    docs = tree / "docs"
    moved = _moved_pages(docs)

    for name in moved:
        (docs / name).unlink()

    for path in (docs / "reference").glob("*.md"):
        page = path.read_text(encoding="utf-8")
        path.write_text(without_stubs(page, removed), encoding="utf-8")

    excluded = {
        path.relative_to(docs).as_posix()
        for name in EXCLUDED_DOCS
        for path in (docs / name).rglob("*.md")
    }
    config = tree / "properdocs.yml"
    text = without_nav_entries(config.read_text(encoding="utf-8"), moved | excluded)
    config.write_text(with_excluded_docs(text), encoding="utf-8")


def _tidy(tree: Path, package: Path) -> None:
    """Remove the imports that the deletions left unused, and format the source."""
    lock = tomllib.loads((tree / "uv.lock").read_text(encoding="utf-8"))
    version = next(p["version"] for p in lock["package"] if p["name"] == "ruff")
    ruff = ("uvx", "--quiet", f"ruff@{version}")
    # What the deletions leave: an unused import (F401), an extra blank line after the
    # imports (I001), and an empty `if TYPE_CHECKING:` block (TC005).
    fix = ("check", "--select", "F401,I001,TC005", "--fix")

    # Without --no-cache, ruff leaves its cache in the tree.
    for command in (fix, ("format",)):
        _run(tree, *ruff, *command, "--no-cache", "--quiet", str(package))


def _run(tree: Path, *command: str) -> None:
    """Run a command in the tree, and raise if it fails."""
    subprocess.run(command, cwd=tree, check=True)


def _captured(tree: Path, *command: str) -> subprocess.CompletedProcess[str]:
    """Run a command in the tree, and return its exit code and output."""
    return subprocess.run(
        command, cwd=tree, check=False, capture_output=True, encoding="utf-8"
    )


def _python(tree: Path, *arguments: str) -> subprocess.CompletedProcess[str]:
    """Run the Python that runs this script, in the tree."""
    return _captured(tree, sys.executable, *arguments)


def _last_output_line(run: subprocess.CompletedProcess[str]) -> str:
    """Return the last line that a command wrote, to stderr if it wrote any there."""
    lines = (run.stderr.strip() or run.stdout.strip()).splitlines()

    return lines[-1] if lines else f"exit code {run.returncode}"


def _output_lines(run: subprocess.CompletedProcess[str], pattern: str) -> Sequence[str]:
    """Return the matching lines of a failed command's output, or else the last one."""
    matching = [line for line in run.stdout.splitlines() if re.fullmatch(pattern, line)]

    return matching or [_last_output_line(run)]


def _import_problem(stripped: Path) -> str | None:
    """Return why the package does not import, or None when it does."""
    run = _python(stripped, "-c", f"import {PACKAGE}")

    if run.returncode:
        return (
            f"import {PACKAGE} fails: {_last_output_line(run)};"
            " ship what it imports, or do not import it"
        )

    return None


def _package_modules(tree: Path) -> Sequence[Path]:
    """Return the paths of the package's modules in a checkout."""
    return sorted((tree / "src" / PACKAGE).glob("*.py"))


def _parsed(path: Path) -> ast.Module:
    """Parse a source file."""
    return ast.parse(path.read_text(encoding="utf-8"))


def _moved_method_names() -> Set[str]:
    """Return the methods that do not ship, as ``Class.method``."""
    return {f"{cls}.{name}" for cls, names in MOVED_METHODS.items() for name in names}


def _distribution_name(requirement: str) -> str:
    """Return the normalized name in a requirement.

    >>> _distribution_name("Ruamel_yaml[jinja2]>=0.18")
    'ruamel-yaml'
    """
    name = re.split(r"[^\w.-]", requirement, maxsplit=1)[0]

    return re.sub(r"[-_.]+", "-", name).lower()


def _runtime_imports(node: ast.AST) -> Iterator[tuple[int, str]]:
    r"""Yield the line and the dotted name of each import that can run.

    That includes one inside a function, but not one under ``if TYPE_CHECKING:``.

    >>> source = '''
    ... from pkg.errors import One, Two
    ... if TYPE_CHECKING:
    ...     import numpy
    ... def lazy():
    ...     import yaml
    ... '''
    >>> list(_runtime_imports(ast.parse(source)))
    [(2, 'pkg.errors.One'), (2, 'pkg.errors.Two'), (6, 'yaml')]
    """
    skipped: Sequence[ast.AST] = []

    match node:
        case ast.Import():
            yield from ((node.lineno, alias.name) for alias in node.names)
        case ast.ImportFrom():
            yield from (
                (node.lineno, f"{node.module}.{alias.name}") for alias in node.names
            )
        case ast.If(test=ast.Name(id="TYPE_CHECKING")):
            skipped = node.body
        case _:
            pass

    for child in ast.iter_child_nodes(node):
        if child not in skipped:
            yield from _runtime_imports(child)


def _package_imports(node: ast.AST) -> Set[str]:
    """Return the names of the package's own modules that a node can import.

    >>> source = '''
    ... def method():
    ...     import json
    ...     from covjson_msgspec.validation import validate
    ...     from covjson_msgspec.xarray import to_xarray
    ... '''
    >>> sorted(_package_imports(ast.parse(source)))
    ['validation', 'xarray']
    """
    return {
        name.split(".")[1]
        for _, name in _runtime_imports(node)
        if name.startswith(f"{PACKAGE}.")
    }


def _is_available(
    module: str, declared: Set[str], installed: Mapping[str, Set[str]]
) -> bool:
    """Return whether a user with the package and its extras can import a module.

    Parameters
    ----------
    module
        A top-level module name, such as ``yaml``.
    declared
        The names of the distributions that the package and its extras depend on.
    installed
        The names of the distributions that provide each installed module. The standard
        library is not in it, and neither is a module that is not installed.

    Examples
    --------
    >>> installed = {"yaml": {"pyyaml"}, "typing_extensions": {"typing-extensions"}}
    >>> _is_available("yaml", {"pyyaml"}, installed)
    True
    >>> _is_available("typing_extensions", {"pyyaml"}, installed)
    False
    >>> _is_available("not_installed", {"pyyaml"}, installed)
    False
    >>> _is_available("json", {"pyyaml"}, installed)
    True
    >>> _is_available("covjson_msgspec", {"pyyaml"}, installed)
    True
    """
    return (
        module == PACKAGE
        or module in sys.stdlib_module_names
        or not declared.isdisjoint(installed.get(module, set()))
    )


def _private_hits(report: str) -> Iterator[str]:
    r"""Yield the lines of a vulture report that are about private code.

    That is any name in a private module, and an underscore name elsewhere. A public
    name that the package itself does not use can still have users.

    >>> report = '''\
    ... src/pkg/_tiling.py:3: unused function 'helper' (60% confidence)
    ... src/pkg/range.py:7: unused function '_helper' (60% confidence)
    ... src/pkg/range.py:9: unused method 'tile_count' (60% confidence)
    ... src/pkg/__init__.py:2: unused variable 'version' (60% confidence)
    ... '''
    >>> print(*_private_hits(report), sep="\n")
    src/pkg/_tiling.py:3: unused function 'helper' (60% confidence)
    src/pkg/range.py:7: unused function '_helper' (60% confidence)
    """
    private = re.compile(r".*/_(?!_)\w+\.py:\d+: .*|.*:\d+: .* '_\w*' .*")

    return (line for line in report.splitlines() if private.fullmatch(line))


if __name__ == "__main__":
    main()
