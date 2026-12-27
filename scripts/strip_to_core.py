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
"""

from __future__ import annotations

import argparse
import ast
import io
import re
import shutil
import subprocess
import symtable
import tomllib
from collections.abc import Iterable, Iterator, Mapping, Sequence, Set
from pathlib import Path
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
    commands = parser.add_subparsers(required=True)
    strip_command = commands.add_parser("strip", help="edit TREE down to the core")
    strip_command.add_argument("tree", metavar="TREE", type=Path)
    strip(parser.parse_args().tree.resolve())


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
    methods = {
        f"{cls}.{name}" for cls, names in MOVED_METHODS.items() for name in names
    }
    source = without_definitions(source, exceptions | methods)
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


def _last_output_line(run: subprocess.CompletedProcess[str]) -> str:
    """Return the last line that a command wrote, to stderr if it wrote any there."""
    lines = (run.stderr.strip() or run.stdout.strip()).splitlines()

    return lines[-1] if lines else f"exit code {run.returncode}"


if __name__ == "__main__":
    main()
