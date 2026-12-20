"""The documentation cannot rot: its code runs, and its tables match the code.

``MIGRATION.md`` and the quick start of ``README.md`` hold Python examples. Each
example runs in its own interpreter, in a temporary directory that holds a copy of the
sample files, with every ``DeprecationWarning`` and ``UserWarning`` turned into an
error. An example that shows a warning catches it itself, so a block that claims
nothing about warnings stays warning-free. A block that is followed by a ``text``
block must print exactly that text.

The tests also check the migration tables against the code: every deprecated name
warns once, names its replacement, and the replacement is the same object; every name
that warns is in the table; the table of options, the table of formats and types, and
the dotted names in code spans match the code.
"""

from __future__ import annotations

import dataclasses
import importlib
import io
import re
import shutil
import subprocess
import sys
import types
import typing
import warnings
from pathlib import Path

import numpy as np
import pytest

import RsWaveform
from RsWaveform import (
    MultiChannelWaveform,
    MultiSegmentWaveform,
    Waveform,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(__file__).resolve().parent / "data"
MIGRATION = ROOT / "MIGRATION.md"
README = ROOT / "README.md"

# The sections of the README whose Python blocks run: the quick start, the examples
# of the legacy classes, and the streaming and bulk examples, which read and write
# small files.
README_SECTIONS = (
    "Quick start",
    "Legacy classes",
    "Load waveform files (legacy classes)",
    "Save waveform files (legacy classes)",
    "Load iqw files (legacy classes)",
    "Save iqw files (legacy classes)",
    "Load iqtar files (legacy classes)",
    "Save iqtar files (legacy classes)",
    "Digital signal processing utilities",
    "Streaming, bulk writing and conversion",
    "Bulk reading and writing",
    "Register a file format",
)

FENCE = re.compile(r"^```(\S*)\s*$")
HEADING = re.compile(r"^#{1,6}\s+(.*?)\s*$")
CODE_SPAN = re.compile(r"`([^`\n]+)`")
FENCED = re.compile(r"^```.*?^```", re.MULTILINE | re.DOTALL)
TIMEOUT_SECONDS = 120
PYTHON_LANGUAGES = ("python", "py")


@dataclasses.dataclass(frozen=True)
class Block:
    """A fenced code block of a Markdown file."""

    path: Path
    line: int
    language: str
    code: str
    section: str
    output: str | None

    @property
    def name(self) -> str:
        return f"{self.path.name}:{self.line}"


def read_blocks(path: Path) -> list[Block]:
    """Return the Python blocks of ``path``, each with the output block that follows."""
    lines = path.read_text(encoding="utf-8").splitlines()
    fenced: list[tuple[int, str, str, str]] = []
    section = ""
    index = 0
    while index < len(lines):
        line = lines[index]
        opening = FENCE.match(line)
        if opening is None:
            heading = HEADING.match(line)
            if heading:
                section = heading.group(1)
            index += 1
            continue
        start = index
        index += 1
        body: list[str] = []
        while index < len(lines) and not lines[index].startswith("```"):
            body.append(lines[index])
            index += 1
        index += 1
        fenced.append((start + 1, opening.group(1), "\n".join(body) + "\n", section))
    blocks = []
    for position, (line_number, language, code, block_section) in enumerate(fenced):
        if language not in PYTHON_LANGUAGES:
            continue
        following = fenced[position + 1] if position + 1 < len(fenced) else None
        output = None
        if following is not None and following[1] == "text":
            output = following[2]
        blocks.append(Block(path, line_number, language, code, block_section, output))
    return blocks


MIGRATION_BLOCKS = read_blocks(MIGRATION)
README_BLOCKS = [
    block for block in read_blocks(README) if block.section in README_SECTIONS
]


def run_block(block: Block, work: Path) -> subprocess.CompletedProcess[str]:
    """Run ``block`` in a new interpreter in ``work``, with warnings as errors."""
    shutil.copytree(
        DATA,
        work / "tests" / "data",
        ignore=shutil.ignore_patterns("*huge*"),
    )
    script = work / "example.py"
    script.write_text(block.code, encoding="utf-8")
    return subprocess.run(  # noqa: S603 - the test interpreter and a script we wrote
        [
            sys.executable,
            "-W",
            "error::DeprecationWarning",
            "-W",
            "error::UserWarning",
            str(script),
        ],
        cwd=work,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
        timeout=TIMEOUT_SECONDS,
    )


def test_the_parser_finds_the_examples():
    assert len(MIGRATION_BLOCKS) >= 20
    assert sum(block.output is not None for block in MIGRATION_BLOCKS) >= 15
    quick_start = [block for block in README_BLOCKS if block.section == "Quick start"]
    assert len(quick_start) >= 3
    assert {block.section for block in README_BLOCKS} == set(README_SECTIONS)


@pytest.mark.parametrize(
    "block", MIGRATION_BLOCKS + README_BLOCKS, ids=lambda block: block.name
)
def test_example_runs_without_warnings_and_prints_its_output(block, tmp_path):
    result = run_block(block, tmp_path)

    assert result.returncode == 0, f"{block.name}\n{result.stderr}"
    assert result.stderr == "", f"{block.name}\n{result.stderr}"
    if block.output is not None:
        assert result.stdout.splitlines() == block.output.splitlines(), block.name


# The tables ##########################################################################


def tables(path: Path, heading: str) -> list[list[list[str]]]:
    """Return the tables below ``heading`` (until the next heading of its level)."""
    lines = path.read_text(encoding="utf-8").splitlines()
    start = next(
        i
        for i, line in enumerate(lines)
        if HEADING.match(line) and line.lstrip("# ").strip() == heading
    )
    level = len(lines[start]) - len(lines[start].lstrip("#"))
    found: list[list[list[str]]] = []
    current: list[list[str]] = []
    for line in lines[start + 1 :]:
        match = HEADING.match(line)
        if match and len(line) - len(line.lstrip("#")) <= level:
            break
        if line.startswith("|"):
            cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
            if set("".join(cells)) <= set("-: "):
                continue
            current.append(cells)
        elif current:
            found.append(current)
            current = []
    if current:
        found.append(current)
    return found


def spans(cell: str) -> list[str]:
    return CODE_SPAN.findall(cell)


def table_rows(tables_: list[list[list[str]]]) -> list[tuple[str, str, list[str]]]:
    rows = []
    for table in tables_:
        assert table[0][0] == "Old name"
        for old, replacement, new_code in table[1:]:
            (old_name,) = spans(old)
            (replacement_name,) = spans(replacement)
            rows.append((old_name, replacement_name, spans(new_code)))
    return rows


NAME_ROWS = table_rows(tables(MIGRATION, "Names removed in 1.0"))

# The removed root names that are not bound at all (see ``RsWaveform.__getattr__``).
_UNBOUND_ROOT_NAMES = frozenset(
    typing.cast("typing.Any", RsWaveform)._UNBOUND_REMOVED_NAMES  # noqa: SLF001
)


def resolve(path: str) -> tuple[types.ModuleType, str]:
    """Split a dotted path into the longest importable module and the last name."""
    parts = path.split(".")
    for cut in range(len(parts) - 1, 0, -1):
        try:
            module = importlib.import_module(".".join(parts[:cut]))
        except ImportError:
            continue
        assert cut == len(parts) - 1, f"{path} has more than one attribute"
        return module, parts[-1]
    raise AssertionError(f"{path} is not an importable path")


def read_attribute(module: types.ModuleType, name: str) -> typing.Any:
    """Read ``module.name`` as source code of this file does."""
    code = compile(f"module.{name}", __file__, "eval")
    return eval(code, {"module": module})  # noqa: S307 - a fixed expression


def test_the_name_tables_have_rows():
    assert len(NAME_ROWS) >= 35
    assert len({old for old, _, _ in NAME_ROWS}) == len(NAME_ROWS)


@pytest.mark.parametrize(
    ("old", "replacement", "new_code"), NAME_ROWS, ids=[row[0] for row in NAME_ROWS]
)
def test_a_listed_name_raises_with_its_replacement(old, replacement, new_code):
    module, name = resolve(old)

    with pytest.raises(AttributeError) as info:
        read_attribute(module, name)
    text = str(info.value)
    assert text.startswith(f"{old} was removed in 1.0; ")
    assert f"use {replacement} instead" in text
    for item in new_code:
        assert item in text

    with pytest.raises(ImportError, match="was removed in 1.0"):
        exec(  # noqa: S102 - a fixed import statement of the table
            compile(f"from {module.__name__} import {name}", __file__, "exec"), {}
        )

    if module is RsWaveform and name in _UNBOUND_ROOT_NAMES:
        # Not bound: introspection sees nothing, and a default comes back.
        sentinel = object()
        assert hasattr(module, name) is False
        assert getattr(module, name, sentinel) is sentinel
        return

    old_object = getattr(module, name)  # pickle resolves it this way
    new_module, new_name = resolve(replacement)
    new_object = getattr(new_module, new_name)
    if isinstance(old_object, type) and old_object is not new_object:
        assert issubclass(old_object, new_object)
    else:
        assert old_object is new_object


def test_the_root_names_that_were_removed_are_in_the_table():
    removed = {
        *typing.cast("typing.Any", type(RsWaveform))._removed_targets,  # noqa: SLF001
        *_UNBOUND_ROOT_NAMES,
    }
    documented = {old for old, _, _ in NAME_ROWS}

    missing = {f"RsWaveform.{name}" for name in removed} - documented
    assert not missing
    assert "RsWaveform.IntegerIndexedProperty" in documented


ALIAS_MODULES = [
    "RsWaveform.storage",
    "RsWaveform.parent_storage",
    "RsWaveform.meta",
    "RsWaveform.meta.meta_base",
    "RsWaveform.meta.meta_wv",
    "RsWaveform.meta.meta_iqtar",
    "RsWaveform.meta.defaults",
    "RsWaveform.load_interface",
    "RsWaveform.save_interface",
    "RsWaveform.utility.integer_indexedproperty",
]


def defined_in(value: object, module: types.ModuleType) -> bool:
    """Tell whether ``value`` is defined in ``module``, not imported into it."""
    if isinstance(value, types.ModuleType):
        return False
    owner = getattr(value, "__module__", None)
    if owner is None:
        return True  # a constant: a dict or a number has no module
    return owner == module.__name__


@pytest.mark.parametrize("module_name", ALIAS_MODULES)
def test_every_name_that_an_old_module_defines_is_in_the_table(module_name):
    module = importlib.import_module(module_name)
    target = typing.cast("typing.Any", type(module))._alias_target  # noqa: SLF001
    documented = {old for old, _, _ in NAME_ROWS}

    # The alias lists no name in ``__all__``; the names of the target are the old ones.
    old_names = getattr(target, "__all__", None) or [
        name for name in vars(target) if not name.startswith("_")
    ]
    missing = [
        f"{module_name}.{name}"
        for name in old_names
        if defined_in(getattr(target, name), target)
        and f"{module_name}.{name}" not in documented
    ]

    assert not missing


def test_the_other_deprecations_warn_as_the_table_says(tmp_path):
    [table] = tables(MIGRATION, "Other deprecations that stay from 0.6")
    listed = " ".join(row[0] for row in table[1:])
    for marker in ("`scale=`", "`bool`", "fake_jit", "`_extract_pairs`"):
        assert marker in listed

    w = Waveform(np.zeros(4, dtype=np.complex64), 1e6)
    with pytest.warns(DeprecationWarning, match="use gain instead"):
        w.save(tmp_path / "scale.wv", scale=32768)

    wf = RsWaveform.legacy.RsWaveform(file=str(DATA / "dummy_mwv.wv"))
    with pytest.warns(DeprecationWarning, match="use an int"):
        wf.data[True]

    result = subprocess.run(  # noqa: S603 - the test interpreter and fixed code
        [
            sys.executable,
            "-W",
            "error::DeprecationWarning",
            "-c",
            "import RsWaveform.utility.fake_jit",
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=TIMEOUT_SECONDS,
    )
    assert result.returncode != 0
    assert "fake_jit is deprecated" in result.stderr

    with pytest.warns(DeprecationWarning, match="_extract_pairs"):
        RsWaveform.wv.Load._extract_pairs(b"\x00\x00\x00\x00")


@pytest.mark.parametrize(
    "code",
    [
        "import RsWaveform; import RsWaveform.legacy",
        (
            "import RsWaveform; getattr(RsWaveform, 'Iqw'); "
            "getattr(RsWaveform, 'Storage', None); "
            "hasattr(RsWaveform, 'Meta'); dir(RsWaveform); vars(RsWaveform)"
        ),
        "from RsWaveform import *",
        "import RsWaveform.storage, RsWaveform.meta, RsWaveform.load_interface",
    ],
    ids=["import", "getattr-hasattr-dir-vars", "star-import", "import-old-modules"],
)
def test_the_paths_that_the_timeline_calls_silent_are_silent(code):
    result = subprocess.run(  # noqa: S603 - the test interpreter and fixed code
        [sys.executable, "-W", "error::DeprecationWarning", "-c", code],
        capture_output=True,
        text=True,
        check=False,
        timeout=TIMEOUT_SECONDS,
    )

    assert result.returncode == 0, result.stderr


def test_reading_a_removed_name_raises_and_names_the_new_path():
    result = subprocess.run(  # noqa: S603 - the test interpreter and fixed code
        [sys.executable, "-c", "import RsWaveform; RsWaveform.Storage"],
        capture_output=True,
        text=True,
        check=False,
        timeout=TIMEOUT_SECONDS,
    )

    assert result.returncode != 0
    assert "AttributeError" in result.stderr
    assert "RsWaveform.legacy.Storage" in result.stderr


# The option tables ###################################################################

FORMAT_NAMES = {"wv": "wv", "iqw": "iqw", "iq.tar": "iqtar", "npz": "npz"}


def option_names(cell: str) -> set[str]:
    return {span for span in spans(cell) if span.islower()}


def listed_options(verb: str, format_name: str) -> set[str]:
    """Return the options that the error of an unknown option lists."""
    try:
        if verb == "load":
            RsWaveform.load(io.BytesIO(b""), format=format_name, bogus=1)
        else:
            w = Waveform(np.zeros(2, dtype=np.complex64), 1e6)
            RsWaveform.save(w, io.BytesIO(), format=format_name, bogus=1)
    except TypeError as error:
        return set(re.split(r",\s*", str(error).split("options: ")[1]))
    raise AssertionError("an unknown option must raise TypeError")


def test_the_option_table_matches_the_options_of_the_formats():
    [table] = tables(MIGRATION, "Options")
    assert [row[0] for row in table[1:]] == list(FORMAT_NAMES)

    for label, load_cell, save_cell in table[1:]:
        format_name = FORMAT_NAMES[label]
        assert option_names(load_cell) == listed_options("load", format_name), label
        assert option_names(save_cell) == listed_options("save", format_name), label


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_the_guide_names_the_format_names_that_the_package_knows():
    text = MIGRATION.read_text(encoding="utf-8")
    for name in FORMAT_NAMES.values():
        assert f'`"{name}"`' in text
        RsWaveform.save(
            Waveform(np.zeros(2, np.complex64), 1e6), io.BytesIO(), format=name
        )


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_the_format_table_matches_the_types_that_the_formats_hold():
    [table] = tables(MIGRATION, "Which format holds which type")
    header = table[0]
    iq = np.zeros(4, dtype=np.complex64)
    part = Waveform(iq, 1e6)
    samples = {
        "`Waveform`": part,
        "`MultiSegmentWaveform`": MultiSegmentWaveform([part, part]),
        "`MultiChannelWaveform`": MultiChannelWaveform([part, part]),
    }

    for label, *answers in table[1:]:
        format_name = FORMAT_NAMES[label]
        for column, answer in zip(header[1:], answers, strict=True):
            target = io.BytesIO()
            if answer == "yes":
                RsWaveform.save(samples[column], target, format=format_name)
            else:
                assert answer == "no"
                with pytest.raises(TypeError):
                    RsWaveform.save(samples[column], target, format=format_name)


# The names in the text ###############################################################

PREFIXES = ("wv.", "iqw.", "iqtar.", "npz.")
ROOT_ALIASES = {
    "Waveform",
    "MultiSegmentWaveform",
    "MultiChannelWaveform",
    "WaveformLike",
}


def dotted_names(path: Path) -> set[str]:
    """Return the code spans of ``path`` that are dotted names of the package."""
    text = FENCED.sub("", path.read_text(encoding="utf-8"))
    names = set()
    for span in CODE_SPAN.findall(text):
        if not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*(\.[A-Za-z_][A-Za-z_0-9]*)+", span):
            continue
        if span.startswith(PREFIXES):
            span = f"RsWaveform.{span}"
        if span.startswith("RsWaveform."):
            names.add(span)
    return names


def resolves(path: str) -> bool:
    """Tell whether the dotted ``path`` leads to an object, without warnings."""
    parts = path.split(".")
    for cut in range(len(parts), 0, -1):
        try:
            value: typing.Any = importlib.import_module(".".join(parts[:cut]))
        except ImportError:
            continue
        try:
            for part in parts[cut:]:
                value = getattr(value, part)
        except AttributeError:
            return False
        return True
    return False


def test_every_dotted_name_in_the_migration_guide_exists():
    # The removed root names that are not bound have their own test above.
    names = dotted_names(MIGRATION) - {f"RsWaveform.{n}" for n in _UNBOUND_ROOT_NAMES}
    assert len(names) >= 60

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        missing = sorted(name for name in names if not resolves(name))

    assert not missing


def test_every_public_name_of_the_guide_is_exported_by_the_package():
    text = MIGRATION.read_text(encoding="utf-8")
    for name in ROOT_ALIASES:
        assert name in RsWaveform.__all__
        assert f"`{name}`" in text


# Claims about errors and defaults ####################################################


@pytest.mark.parametrize(
    ("value", "error"),
    [
        ("abc", ValueError),
        ("", ValueError),
        (0, ValueError),
        (-1.0, ValueError),
        (float("nan"), ValueError),
        (True, TypeError),
        (1 + 2j, TypeError),
        (np.complex64(1 + 1j), TypeError),
        ([1], TypeError),
        ((1,), TypeError),
        ({"a": 1}, TypeError),
        (np.array([1.0, 2.0]), TypeError),
        (None, None),
        ("2", None),
        (np.array(2.0), None),
    ],
    ids=repr,
)
def test_full_scale_volts_error_types_are_the_documented_ones(value, error):
    w = Waveform(np.ones(4, dtype=np.complex64), 1e6, {"full_scale_volts": value})

    if error is None:
        RsWaveform.save(w, io.BytesIO(), format="iqtar")
    else:
        with pytest.raises(error):
            RsWaveform.save(w, io.BytesIO(), format="iqtar")


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_read_many_tells_an_omitted_as_type_from_none(tmp_path):
    path = tmp_path / "a.wv"
    Waveform(np.ones(4, dtype=np.complex64), 1e6).save(path)

    [omitted] = RsWaveform.read_many([path])
    [explicit] = RsWaveform.read_many([path], as_type=None)

    assert type(omitted).__name__ == "ParentStorage"
    assert type(explicit) is Waveform


@pytest.mark.parametrize(
    ("format_name", "data", "outcome"),
    [
        ("wv", b"", "WvParseError"),
        ("iqtar", b"", "WaveformFileError"),
        ("npz", b"", "WaveformFileError"),
        ("iqw", b"", "loads"),
        ("iqw", bytes(range(9)), "WaveformFileError"),
        ("iqw", bytes(range(16)), "loads"),
    ],
)
def test_unreadable_files_raise_the_documented_errors(format_name, data, outcome):
    if outcome == "loads":
        RsWaveform.load(io.BytesIO(data), format=format_name)
        return
    with pytest.raises(RsWaveform.RsWaveformError) as raised:
        RsWaveform.load(io.BytesIO(data), format=format_name)
    assert type(raised.value).__name__ == outcome
    assert isinstance(raised.value, ValueError)


def test_an_iqtar_save_needs_tell_and_not_seek():
    class Writer:
        def __init__(self):
            self.size = 0

        def write(self, data):
            self.size += len(data)
            return len(data)

        def flush(self):
            pass

        def seekable(self):
            return False

        def tell(self):
            return self.size

        def seek(self, *args):
            raise io.UnsupportedOperation("seek")

    class WriteOnly:
        def write(self, data):
            return len(data)

    w = Waveform(np.ones(4, dtype=np.complex64), 1e6)
    writer = Writer()

    RsWaveform.save(w, typing.cast("typing.Any", writer), format="iqtar")
    assert writer.size > 0
    with pytest.raises(AttributeError):
        RsWaveform.save(w, typing.cast("typing.Any", WriteOnly()), format="iqtar")
