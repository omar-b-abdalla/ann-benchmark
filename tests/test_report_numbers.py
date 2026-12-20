"""Report numbers: macro names, formatting, docs parsing and the stray-digit check."""

import pytest

from annbench.report_numbers import (
    find_number,
    macro_name,
    numbers_tex,
    spelled,
    stray_digits,
    tex_float,
    tex_int,
)


def test_macro_name_is_camel_case_letters_only() -> None:
    assert macro_name("num", "sift", "million", "qps") == "numSiftMillionQps"
    with pytest.raises(ValueError):
        macro_name("num", "sift1m")  # digits are not allowed in TeX macro names
    with pytest.raises(ValueError):
        macro_name("value", "qps")
    with pytest.raises(ValueError):
        macro_name("num")


def test_numbers_are_formatted_for_latex() -> None:
    assert tex_int(7452) == "7{,}452"
    assert tex_int(64) == "64"
    assert tex_float(1234.5678, 1) == "1{,}234.6"
    assert tex_float(0.9218, 4) == "0.9218"


def test_numbers_tex_defines_each_macro_once_sorted() -> None:
    text = numbers_tex({"numB": "2", "numA": "1"})
    lines = text.splitlines()
    assert lines[0].startswith("%")
    assert lines[1:] == ["\\newcommand{\\numA}{1}", "\\newcommand{\\numB}{2}"]


def test_find_number_fails_loudly() -> None:
    assert find_number("raw index.search     1.55 us", r"search\s+([\d.]+) us", "p2") == "1.55"
    with pytest.raises(ValueError, match="p2"):
        find_number("format changed", r"search\s+([\d.]+) us", "p2")


def test_stray_digits_flags_typed_numbers_only() -> None:
    tex = "\n".join([
        r"HNSW reaches \numHnswQps{} QPS.",  # macro: fine
        r"As Figure~2 shows, on SIFT1M with $k=10$ the top-10 lists \cite{ref1} agree.",
        r"\paragraph{Q3. Partitioning.} See \ref{fig:nlist2}.",
        r"\includegraphics[width=0.5\textwidth]{generated/fig_1m.pdf}",
        r"% a comment with 42 in it",
        r"\renewcommand{\topfraction}{0.9}\setcounter{dbltopnumber}{3}",  # layout settings
        r"IVF-Flat reaches 7,452 QPS.",  # typed by hand: flagged
        r"Discount 50\% off.",  # flagged: the digits are not in a comment
        r"as recorded in the decision log (D29).",  # flagged: no decision labels in the report
    ])
    assert [number for number, _ in stray_digits(tex)] == [7, 8, 9]


def test_spelled() -> None:
    assert spelled(3) == "three"
    assert spelled(5) == "five"
    with pytest.raises(ValueError):
        spelled(11)
