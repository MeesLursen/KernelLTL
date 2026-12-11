"""What the invalid outputs look like, read off their strings.

An invalid output does not parse, so nothing here goes through the formula classes. The
numbers back the short qualitative description that the thesis gives of these outputs.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

TOKEN = re.compile(r"[()]|[^\s()]+")
BINARY = frozenset({"AND", "OR", "->", "U"})
DEEP = 4                      # brackets around a proposition in the innermost levels of a depth-5 formula
LONG = 80                     # tokens; the length beyond which most outputs are invalid


def tokens(string: str) -> list[str]:
    """The decoder's tokens of a formula string, without the special ones."""
    return TOKEN.findall(string)


def describe(string: str) -> dict:
    """Length, size, bracket balance and nesting of one output."""
    level, nesting = 0, []
    toks = tokens(string)
    for tok in toks:
        level += (tok == "(") - (tok == ")")
        if tok.startswith("p_"):
            nesting.append(level)
    return {"binary_operators": sum(tok in BINARY for tok in toks),
            "unclosed_brackets": level,
            "share_of_propositions_nested_deep": float(np.mean([x >= DEEP for x in nesting])) if nesting else np.nan}


def compound_pieces(formula: str) -> set[str]:
    """The proper subformulae that contain at least two propositions, as strings."""
    starts, pieces = [], set()
    for i, char in enumerate(formula):
        if char == "(":
            starts.append(i)
        elif char == ")":
            piece = formula[starts.pop():i + 1]
            if piece != formula and piece.count("p_") >= 2:
                pieces.add(piece)
    return pieces


def echoes(targets: pd.Series, outputs: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Per output: does it contain a compound piece of its own target, word for word (0/1), and
    the share of the other targets given here of which it does. NaN without other targets."""
    pieces = [compound_pieces(t) for t in targets]
    hit = np.array([[any(p in out for p in ps) for ps in pieces] for out in outputs], dtype=np.float64)
    own, n = np.diag(hit).copy(), len(hit)
    return own, (hit.sum(axis=1) - own) / (n - 1) if n > 1 else np.full(n, np.nan)
