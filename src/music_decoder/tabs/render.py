"""Pure (non-Streamlit) tab rendering: ASCII tablature.

Moved from ``music_decoder.ui.components.tablature`` in the v2 refactor.
Both ``num_strings`` (v2) and ``n_strings`` (legacy) are accepted as keyword
arguments for backward compatibility.
"""

from __future__ import annotations

from collections.abc import Iterable

from music_decoder.types import TabbedNote

_STRING_LABELS = ("E", "A", "D", "G", "B", "e")  # standard EADGBE labels


def render_ascii_tab(
    notes: Iterable[TabbedNote],
    *,
    num_strings: int | None = None,
    n_strings: int | None = None,
    columns: int = 64,
) -> str:
    """Render a single-bar ASCII tab. Notes are placed in time-sorted order.

    Either ``num_strings`` (preferred, v2) or ``n_strings`` (legacy) may be
    passed; defaults to 6.
    """
    if num_strings is None and n_strings is None:
        n: int = 6
    elif num_strings is not None and n_strings is not None and num_strings != n_strings:
        raise TypeError("pass either num_strings or n_strings, not both with different values")
    else:
        n = num_strings if num_strings is not None else (n_strings or 6)

    sorted_notes = sorted(notes, key=lambda t: t.note.start_s)
    if not sorted_notes:
        return "\n".join(f"{_STRING_LABELS[i]}|{'-' * columns}|" for i in range(5, -1, -1))
    end_time = max(t.note.end_s for t in sorted_notes)
    rows: list[list[str]] = [["-"] * columns for _ in range(n)]
    for t in sorted_notes:
        col = int((t.note.start_s / end_time) * (columns - 4))
        fret = str(t.position.fret)
        for i, ch in enumerate(fret):
            if col + i < columns:
                rows[t.position.string][col + i] = ch
    out_rows = []
    for s_idx in range(n - 1, -1, -1):
        label = _STRING_LABELS[s_idx] if s_idx < len(_STRING_LABELS) else "?"
        out_rows.append(f"{label}|{''.join(rows[s_idx])}|")
    return "\n".join(out_rows)
