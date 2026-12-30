"""Plain-Python renderers for the chord-progression UI tab.

Pure functions; no Streamlit imports here. The Streamlit page in
ui/pages/03_Results.py composes these and feeds them to st.code / st.markdown.
"""

from __future__ import annotations

from collections.abc import Iterable

from music_decoder.chords.templates import chord_label
from music_decoder.types import ChordSegment


def render_chord_progression_text(segments: list[ChordSegment]) -> str:
    if not segments:
        return ""
    parts = []
    for seg in segments:
        parts.append(f"{chord_label(seg.root, seg.quality)} ({seg.start_s:.1f}s)")
    return " | ".join(parts)


def render_chord_timeline(segments: Iterable[ChordSegment]) -> None:
    """Render a chord progression timeline into the active Streamlit context.

    Thin Streamlit-aware adapter over :func:`render_chord_progression_text`.
    Streamlit is imported lazily so this module still imports cleanly outside
    a running Streamlit server (e.g. during pytest collection).
    """
    import streamlit as st  # local import keeps module-level import side-effect-free

    seg_list = list(segments)
    text = render_chord_progression_text(seg_list)
    if not text:
        st.info("No chords detected.")
        return
    st.code(text)
