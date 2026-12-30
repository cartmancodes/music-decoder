"""Renderers for the chord progression in the app's Analyze tab.

:func:`render_chord_progression_text` is a pure function.
:func:`render_chord_timeline`, which the Analyze tab of
:mod:`music_decoder.ui.streamlit_app` calls, shows that text with ``st.code``
and imports Streamlit only when it runs.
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
