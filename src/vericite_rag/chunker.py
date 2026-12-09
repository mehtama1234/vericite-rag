"""Heading-aware semantic/sliding-window chunker with exact character-offset provenance."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

from vericite_rag.models import Chunk

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9`\"'(\[])")


def compute_sha256(text: str) -> str:
    """Return the lowercase hex SHA-256 digest of UTF-8 encoded text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class _SectionSpan:
    section: str
    start_char: int
    end_char: int


class HeadingChunker:
    """Splits markdown documents along heading hierarchy with exact character offsets.

    Guarantee: for every emitted Chunk `c` produced from source string `content`,
    `content[c.start_char:c.end_char] == c.text` and
    `c.sha256 == compute_sha256(c.text)`.
    """

    def __init__(self, max_chars: int = 800, overlap_chars: int = 120) -> None:
        if max_chars < 120:
            raise ValueError("max_chars must be >= 120")
        if overlap_chars < 0 or overlap_chars >= max_chars:
            raise ValueError("overlap_chars must satisfy 0 <= overlap_chars < max_chars")
        self.max_chars = max_chars
        self.overlap_chars = overlap_chars

    def extract_title(self, content: str, fallback: str) -> str:
        """Extract the first H1 heading if present, otherwise return fallback."""
        for line in content.splitlines():
            match = _HEADING_RE.match(line)
            if match and len(match.group(1)) == 1:
                return match.group(2).strip()
        return fallback

    def _parse_sections(self, content: str, default_section: str) -> list[_SectionSpan]:
        """Partition document into contiguous character ranges per markdown heading."""
        lines = content.splitlines(keepends=True)
        heading_stack: list[tuple[int, str]] = []
        sections: list[_SectionSpan] = []

        cursor = 0
        current_start: int | None = None
        current_section = default_section

        for line in lines:
            line_len = len(line)
            stripped = line.rstrip("\r\n")
            match = _HEADING_RE.match(stripped)
            if match:
                if current_start is not None and cursor > current_start:
                    sections.append(_SectionSpan(current_section, current_start, cursor))
                level = len(match.group(1))
                heading_text = match.group(2).strip()
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, heading_text))
                current_section = " > ".join(h for _, h in heading_stack)
                current_start = cursor
            else:
                if current_start is None and stripped.strip():
                    current_start = cursor
            cursor += line_len

        if current_start is not None and cursor > current_start:
            sections.append(_SectionSpan(current_section, current_start, cursor))

        if not sections and content.strip():
            sections.append(_SectionSpan(default_section, 0, len(content)))

        return sections

    def _trim_span(self, content: str, start: int, end: int) -> tuple[int, int]:
        """Trim leading and trailing whitespace while keeping exact offsets."""
        while start < end and content[start].isspace():
            start += 1
        while end > start and content[end - 1].isspace():
            end -= 1
        return start, end

    def _split_section_windows(
        self, content: str, sec_start: int, sec_end: int
    ) -> list[tuple[int, int]]:
        """Split a section range into semantic windows bounded by max_chars with overlap."""
        s, e = self._trim_span(content, sec_start, sec_end)
        if s >= e:
            return []
        if e - s <= self.max_chars:
            return [(s, e)]

        # Collect candidate split offsets (paragraph breaks first, then sentence boundaries)
        sub = content[s:e]
        para_breaks = [s + m.start() for m in re.finditer(r"\n\s*\n", sub)]
        sent_breaks = [s + m.start() for m in _SENTENCE_BOUNDARY_RE.finditer(sub)]
        candidates = sorted(set(para_breaks + sent_breaks + [e]))

        windows: list[tuple[int, int]] = []
        win_start = s
        while win_start < e:
            target_end = min(win_start + self.max_chars, e)
            if target_end >= e:
                ws, we = self._trim_span(content, win_start, e)
                if ws < we:
                    windows.append((ws, we))
                break

            # Choose the furthest natural boundary <= target_end that makes progress
            best_split = None
            for cand in candidates:
                if win_start + (self.max_chars // 3) <= cand <= target_end:
                    best_split = cand
            if best_split is None:
                # Fall back to last whitespace before target_end
                space_idx = content.rfind(" ", win_start + (self.max_chars // 3), target_end)
                best_split = space_idx if space_idx != -1 else target_end

            ws, we = self._trim_span(content, win_start, best_split)
            if ws < we:
                windows.append((ws, we))

            if best_split >= e:
                break

            next_start = max(ws + 1, we - self.overlap_chars)
            # Snap next_start forward to a word boundary so we don't slice mid-word
            if next_start < e and not content[next_start - 1].isspace():
                ws_pos = content.find(" ", next_start, min(next_start + 40, e))
                if ws_pos != -1:
                    next_start = ws_pos + 1
            if next_start <= win_start:
                next_start = best_split
            win_start = next_start

        return windows

    def chunk_document(
        self,
        doc_id: str,
        content: str,
        title: str | None = None,
    ) -> list[Chunk]:
        """Chunk a document into heading-aware spans with exact character offsets."""
        resolved_title = title or self.extract_title(content, fallback=doc_id)
        sections = self._parse_sections(content, default_section=resolved_title)

        chunks: list[Chunk] = []
        seq = 0
        for sec in sections:
            windows = self._split_section_windows(content, sec.start_char, sec.end_char)
            for start_char, end_char in windows:
                chunk_text = content[start_char:end_char]
                # Skip standalone heading-only fragments with no body content
                lines = [ln.strip() for ln in chunk_text.splitlines() if ln.strip()]
                if len(lines) == 1 and _HEADING_RE.match(lines[0]):
                    continue
                digest = compute_sha256(chunk_text)
                chunk_id = f"{doc_id}::c{seq:03d}::{digest[:8]}"
                chunks.append(
                    Chunk(
                        chunk_id=chunk_id,
                        doc_id=doc_id,
                        title=resolved_title,
                        section=sec.section,
                        start_char=start_char,
                        end_char=end_char,
                        sha256=digest,
                        text=chunk_text,
                    )
                )
                seq += 1

        # Fallback if a short document had only a single heading line
        if not chunks and content.strip():
            s, e = self._trim_span(content, 0, len(content))
            chunk_text = content[s:e]
            digest = compute_sha256(chunk_text)
            chunks.append(
                Chunk(
                    chunk_id=f"{doc_id}::c000::{digest[:8]}",
                    doc_id=doc_id,
                    title=resolved_title,
                    section=resolved_title,
                    start_char=s,
                    end_char=e,
                    sha256=digest,
                    text=chunk_text,
                )
            )

        return chunks
