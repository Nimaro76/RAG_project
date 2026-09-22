"""STEP 1 of RAG: turn long documents into small, searchable pieces.

Why chunk at all?

1. An embedding is one fixed-size vector per piece of text. If you embed a
   whole 5000-word page into one vector, the vector is an average of every
   topic on that page, and it matches nothing well. Small pieces give sharp
   vectors.
2. The chunks you retrieve get pasted into the LLM prompt, and the prompt has
   a size limit. Small pieces let you fit several relevant ones.

The trade-off: chunks that are too small lose the context needed to make sense
("it must be set to 10" - what must?). So we do two things to keep context:

* Overlap: neighbouring chunks share some words, so a fact that sits on a
  boundary survives in at least one chunk.
* Heading prefix: each chunk carries the heading it came from, so the text the
  LLM sees says which section it belongs to.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field


@dataclass
class Chunk:
    """One retrievable piece of text, plus where it came from."""

    text: str
    source: str  # file path or URL, used for citations
    heading: str = ""  # nearest section heading above this text
    chunk_index: int = 0  # position of this chunk inside its document
    metadata: dict = field(default_factory=dict)

    @property
    def id(self) -> str:
        return f"{self.source}#{self.chunk_index}"

    def as_context(self) -> str:
        """How this chunk is shown to the LLM (heading included for context)."""
        if self.heading:
            return f"[{self.source} -> {self.heading}]\n{self.text}"
        return f"[{self.source}]\n{self.text}"


# A section starts at a Markdown heading (## Foo) or an reStructuredText
# heading (a line of text followed by a line of ===== or ----- of similar
# length). ROS 2 docs are .rst, so we handle both.
_MD_HEADING = re.compile(r"^(#{1,6})\s+(.*)$")
_RST_UNDERLINE = re.compile(r"^([=\-~^\"'`*+#]){3,}\s*$")


def split_into_sections(text: str) -> list[tuple[str, str]]:
    """Split a document into (heading, body) pairs.

    Splitting on headings first (instead of blindly every N words) keeps each
    chunk inside a single topic, which measurably improves retrieval.
    """
    lines = text.splitlines()
    sections: list[tuple[str, list[str]]] = [("", [])]

    i = 0
    while i < len(lines):
        line = lines[i]
        next_line = lines[i + 1] if i + 1 < len(lines) else ""

        md = _MD_HEADING.match(line)
        is_rst_heading = (
            line.strip()
            and _RST_UNDERLINE.match(next_line)
            and len(next_line.strip()) >= len(line.strip()) - 2
        )

        if md:
            sections.append((md.group(2).strip(), []))
            i += 1
            continue
        if is_rst_heading:
            sections.append((line.strip(), []))
            i += 2  # skip the underline row too
            continue

        sections[-1][1].append(line)
        i += 1

    return [(h, "\n".join(body).strip()) for h, body in sections if "".join(body).strip()]


def _clean(text: str) -> str:
    """Drop directive noise and collapse blank lines."""
    # Sphinx/rst directives such as ".. toctree::" carry no answer content.
    text = re.sub(r"^\.\.\s+\w+::.*$", "", text, flags=re.MULTILINE)
    text = re.sub(r"^\s*:\w+:.*$", "", text, flags=re.MULTILINE)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def is_navigation_noise(text: str, threshold: float = 0.50) -> bool:
    """True for table-of-contents chunks that list page paths instead of prose.

    Documentation sites are full of index pages whose body is a list of links
    like "Build/About-Cross-Compilation Build/The-Keystore ...". They answer
    nothing, but they are keyword magnets: a page listing thirty build-related
    filenames scores well for any build question and can outrank the page that
    actually holds the answer.

    This filter is OFF by default, because measuring it did not support the
    idea. See the "a negative result" section of the README:

      * first attempt, counting hyphenated words as path-like at a 0.30
        threshold: 18 chunks dropped, MRR 0.542 -> 0.514. Real prose in this
        corpus cites filenames like "Creating-Your-First-ROS2-Package", so the
        filter was eating answers.
      * tightened to require a literal "/" in half the words: 5 chunks
        dropped, MRR 0.542 -> 0.528. Still worse.

    So the navigation pages are visibly annoying in manual testing but do not
    cost measurable accuracy on the gold set, and every version of the filter
    removed more signal than noise. The code stays, off, with the numbers
    written down - that is more useful than a plausible-sounding cleaning step
    nobody checked.

    Enable with FILTER_NAVIGATION=1 to re-measure on your own corpus, where the
    answer may well be different.
    """
    words = text.split()
    if len(words) < 10:
        return False
    pathlike = sum(1 for w in words if "/" in w)
    return pathlike / len(words) >= threshold


def chunk_text(
    text: str,
    source: str,
    chunk_size: int = 200,
    chunk_overlap: int = 40,
    filter_navigation: bool = False,
) -> list[Chunk]:
    """Turn one document into a list of Chunks.

    chunk_size and chunk_overlap are counted in words. Words are a rough stand-in
    for tokens (1 word is about 1.3 tokens for English prose); using words keeps
    this file dependency-free and easy to reason about.
    """
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    chunks: list[Chunk] = []
    index = 0

    for heading, body in split_into_sections(_clean(text)):
        words = body.split()
        if not words:
            continue

        # The window slides forward by (chunk_size - chunk_overlap) each time,
        # so consecutive chunks share `chunk_overlap` words.
        step = chunk_size - chunk_overlap
        for start in range(0, len(words), step):
            window = words[start : start + chunk_size]
            if len(window) < 20 and chunks:
                # A tiny tail at the end of a section is usually a fragment;
                # it is more useful appended to the previous chunk.
                break

            window_text = " ".join(window)
            if filter_navigation and is_navigation_noise(window_text):
                continue

            chunks.append(
                Chunk(
                    text=window_text,
                    source=source,
                    heading=heading,
                    chunk_index=index,
                )
            )
            index += 1
            if start + chunk_size >= len(words):
                break

    return chunks


def chunk_documents(
    documents: Iterable[tuple[str, str]],
    chunk_size: int = 200,
    chunk_overlap: int = 40,
    filter_navigation: bool = False,
) -> list[Chunk]:
    """Chunk many (source, text) pairs at once."""
    out: list[Chunk] = []
    for source, text in documents:
        out.extend(
            chunk_text(text, source, chunk_size, chunk_overlap, filter_navigation)
        )
    return out
