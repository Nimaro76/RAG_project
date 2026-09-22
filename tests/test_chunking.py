from app.chunking import chunk_text, split_into_sections

MARKDOWN = """# Title

Intro paragraph about the system.

## First section

""" + " ".join(f"word{i}" for i in range(300)) + """

## Second section

Short body that still has enough words in it to survive the minimum length
filter applied to trailing fragments of a section, so it becomes its own chunk
in the output list of chunks produced by the chunker.
"""


def test_splits_on_markdown_headings():
    sections = split_into_sections(MARKDOWN)
    headings = [h for h, _ in sections]
    assert "First section" in headings
    assert "Second section" in headings


def test_splits_on_rst_headings():
    rst = "Discovery\n=========\n\nNodes advertise their presence.\n"
    sections = split_into_sections(rst)
    assert sections[0][0] == "Discovery"
    assert "advertise" in sections[0][1]
    # The ===== underline must not leak into the body text.
    assert "=====" not in sections[0][1]


def test_chunks_respect_size_limit():
    chunks = chunk_text(MARKDOWN, source="doc.md", chunk_size=100, chunk_overlap=20)
    assert chunks
    assert all(len(c.text.split()) <= 100 for c in chunks)


def test_consecutive_chunks_overlap():
    """The last N words of one chunk must reappear at the start of the next."""
    chunks = chunk_text(MARKDOWN, source="doc.md", chunk_size=100, chunk_overlap=20)
    same_section = [c for c in chunks if c.heading == "First section"]
    assert len(same_section) >= 2

    first_words = same_section[0].text.split()
    second_words = same_section[1].text.split()
    assert first_words[-20:] == second_words[:20]


def test_chunk_carries_source_and_heading():
    chunks = chunk_text(MARKDOWN, source="doc.md", chunk_size=100, chunk_overlap=20)
    chunk = chunks[0]
    assert chunk.source == "doc.md"
    assert chunk.id.startswith("doc.md#")
    assert chunk.source in chunk.as_context()


def test_overlap_must_be_smaller_than_size():
    import pytest

    with pytest.raises(ValueError):
        chunk_text("hello world", source="x", chunk_size=10, chunk_overlap=10)


def test_navigation_filter_is_off_by_default():
    """The filter measured worse on the gold set, so it must not run unasked."""
    toc = "# Builds\n\n" + " ".join(f"Build/Page-Number-{i}" for i in range(60))
    assert chunk_text(toc, source="index.rst") != []


def test_navigation_filter_drops_path_dumps_when_enabled():
    from app.chunking import is_navigation_noise

    toc = " ".join(f"Build/Page-Number-{i}" for i in range(60))
    assert is_navigation_noise(toc)
    assert chunk_text("# Builds\n\n" + toc, source="i.rst", filter_navigation=True) == []


def test_navigation_filter_keeps_prose_that_mentions_paths():
    prose = (
        "To build a single package run colcon build with the packages select "
        "flag, then source the install/setup.bash file so the package is on "
        "your environment path and can be found by other tools in the workspace."
    )
    from app.chunking import is_navigation_noise

    assert not is_navigation_noise(prose)
