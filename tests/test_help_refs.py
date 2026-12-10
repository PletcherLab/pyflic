"""Validation for the in-app help topic set.

Topic ids and anchors are plain strings at every call site, so nothing but a
test stops a renamed heading from silently sending a help button to the top of
the wrong page.  These checks resolve every reference — in the table of
contents, in the guides, in the topics' own cross-links, and in the GUI source
— against the content files on disk.

Deliberately Qt-free: ``pyflic.help`` (pyFLIC's manual, read by pyLabKit's
``labkit.help``) imports no Qt, so this runs headless and fast.  How pages are
read (a missing page, a path outside the folder, slugs, the cache) is the
library's, tested there (``../pyLabKit/tests/test_help_pages.py``).
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from labkit.help import parse_ref

from pyflic.help import GUIDES, MANUAL, TOC

#: pyFLIC's pages, as the reader reads them.
PAGES = MANUAL.pages


def all_topic_ids() -> list[str]:
    """Every topic in the table of contents, in reading order."""
    return MANUAL.contents.topic_ids()

# GUI modules that may reference help topics.
_GUI_ROOT = Path(__file__).resolve().parent.parent / "pyflic"

# HelpButton("ref"), install_help_shortcut(x, "ref"), open_help("ref"), and
# every GUI helper with "help" in its name that takes the ref first among its
# strings: _add_help(card, "ref", ...), _add_row_help(row, "ref", ...),
# _with_help(widget, "ref", ...), _help_button("ref", ...).
_CALL_SITE_RE = re.compile(
    r"""(?:HelpButton|\w*help\w*)\(
        [^)"']*                       # leading args (widget, self, …)
        ["'](?P<ref>[a-z0-9\-]+(?:\#[^"']+)?)["']
    """,
    re.VERBOSE,
)

# Any string literal shaped like "topic-id#anchor", wherever it sits: in a
# call, in a map of tab labels to refs, as a default.  Nothing else in the
# GUI source has that shape.
_ANCHORED_LITERAL_RE = re.compile(
    r"""["'](?P<ref>[a-z][a-z0-9\-]*\#[A-Za-z0-9_\-]+)["']""")

#: Parameter keys that GUI controls turn into ``reference-parameters#<key>``
#: at runtime.  Sourced from the widgets themselves so the test tracks the
#: code rather than a copy of it.
def _gui_parameter_keys() -> dict[str, list[str]]:
    from pyflic.base.config_editor import _PARAM_ORDER
    from pyflic.base.qc_viewer import ParamsTab

    return {
        "config_editor._PARAM_ORDER": list(_PARAM_ORDER),
        "qc_viewer.ParamsTab._PARAM_FIELDS": [f[0] for f in ParamsTab._PARAM_FIELDS],
    }

# Markdown links to a sibling topic: [text](topic-id.md#anchor)
_MD_LINK_RE = re.compile(r"\]\(\s*(?P<target>[A-Za-z0-9\-_]+\.md)(?:\#(?P<anchor>[^)\s]+))?\s*\)")

# Same-page anchor links: [text](#anchor)
_MD_SELF_LINK_RE = re.compile(r"\]\(\s*\#(?P<anchor>[^)\s]+)\s*\)")


def _iter_gui_sources():
    for path in sorted(_GUI_ROOT.rglob("*.py")):
        if "help" in path.parts and path.parent.name == "help":
            continue          # the help package's own docstring examples
        yield path


# ---------------------------------------------------------------------------
# The topic set itself
# ---------------------------------------------------------------------------

def test_every_topic_file_is_in_the_toc():
    on_disk = set(PAGES.available())
    in_toc = all_topic_ids()
    assert len(in_toc) == len(set(in_toc)), "a topic appears twice in the TOC"
    orphans = on_disk - set(in_toc)
    assert not orphans, f"topic files missing from the TOC: {sorted(orphans)}"


def test_every_toc_entry_exists_on_disk():
    missing = [tid for tid in all_topic_ids() if PAGES.load(tid) is None]
    assert not missing, f"TOC lists topics with no content file: {missing}"


def test_every_topic_has_a_title():
    for topic_id in all_topic_ids():
        topic = PAGES.load(topic_id)
        assert topic is not None
        levels = [h.level for h in topic.headings]
        assert levels.count(1) == 1, (
            f"{topic_id}: expected exactly one level-1 heading, found {levels.count(1)}"
        )
        assert levels[0] == 1, f"{topic_id}: first heading must be the level-1 title"


def test_guides_reference_real_topics():
    for guide in GUIDES:
        assert guide.topic_ids, f"guide {guide.id!r} is empty"
        for topic_id in guide.topic_ids:
            assert PAGES.load(topic_id) is not None, (
                f"guide {guide.id!r} references missing topic {topic_id!r}"
            )


def test_guide_ids_are_unique():
    ids = [g.id for g in GUIDES]
    assert len(ids) == len(set(ids))


def test_section_titles_are_unique():
    titles = [s.title for s in TOC]
    assert len(titles) == len(set(titles))


# ---------------------------------------------------------------------------
# Cross-links inside the content
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("topic_id", all_topic_ids())
def test_internal_links_resolve(topic_id):
    """Every [text](other-topic.md#anchor) points at a real topic and heading."""
    topic = PAGES.load(topic_id)
    assert topic is not None
    problems: list[str] = []

    for m in _MD_LINK_RE.finditer(topic.source):
        target_id = m.group("target")[:-3]      # strip .md
        target = PAGES.load(target_id)
        if target is None:
            problems.append(f"link to unknown topic {target_id!r}")
            continue
        anchor = m.group("anchor")
        if anchor and not target.has_anchor(anchor):
            problems.append(f"link to {target_id}#{anchor} — no such heading")

    for m in _MD_SELF_LINK_RE.finditer(topic.source):
        anchor = m.group("anchor")
        if not topic.has_anchor(anchor):
            problems.append(f"same-page link #{anchor} — no such heading")

    assert not problems, f"{topic_id}:\n  " + "\n  ".join(problems)


def test_anchor_slugs_are_unique_within_a_topic():
    for topic_id in all_topic_ids():
        topic = PAGES.load(topic_id)
        assert topic is not None
        slugs = [h.slug for h in topic.headings]
        dupes = {s for s in slugs if slugs.count(s) > 1}
        assert not dupes, f"{topic_id}: duplicate heading slugs {sorted(dupes)}"


# ---------------------------------------------------------------------------
# References from the GUI
# ---------------------------------------------------------------------------

def test_gui_help_references_resolve():
    """Every topic id and anchor named in GUI code exists."""
    problems: list[str] = []
    seen = 0

    for path in _iter_gui_sources():
        source = path.read_text(encoding="utf-8")
        for m in _CALL_SITE_RE.finditer(source):
            ref = m.group("ref")
            if "{" in ref:
                # An f-string builds this ref at runtime; the key lists behind
                # them are checked by the dedicated tests below instead.
                continue
            seen += 1
            topic_id, anchor = parse_ref(ref)
            topic = PAGES.load(topic_id)
            rel = path.relative_to(_GUI_ROOT.parent)
            if topic is None:
                problems.append(f"{rel}: unknown topic {topic_id!r}")
                continue
            if anchor and not topic.has_anchor(anchor):
                problems.append(f"{rel}: {topic_id}#{anchor} — no such heading")

    assert not problems, "dangling help references:\n  " + "\n  ".join(problems)
    assert seen > 0, "found no help call sites — has the regex drifted from the code?"


def test_every_anchored_reference_literal_resolves():
    """Every ``"topic#anchor"`` string in the GUI source resolves.

    The call-site scan sees a reference only where it is passed straight to a
    help call.  The QC Viewer's per-tab maps, the Script Editor's per-pane
    map and the corner buttons' defaults hold theirs in dicts and arguments
    it cannot see; this catches every one that names an anchor.
    """
    problems: list[str] = []
    seen = 0
    for path in _iter_gui_sources():
        for m in _ANCHORED_LITERAL_RE.finditer(path.read_text(encoding="utf-8")):
            seen += 1
            topic_id, anchor = parse_ref(m.group("ref"))
            topic = PAGES.load(topic_id)
            rel = path.relative_to(_GUI_ROOT.parent)
            if topic is None:
                problems.append(f"{rel}: unknown topic {topic_id!r} in {m.group('ref')!r}")
            elif not topic.has_anchor(anchor):
                problems.append(f"{rel}: {topic_id}#{anchor} — no such heading")
    assert not problems, "dangling help references:\n  " + "\n  ".join(problems)
    assert seen > 50, "found few anchored references — has the pattern drifted?"


def test_hub_tile_help_map_resolves():
    """Every value in the hub's tile → topic map must resolve.

    These never appear as a literal inside a ``HelpButton(...)`` call, so the
    source scan above cannot see them.
    """
    pytest.importorskip("PyQt6")
    from pyflic.base.hub import AnalysisHubWindow

    mapping = AnalysisHubWindow._TILE_HELP
    assert mapping, "_TILE_HELP is empty — has it moved?"
    extra = {**AnalysisHubWindow._CARD_HELP, **AnalysisHubWindow._GROUP_HELP}
    assert extra, "_CARD_HELP / _GROUP_HELP are empty — have they moved?"

    problems: list[str] = []
    for card_key, ref in [*mapping.items(), *extra.items()]:
        topic_id, anchor = parse_ref(ref)
        topic = PAGES.load(topic_id)
        if topic is None:
            problems.append(f"card {card_key!r}: unknown topic {topic_id!r}")
        elif anchor and not topic.has_anchor(anchor):
            problems.append(f"card {card_key!r}: {topic_id}#{anchor} — no such heading")

    assert not problems, "dangling tile help refs:\n  " + "\n  ".join(problems)


def test_assigned_help_refs_resolve():
    """``self._help_ref = "..."`` assignments must resolve too.

    The QC viewer retargets its help button per tab this way rather than
    through a call site.
    """
    pattern = re.compile(r"_help_ref\s*=\s*[\"'](?P<ref>[a-z0-9\-]+(?:\#[^\"']+)?)[\"']")
    problems: list[str] = []
    seen = 0

    for path in _iter_gui_sources():
        for m in pattern.finditer(path.read_text(encoding="utf-8")):
            seen += 1
            topic_id, anchor = parse_ref(m.group("ref"))
            topic = PAGES.load(topic_id)
            rel = path.relative_to(_GUI_ROOT.parent)
            if topic is None:
                problems.append(f"{rel}: unknown topic {topic_id!r}")
            elif anchor and not topic.has_anchor(anchor):
                problems.append(f"{rel}: {topic_id}#{anchor} — no such heading")

    assert not problems, "dangling assigned help refs:\n  " + "\n  ".join(problems)
    assert seen > 0, "found no _help_ref assignments — has the QC viewer changed?"


def test_every_gui_parameter_has_a_reference_heading():
    """Each parameter control's ``?`` must land on a real heading.

    These refs are built at runtime from the widgets' key lists, so the static
    scan above cannot see them.  Checking the lists directly is stronger: it
    fails if a parameter is added to a form without being documented.
    """
    pytest.importorskip("PyQt6")
    reference = PAGES.load("reference-parameters")
    assert reference is not None

    problems: list[str] = []
    for source, keys in _gui_parameter_keys().items():
        assert keys, f"{source} is empty — has it moved?"
        for key in keys:
            if not reference.has_anchor(key):
                problems.append(f"{source}: no '## {key}' in reference-parameters.md")

    assert not problems, "undocumented parameters:\n  " + "\n  ".join(problems)


# ---------------------------------------------------------------------------
# Searching pyFLIC's manual
# ---------------------------------------------------------------------------

def test_search_finds_a_known_term():
    hits = PAGES.search("link gap")
    assert hits, "expected search to find the link gap"
    assert any(h.topic_id in ("concepts-licks-events", "reference-parameters") for h in hits)


def test_search_prefers_whole_word_matches():
    """A search for "pi" must not be dominated by "python-api"."""
    hits = PAGES.search("pi")
    assert hits
    top = [h.topic_id for h in hits[:4]]
    assert "python-api" not in top[:1], (
        f"mid-word match ranked first: {top}"
    )


def test_search_does_not_let_one_topic_dominate():
    for query in ("feeding", "licks", "chamber"):
        hits = PAGES.search(query)
        if not hits:
            continue
        counts: dict[str, int] = {}
        for hit in hits:
            counts[hit.topic_id] = counts.get(hit.topic_id, 0) + 1
        worst = max(counts.values())
        assert worst <= 3, (
            f"query {query!r}: one topic contributed {worst} hits"
        )
        assert len(counts) > 1, f"query {query!r} returned only one topic"
