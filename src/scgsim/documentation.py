"""Links from SCGSim's messages to the published documentation of the version that raised them.

The documentation site (``scripts/build_docs_site.py``) publishes the latest release at ``v<version>/``,
built from ``main``, and the preview at ``preview/``, built from ``develop``.  A message built here points at
the root of the version the user runs.  Once a later release replaces that version on the site, or before
the version is released, the site sends a link into its root to the same page of the latest release.

The root is looked up when a link is made, never on import: a link is an aid inside a message, so a version
the site cannot publish only leaves the link out, and the message itself is raised as it is.
"""

from __future__ import annotations

import re
from importlib.metadata import PackageNotFoundError, version

SITE_URL = "https://ncuphy-ltlab.github.io/scgsim/"
# A release, the one version form the site publishes; ``build_docs_site.release_slug`` refuses any other.
_RELEASE = re.compile(r"\d+\.\d+\.\d+")


def documentation_root(package_version: str) -> str | None:
    """The published root of ``package_version``'s documentation, ending in ``/``; ``None`` if the site has none."""
    if _RELEASE.fullmatch(package_version) is None:
        return None
    return f"{SITE_URL}v{package_version}/"


def page_url(page: str, anchor: str) -> str | None:
    """The URL of section ``anchor`` of the English page ``page`` (a ``.qmd`` path without its suffix).

    ``None`` when the running SCGSim has no published documentation root: its version is one the site does not
    publish, or it runs from a source tree with no installed metadata.
    """
    try:
        root = documentation_root(version("scgsim"))
    except PackageNotFoundError:
        return None
    return None if root is None else f"{root}{page}.html#{anchor}"


def see_also(page: str, anchor: str) -> str:
    """The closing sentence `` See <URL>`` of a message, or nothing when there is no published page to link.

    No full stop follows the URL, so that a terminal or a copy does not take it into the link.
    """
    url = page_url(page, anchor)
    return "" if url is None else f" See {url}"
