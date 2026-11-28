"""Sphinx documentation for the installed BurnMan C++ Python interface."""

import os
from pathlib import Path
import re

project = "BurnMan C++"
author = "The BurnMan Team"
copyright = "2026, The BurnMan Team"
root = Path(__file__).resolve().parents[1]
release = re.search(
    r'^version = "([^"]+)"', (root / "pyproject.toml").read_text(), re.MULTILINE
).group(1)
version = release

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.doctest",
    "sphinx.ext.mathjax",
]
source_suffix = {".rst": "restructuredtext"}
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]
autodoc_typehints = "none"
autodoc_member_order = "bysource"
add_module_names = False

html_theme = "furo"
html_title = f"{project} {release}"
html_static_path = ["_static/styles"]
html_css_files = ["front-page.css"]
html_baseurl = os.environ.get("READTHEDOCS_CANONICAL_URL", "")
html_theme_options = {
    "source_repository": "https://github.com/bobmyhill/burnman_cpp/",
    "source_branch": "main",
    "source_directory": "docs/",
}


def format_native_overloads(app, what, name, obj, options, lines):
    """Keep pybind11's generated overload signatures out of reST emphasis."""
    for index, line in enumerate(lines):
        if re.match(r"^\d+\. \w+\(", line):
            lines[index] = f"``{line}``"


def setup(app):
    app.connect("autodoc-process-docstring", format_native_overloads)
