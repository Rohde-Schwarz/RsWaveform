"""Configuration file for Sphinx documentation builder."""

from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as get_package_version

project = "RsWaveform"
copyright = "Rohde & Schwarz GmbH & Co. KG 2024-present"
author = "Rohde & Schwarz GmbH & Co. KG"

try:
    release = get_package_version("RsWaveform")
except PackageNotFoundError:
    # Match the setuptools-scm fallback version in pyproject.toml.
    release = "0.0.0"
version = ".".join(release.split(".")[:2])

extensions = [
    "sphinx.ext.autodoc",  # Automatically documents modules etc.
    "sphinx.ext.napoleon",  # Parses the docstrings Google style
    "sphinx.ext.viewcode",  # Includes the source code and links in documentation
    "myst_parser",  # Allows the use of .md files instead of .rst files
]
autoclass_content = "both"  # Display class and __init__ docstring
autodoc_typehints = "description"  # Move type annotations to description
myst_enable_extensions = [
    "tasklist",
]
myst_heading_anchors = 3
suppress_warnings = ["myst.header"]
html_theme = "sphinx_rtd_theme"
