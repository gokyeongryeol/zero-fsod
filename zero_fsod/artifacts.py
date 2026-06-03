"""Resolve per-domain ``adapt`` artifact paths (prompts.json / classifier.pt).

Artifacts are looked up either from an explicit path/template or under an
artifact root as ``<root>/<domain>/<file>`` (falling back to ``<root>/<file>``).
Templates may use ``{domain}``, ``{data_name}``, ``{shot}`` and ``{k}``.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional


def format_artifact_path(path_or_template: Optional[str], data_name: str, shot: int) -> Optional[str]:
    if path_or_template is None:
        return None
    return path_or_template.format(domain=data_name, data_name=data_name, shot=shot, k=shot)


def resolve_adapt_artifact_path(
    artifact_root: Optional[str],
    explicit_value: Optional[str],
    data_name: str,
    shot: int,
    file_name: str,
) -> Optional[str]:
    explicit_path = format_artifact_path(explicit_value, data_name, shot)
    if explicit_path is not None:
        return explicit_path
    if artifact_root is None:
        return None

    root = Path(format_artifact_path(artifact_root, data_name, shot))
    domain_path = root / data_name / file_name
    if domain_path.exists():
        return str(domain_path)
    return str(root / file_name)
