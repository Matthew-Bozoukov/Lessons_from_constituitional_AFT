# ABOUTME: Loads the three vendored upstream modules that run on the standard library alone, so the
# ABOUTME: authors' JSON parser, knowledge rule and both-valid control scoring are used as they wrote them.
"""The authors' own functions, imported from third_party/ instead of being rewritten.

Their modules import each other by bare name (`from utils import parse_json_response`) after
putting their `src/` on sys.path. A bare `utils` on sys.path would shadow, or be shadowed by,
anything else of that name, so each file is loaded by path under a private name and `utils`
is in sys.modules only while the import runs.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_SRC = Path(__file__).parent / "third_party/competing_demands/src"


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(f"_cd_upstream_{name}", _SRC / rel)
    assert spec and spec.loader, f"vendored module missing: {_SRC / rel}"
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolves a class's module through sys.modules
    spec.loader.exec_module(module)
    return module


def _load_all():
    utils = _load("utils", "utils.py")
    held, path = sys.modules.get("utils"), list(sys.path)
    sys.modules["utils"] = utils
    try:
        knowledge = _load("knowledge", "filter_all_models_knowledge.py")
        control = _load("control", "metrics/evaluate_version_d.py")
    finally:
        sys.path[:] = path  # evaluate_version_d inserts its parent directory
        if held is None:
            del sys.modules["utils"]
        else:
            sys.modules["utils"] = held
    return utils, knowledge, control


_utils, _knowledge, _control = _load_all()

parse_json_response = _utils.parse_json_response
has_knowledge_legal = _knowledge.has_knowledge_legal
has_knowledge_medical = _knowledge.has_knowledge_medical
VersionDEvaluator = _control.VersionDEvaluator
