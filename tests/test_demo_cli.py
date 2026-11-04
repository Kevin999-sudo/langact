import importlib.util
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "demo_interactive",
    ROOT / "scripts" / "demo_interactive.py",
)
demo = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(demo)


def test_parse_instruction_accepts_relation_names_directly():
    for relation, depth, horizontal in [
        ("left", "center", "left"),
        ("back", "back", "center"),
        ("back-right", "back", "right"),
    ]:
        parsed_relation, parsed_depth, parsed_horizontal, confidence = demo.parse_instruction(
            relation,
            None,
            None,
        )
        assert parsed_relation == relation
        assert parsed_depth == depth
        assert parsed_horizontal == horizontal
        assert confidence == 1.0
