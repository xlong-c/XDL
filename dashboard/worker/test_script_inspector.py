from pathlib import Path

import pytest

from .script_inspector import inspect_source, yaml_fields

CORE = Path(__file__).resolve().parents[2] / "train/core"


@pytest.mark.parametrize(
    ("script", "model", "operation"),
    [
        ("pretrain/train_VAE.py", "VAEModel", "manual_backward"),
        ("pretrain/train_TwinFlow.py", "TwinFlowCoreModel", "loss"),
        ("posttrain/train_GRPO.py", "GRPOToyModel", "grpo_loss"),
    ],
)
def test_entries(script: str, model: str, operation: str) -> None:
    source = (CORE / script).read_text()
    info = inspect_source(source)
    assert info["runnable"] and model in info["models"]
    assert any(operation in row["code"] for row in info["groups"]["训练步骤"])
    if model == "VAEModel":
        fields = {p["name"]: p for p in info["fields"]}
        assert not fields["learning_rate"]["editable"]
        assert fields["Adam.lr"]["editable"]
        assert "batch_size" in source.splitlines()[fields["batch_size"]["uses"][0] - 1]
        assert any(
            "total_loss" in row.get("inputs", [])
            and row["label"] == "self.manual_backward"
            for row in info["groups"]["训练步骤"]
        )


def test_no_execution_and_overrides() -> None:
    source = "raise Exception()\nMAX_EPOCHS=3\ntrainer=Trainer(max_epochs=MAX_EPOCHS)\ntrainer.fit(m,d)"
    field = inspect_source(source)["fields"][0]
    assert inspect_source(source, {field["id"]: 2})["epochs"] == 2
    for override in [{field["id"]: False}, {"bad": 2}, {field["id"]: 0}]:
        with pytest.raises(ValueError):
            inspect_source(source, override)


def test_yaml_snapshot_overrides() -> None:
    source = "trainer:\n  max_epochs: 10\n  device: cpu\ncopy: ${trainer.max_epochs}\n"
    fields, effective = yaml_fields(source, {"trainer.max_epochs": 1})
    assert {f["name"] for f in fields} == {"trainer.max_epochs", "trainer.device"}
    assert "max_epochs: 1\n" in effective and "${trainer.max_epochs}" in effective
    options_by_name = {f["name"]: f.get("options", ()) for f in fields}
    assert set(options_by_name["trainer.device"]) >= {"cpu", "cuda", "xpu", "auto"}

    for device in ("xpu", "auto"):
        _, updated = yaml_fields(source, {"trainer.device": device})
        assert f"device: {device}" in updated
    for edit in [
        {"copy": 3},
        {"trainer.device": "other"},
        {"trainer.max_epochs": False},
    ]:
        with pytest.raises(ValueError):
            yaml_fields(source, edit)


def test_verified_snapshot(tmp_path: Path) -> None:
    import hashlib
    from .script_runner import _verified

    snapshot = tmp_path / "entry.py"
    snapshot.write_bytes(b"pass")
    digest = hashlib.sha256(b"pass").hexdigest()
    assert _verified(snapshot, digest) == "pass"
    snapshot.write_bytes(b"changed")
    with pytest.raises(ValueError, match="摘要"):
        _verified(snapshot, digest)


def test_setup_from_yaml_config_literals() -> None:
    source = (
        "from xdl.config import setup_from_yaml\n"
        "from xdl.trainer import Trainer\n"
        "setup = setup_from_yaml('config.yaml')\n"
        "Trainer.fit(Dummy())\n"
    )
    assert inspect_source(source)["configs"] == ["config.yaml"]
    keyword = source.replace(
        "setup_from_yaml('config.yaml')",
        "setup_from_yaml(config_path='other.yml')",
    )
    assert inspect_source(keyword)["configs"] == ["other.yml"]


def test_script_runner_rewrites_setup_from_yaml_and_argv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hashlib

    from xdl.trainer import Trainer

    from .event_sink import EventSink
    from .script_runner import run_script

    root = tmp_path / "project"
    output = tmp_path / "run"
    (root / "scripts").mkdir(parents=True)
    output.mkdir()
    entry = (
        "import sys\n"
        "from pathlib import Path\n"
        "from xdl.trainer import Trainer\n"
        "def setup_from_yaml(path):\n"
        "    Path('captured.txt').write_text(\n"
        "        str(path) + '|' + '|'.join(sys.argv), encoding='utf-8')\n"
        "class Dummy:\n"
        "    callbacks = []\n"
        "    class callback_list:\n"
        "        @staticmethod\n"
        "        def add_callback(callback):\n"
        "            pass\n"
        "setup_from_yaml('config.yaml')\n"
        "Trainer.fit(Dummy())\n"
    )
    source_bytes = entry.encode("utf-8")
    (output / "entry.py").write_bytes(source_bytes)
    (root / "scripts" / "demo.py").write_bytes(source_bytes)
    yaml_text = "trainer:\n  max_epochs: 3\n"
    (output / "input.yaml").write_bytes(yaml_text.encode("utf-8"))

    def fake_fit(trainer, *args, **kwargs):
        return None

    monkeypatch.setattr(Trainer, "fit", fake_fit)
    manifest = {
        "kind": "script",
        "project_root": str(root),
        "config_path": str(output / "config.yaml"),
        "metrics_interval_s": 1,
        "script": {
            "script_path": "scripts/demo.py",
            "script_sha256": hashlib.sha256(source_bytes).hexdigest(),
            "yaml_sha256": hashlib.sha256(yaml_text.encode("utf-8")).hexdigest(),
            "overrides": {},
            "yaml_overrides": {},
            "devices": [],
            "script_args": ["--epochs", "5"],
        },
    }
    run_script(manifest, EventSink(), None)
    captured = (root / "captured.txt").read_text(encoding="utf-8")
    effective = str(output / "effective.yaml")
    assert captured.split("|")[0] == effective
    assert captured.split("|")[1:] == [
        str(root / "scripts" / "demo.py"),
        "--epochs",
        "5",
    ]
    assert (output / "effective.yaml").read_text(encoding="utf-8") == yaml_text
