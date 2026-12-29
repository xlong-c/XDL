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
