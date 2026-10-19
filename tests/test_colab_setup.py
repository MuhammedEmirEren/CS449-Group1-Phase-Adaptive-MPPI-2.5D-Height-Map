from pathlib import Path

from phase_mppi.vla import colab_setup


def test_reused_oft_is_validated_without_installation(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    python = tmp_path / "env/bin/python"
    python.parent.mkdir(parents=True)
    python.touch()
    commands = []
    monkeypatch.setattr(colab_setup, "run", lambda args, **kw: commands.append(args))
    monkeypatch.setattr(colab_setup.subprocess, "check_output", lambda args, **kw:
                        "a" * 40 if "rev-parse" in args else "")
    result = colab_setup.setup_oft(repo, python, {})
    assert not result["fresh_install"]
    assert len(commands) == 1
    assert commands[0][:2] == [python, "-c"]
    compile(commands[0][2], "<child CUDA validation>", "exec")
    assert "NUM_ACTIONS_CHUNK == 8" in commands[0][2]


def test_fresh_setup_preserves_compatibility_pins_and_source_shas(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    python = tmp_path / "env/bin/python"
    sources = {key: dict(url=f"https://github.com/example/{key}.git", revision=str(i) * 40)
               for i, key in enumerate(("openvla_oft", "transformers", "dlimp"), start=1)}
    commands = []
    monkeypatch.setattr(colab_setup, "run", lambda args, **kw: commands.append(args))
    monkeypatch.setattr(colab_setup.shutil, "which", lambda command: "uv")
    monkeypatch.setattr(colab_setup.subprocess, "check_output", lambda args, **kw:
                        "1" * 40 if "rev-parse" in args else "")
    result = colab_setup.setup_oft(repo, python, sources)
    assert result["fresh_install"]
    all_arguments = {str(arg) for command in commands for arg in command}
    assert {"torch==2.8.0", "numpy==1.26.4", "protobuf==3.20.3",
            "tensorflow-metadata==1.14.0", "wandb==0.17.7"} <= all_arguments
    for key in ("transformers", "dlimp"):
        assert f"git+{sources[key]['url']}@{sources[key]['revision']}" in all_arguments
    assert ["git", "checkout", "--detach", "1" * 40] in commands
    assert Path(commands[-1][0]) == python
    compile(commands[-1][2], "<fresh child CUDA validation>", "exec")

