"""El entrypoint de la imagen se ejecuta de verdad, en un subproceso.

No hace falta Docker: es un script de shell. Se comprueba que se niega a arrancar sin
token antes de tocar nada, y que con token ejecuta el comando que recibe.
"""

import os
import subprocess
from pathlib import Path

ENTRYPOINT = Path(__file__).resolve().parent.parent / "docker-entrypoint.sh"


def _run(env_overrides: dict[str, str], *command: str) -> subprocess.CompletedProcess:
    env = {"PATH": os.environ["PATH"], **env_overrides}
    return subprocess.run(["sh", str(ENTRYPOINT), *command], env=env, capture_output=True, text=True, timeout=30)


def test_refuses_to_start_without_token_when_required():
    result = _run({"REQUIRE_SERVICE_TOKEN": "true", "RUN_MIGRATIONS": "false"}, "echo", "arrancó")
    assert result.returncode == 1
    assert "AI_SERVICE_TOKEN" in result.stderr
    assert "arrancó" not in result.stdout


def test_refuses_an_empty_token_when_required():
    result = _run({"REQUIRE_SERVICE_TOKEN": "true", "AI_SERVICE_TOKEN": "", "RUN_MIGRATIONS": "false"}, "echo", "arrancó")
    assert result.returncode == 1


def test_fails_before_running_migrations():
    """Sin token no se debe llegar a alembic (que necesita la base de datos)."""
    result = _run({"REQUIRE_SERVICE_TOKEN": "true"}, "echo", "arrancó")
    assert result.returncode == 1
    assert "aplicando migraciones" not in result.stdout


def test_runs_the_command_with_a_token():
    result = _run(
        {"REQUIRE_SERVICE_TOKEN": "true", "AI_SERVICE_TOKEN": "valor", "RUN_MIGRATIONS": "false"}, "echo", "arrancó"
    )
    assert result.returncode == 0
    assert "arrancó" in result.stdout
    assert "RUN_MIGRATIONS=false" in result.stdout


def test_does_not_require_a_token_when_the_flag_is_off():
    result = _run({"RUN_MIGRATIONS": "false"}, "echo", "arrancó")
    assert result.returncode == 0
    assert "arrancó" in result.stdout
