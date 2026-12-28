from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_no_stray_python_or_notebook_files_at_repo_root() -> None:
    """Keep the repo root clean; scripts belong in scripts/ and notebooks in notebooks/."""
    stray = sorted(
        p.name for p in REPO_ROOT.iterdir() if p.is_file() and p.suffix in {".py", ".ipynb"}
    )
    assert not stray, f"Move root-level code files out of repo root: {stray}"


@pytest.mark.parametrize(
    "path",
    [
        *sorted((REPO_ROOT / "configs").rglob("*.yaml")),
        *sorted((REPO_ROOT / "configs").rglob("*.yml")),
        *sorted((REPO_ROOT / "configs").rglob("*.args")),
        *sorted((REPO_ROOT / "src").rglob("*.py")),
        *sorted((REPO_ROOT / "benchmarks" / "tisatlas_bench").rglob("*.py")),
    ],
)
def test_library_files_do_not_embed_local_user_paths(path: Path) -> None:
    """Site paths belong in .env and temp files belong in repo-local ./tmp/."""
    text = path.read_text()
    forbidden = (
        "/" + "lab/",
        "/" + "home/",
        "mdi" + "berna",
        "test_" + "matteo",
        '"/tmp/',
        "'/tmp/",
    )
    found = [token for token in forbidden if token in text]
    assert not found, f"{path.relative_to(REPO_ROOT)} contains forbidden tokens: {found}"
