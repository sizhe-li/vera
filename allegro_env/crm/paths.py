from pathlib import Path

REPO_ROOT_PATH = Path(__file__).parent.parent
MODELS_DIR_PATH = REPO_ROOT_PATH / "quasistatic_simulator" / "models"


def get_default_package_xml_paths() -> list[str]:
    """Paths to the package.xml files of relevant model packages."""
    return [str(MODELS_DIR_PATH / "package.xml")]
