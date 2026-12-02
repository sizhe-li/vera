import pathlib

from crm.paths import MODELS_DIR_PATH


def get_default_package_xmls() -> list[str]:
    """
    Get the package.xml paths of the model folders.

    Returns
    -------
        A list of package.xml paths.
    """
    return [str(pathlib.Path(MODELS_DIR_PATH, "package.xml"))]
