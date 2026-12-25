"""Descarga la muestra de reclamaciones del archivo oficial del CFPB.

El CFPB dejó de publicar el texto de las reclamaciones en agosto de 2026. Los
textos ya publicados siguen disponibles, por periodos, en:
https://www.consumerfinance.gov/foia-requests/foia-electronic-reading-room/cfpb-consumer-complaint-database-narratives-archive/
"""

import shutil
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE_URL = "https://files.consumerfinance.gov/f/documents/"
FILES = [
    "CCDB_Export_15_January_2026_through_February_2026.zip",
    "CCDB_Export_16_March_2026.zip",
    "CCDB_Export_17_April_2026.zip",
    "CCDB_Export_18_May_2026.zip",
    "CCDB_Export_19_June_2026.zip",
    "CCDB_Export_20_July_2026.zip",
    "CCDB_Export_21_August_2026.zip",
]
# Solo los usa la prueba limpia (clean_test.py).
FILES_2025 = [
    "CCDB_Export_11_May_2025_through_June_2025.zip",
    "CCDB_Export_12_July_2025_through_August_2025.zip",
    "CCDB_Export_13_September_2025_through_October_2025.zip",
    "CCDB_Export_14_November_2025_through_December_2025.zip",
]
RAW_DIR = Path("data/raw")


def download(name: str, raw_dir: Path = RAW_DIR) -> Path:
    """Descarga un fichero si no está ya; nunca deja un zip a medias con su nombre final."""
    target = raw_dir / name
    if target.exists():
        return target
    partial = target.with_suffix(".part")
    with urllib.request.urlopen(BASE_URL + name, timeout=60) as response, partial.open("wb") as out:
        shutil.copyfileobj(response, out)
    if not zipfile.is_zipfile(partial):
        partial.unlink()
        raise ValueError(f"{name} no es un zip válido")
    partial.rename(target)
    return target


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for path in pool.map(download, FILES):
            print(f"{path.stat().st_size / 1e6:6.1f} MB  {path}")


if __name__ == "__main__":
    main()
