"""Descarga la normativa federal y la divide en fragmentos con su cita.

Fuentes oficiales, con la fecha fijada para que el resultado sea siempre el mismo:
- eCFR: Reg E, Reg X y Reg Z, con las interpretaciones oficiales del CFPB (suplemento I).
- U.S. Code: FCRA y FDCPA.

Los apéndices, que son sobre todo formularios modelo y tablas de cálculo, quedan fuera.
"""

import re
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import polars as pl

from complaints_copilot.download import fetch

CFR_DATE = "2026-12-22"
CFR_URL = "https://www.ecfr.gov/api/versioner/v1/full/{date}/title-12.xml?part={part}"
CFR_PARTS = {"1005": "Reg E", "1024": "Reg X", "1026": "Reg Z"}
USC_RELEASE = "119-162not155"  # leyes hasta el 17 de diciembre de 2026, salvo la 119-155
USC_URL = (
    "https://uscode.house.gov/download/releasepoints/us/pl/119/162not155/"
    f"xml_usc15@{USC_RELEASE}.zip"
)
USC_LAWS = {"1681": "FCRA", "1692": "FDCPA"}
RAW_DIR = Path("data/raw/regulations")
DATASET = Path("data/processed/regulations.parquet")
MAX_CHARS = 2_400  # unos 550 tokens
SHORT = 200

# Un trozo del texto original: los apartados que lo identifican, como ("c", "2"), y su contenido.
Piece = tuple[tuple[str, ...], str]


def clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def pack(pieces: list[Piece], max_chars: int = MAX_CHARS) -> list[Piece]:
    """Une los trozos seguidos de un mismo apartado; solo baja de nivel si no caben juntos."""
    def split(pieces: list[Piece], depth: int) -> Iterator[Piece]:
        text = "\n".join(t for _, t in pieces)
        path = pieces[0][0][:depth]
        if len(text) <= max_chars or len(pieces) == 1:
            yield path, text
            return
        if any(len(p) > depth for p, _ in pieces):
            groups: list[list[Piece]] = []
            for piece in pieces:
                if groups and groups[-1][0][0][: depth + 1] == piece[0][: depth + 1]:
                    groups[-1].append(piece)
                else:
                    groups.append([piece])
            # Un encabezado suelto no dice nada: va con el primer apartado que introduce.
            if len(groups[0][0][0]) == depth and sum(len(t) for _, t in groups[0]) < SHORT:
                intro = " ".join(t for _, t in groups.pop(0))
                label, text = groups[0][0]
                groups[0][0] = (label, f"{intro}\n{text}")
            for group in groups:
                yield from split(group, depth + 1)
            return
        # Mismo apartado sin más niveles: se corta por párrafos.
        current: list[str] = []
        for _, t in pieces:
            if current and sum(map(len, current)) + len(t) > max_chars:
                yield path, "\n".join(current)
                current = []
            current.append(t)
        yield path, "\n".join(current)

    groups: dict[tuple[str, ...], list[Piece]] = {}
    for piece in pieces:
        groups.setdefault(piece[0][:1], []).append(piece)
    return [chunk for group in groups.values() for chunk in split(group, 1)]


def inner_xml(element: ET.Element) -> str:
    """Contenido de un párrafo conservando solo las cursivas, que separan títulos y niveles."""
    raw = element.text or ""
    for child in element:
        is_footnote = child.get("class") == "footnoteRef" or child.tag.endswith("}note")
        inner = "" if is_footnote else inner_xml(child)
        raw += (f"<I>{inner}</I>" if child.tag == "I" else inner) + (child.tail or "")
    return clean(raw)


def leading_labels(raw: str) -> list[str]:
    """Apartados con los que empieza un párrafo: "(a) <I>General.</I> (1) ..." da ["a", "1"].

    Los números en cursiva son del quinto nivel y no se devuelven.
    """
    labels = []
    while match := re.match(r"\(([a-zA-Z]{1,5}|\d{1,3})\)\s*(<I>[^<]*</I>\s*)?", raw):
        labels.append(match[1])
        # A veces el número va dentro del título: "(c) <I>Time limits—(1) Ten-day period.</I>".
        labels += re.findall(r"—\((\d+)\)", match[2] or "")
        # O justo detrás, separado por una raya: "(h) <I>Prohibition</I>—(1) <I>Arbitration.</I>".
        raw = raw[match.end():].removeprefix("—")
    return labels


def rule_pieces(paragraphs: list[str]) -> list[Piece]:
    """Asigna a cada párrafo de un artículo sus dos primeros niveles: letra y número."""
    labels = [(i, x) for i, p in enumerate(paragraphs) for x in leading_labels(p)]
    first, second, roman, in_definition = "", "", "", False
    pieces = []
    for i, paragraph in enumerate(paragraphs):
        found = [(k, x) for k, (j, x) in enumerate(labels) if j == i]
        # Las definiciones sin letra ni número pueden tener números propios que no son apartados.
        if not found and paragraph.startswith("<I>"):
            second, in_definition = "", True
        for k, label in found:
            if label.isdigit():
                second, roman = second if in_definition else label, ""
            elif label.islower() and is_roman(label, [x for _, x in labels[k + 1:]], first, roman):
                roman = label
            elif label.islower():
                first, second, roman, in_definition = label, "", "", False
        text = re.sub(r"</?I>", "", paragraph)
        if text:
            pieces.append((tuple(x for x in (first, second) if x), text))
    return pieces


def is_roman(label: str, later: list[str], first: str, roman: str) -> bool:
    """Distingue los romanos de las letras; solo son ambiguos i, v y x."""
    if label in ("v", "x"):
        return roman == {"v": "iv", "x": "ix"}[label]
    if label != "i":
        return len(label) > 1 and label not in ("aa", "bb", "cc")
    if first != "h":
        return True
    # Tras (h) puede ser cualquiera de los dos: el romano sigue con (ii); la letra, con (1) o (j).
    return next((x for x in later if x in ("ii", "1", "j")), "") == "ii"


def cfr_rows(root: ET.Element, part: str) -> Iterator[dict]:
    law = CFR_PARTS[part]
    titles = {}
    for section in root.iter("DIV8"):
        number = section.get("N", "")
        heading = clean("".join(section.find("HEAD").itertext()))
        if "[Reserved]" in heading:
            continue
        titles[number] = heading.split(number, 1)[1].strip(" .")
        paragraphs = [inner_xml(e) for e in section.iter() if e.tag in ("P", "FP")]
        for path, text in pack(rule_pieces(paragraphs)):
            yield {
                "law": law,
                "section": f"12 CFR {number}",
                "title": titles[number],
                "kind": "norma",
                "citation": f"12 CFR {number}" + "".join(f"({x})" for x in path),
                "url": f"https://www.ecfr.gov/on/{CFR_DATE}/title-12/section-{number}",
                "text": text,
            }
    supplement = next(d for d in root.iter("DIV9") if d.get("N", "").startswith("Supplement I"))
    for number, pieces in comment_pieces(supplement, part).items():
        for path, text in pack(pieces):
            name = path[0] + (f"-{path[1]}" if len(path) > 1 else "")
            yield {
                "law": law,
                "section": f"12 CFR {number}",
                "title": titles[number],
                "kind": "interpretación",
                "citation": f"12 CFR {number}, comentario oficial {name}",
                "url": f"https://www.ecfr.gov/on/{CFR_DATE}/title-12/part-{part}"
                f"/appendix-Supplement%20I%20to%20Part%20{part}",
                "text": text,
            }


def comment_pieces(supplement: ET.Element, part: str) -> dict[str, list[Piece]]:
    """Comentarios oficiales por artículo; cada uno se identifica por apartado y número."""
    result: dict[str, list[Piece]] = {}
    section, topic, number, heading = None, "", "", ""
    for element in supplement.iter():
        if element.tag not in ("HD1", "HD2", "HD3", "P", "FP"):
            continue
        text = clean("".join(element.itertext()))
        is_heading = element.tag.startswith("HD")
        if is_heading and (match := re.match(rf"(?:Section|§)\s*({part}\.\d+)", text)):
            section, topic, number, heading = match[1], match[1].split(".")[1], "", ""
        elif is_heading and text.startswith(("Appendix", "Appendices", "Subpart")):
            section = None
        elif not section or not text:
            continue
        # En Reg X muchos encabezados son párrafos normales: "35(a) Notice of error."
        elif match := re.match(r"(?:Paragraphs? )?(\d+(?:\([a-zA-Z0-9]+\))+)", text):
            topic, number, heading = match[1], "", f"{text}\n"
        elif not is_heading:
            if match := re.match(r"(\d+)\. ", text):
                number = match[1]
            path = (topic, number) if number else (topic,)
            result.setdefault(section, []).append((path, heading + text))
            heading = ""
    return result


LEVELS = {"subsection", "paragraph", "subparagraph", "clause", "subclause", "item", "subitem"}


def usc_pieces(section: ET.Element) -> list[Piece]:
    """Recorre un artículo del U.S. Code; cada nivel con número propio es un trozo."""
    pieces: list[Piece] = []

    def visit(element: ET.Element, path: tuple[str, ...]) -> None:
        buffer: list[str] = []

        def flush() -> None:
            if text := clean("".join(buffer)):
                pieces.append((path[:2], text))
            buffer.clear()

        def collect(node: ET.Element) -> None:
            buffer.append(node.text or "")
            for child in node:
                name = child.tag.split("}")[-1]
                if name in LEVELS:
                    flush()
                    number = child.find("{*}num")
                    visit(child, (*path, number.get("value")) if number is not None else path)
                elif name not in ("notes", "note", "sourceCredit", "toc") and (
                    child.get("class") != "footnoteRef"
                ):
                    collect(child)
                    # "Validation of debts" y el texto que sigue van pegados en el original.
                    buffer.append(" " if name in ("num", "heading", "p", "chapeau") else "")
                buffer.append(child.tail or "")

        collect(element)
        flush()

    visit(section, ())
    return pieces


def usc_rows(root: ET.Element) -> Iterator[dict]:
    ns = {"u": root.tag[1:].split("}")[0]}
    for section in root.iterfind(".//u:section", ns):
        number = section.get("identifier", "").removeprefix("/us/usc/t15/s").replace("–", "-")
        law = USC_LAWS.get(number[:4])
        if not law or section.get("status"):
            continue
        title = clean(section.find("u:heading", ns).text or "")
        # El número y el título del artículo ya van aparte.
        for tag in ("num", "heading"):
            section.remove(section.find(f"u:{tag}", ns))
        paragraphs = section.findall("u:content/u:p", ns)
        # Unos pocos artículos vienen sin estructura, como párrafos seguidos.
        pieces = (rule_pieces([inner_xml(p) for p in paragraphs]) if len(paragraphs) > 1
                  else usc_pieces(section))
        for path, text in pack(pieces):
            yield {
                "law": law,
                "section": f"15 USC {number}",
                "title": title,
                "kind": "norma",
                "citation": f"15 USC {number}" + "".join(f"({x})" for x in path),
                "url": f"https://www.govinfo.gov/link/uscode/15/{number}",
                "text": text,
            }


def build(cfr: dict[str, Path], usc: Path) -> pl.DataFrame:
    rows = [row for part, path in cfr.items() for row in cfr_rows(ET.parse(path).getroot(), part)]
    with zipfile.ZipFile(usc) as archive:
        rows += usc_rows(ET.fromstring(archive.read(archive.namelist()[0])))
    df = pl.DataFrame(rows).filter(~pl.col("text").str.contains(r"^\S*\s*\[?Reserved\]?\.?$"))
    # Un apartado largo ocupa varios fragmentos con la misma cita: el id los distingue.
    return df.with_columns(
        (pl.col("citation") + "#" + pl.int_range(pl.len()).over("citation").cast(pl.String))
        .alias("id")
    )


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    cfr = {part: RAW_DIR / f"cfr-{part}-{CFR_DATE}.xml" for part in CFR_PARTS}
    usc = RAW_DIR / f"usc15-{USC_RELEASE}.zip"
    with ThreadPoolExecutor() as pool:
        jobs = [pool.submit(fetch, CFR_URL.format(date=CFR_DATE, part=p), t)
                for p, t in cfr.items()]
        jobs.append(pool.submit(fetch, USC_URL, usc))
        for job in jobs:
            job.result()
    df = build(cfr, usc)
    df.write_parquet(DATASET)
    print(df.group_by("law", "kind").agg(
        pl.len().alias("fragmentos"), pl.col("section").n_unique().alias("artículos"),
        pl.col("text").str.len_chars().median().alias("mediana de caracteres"),
        pl.col("text").str.len_chars().max().alias("máximo"),
    ).sort("law", "kind"))


if __name__ == "__main__":
    main()
