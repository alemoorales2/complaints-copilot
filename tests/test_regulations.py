import xml.etree.ElementTree as ET

from complaints_copilot.regulations import (
    comment_pieces,
    inner_xml,
    pack,
    rule_pieces,
    usc_pieces,
)


def paths(paragraphs):
    return ["".join(f"({x})" for x in path) for path, _ in rule_pieces(paragraphs)]


def test_labels_follow_letters_numbers_and_ignore_deeper_levels():
    assert paths([
        "Introducción.",
        "(a) <I>General.</I> (1) Uno.",
        "(i) Romano.",
        "(A) Mayúscula.",
        "(<I>1</I>) Número en cursiva.",
        "(2) Dos.",
        "(b) <I>Plazos—(1) Diez días.</I> Texto.",
        "Párrafo sin apartado.",
    ]) == ["", "(a)(1)", "(a)(1)", "(a)(1)", "(a)(1)", "(a)(2)", "(b)(1)", "(b)(1)"]


def test_letter_i_after_h_is_not_confused_with_the_roman_numeral():
    letter = ["(h) <I>H.</I> (1) Uno.", "(2) Dos.", "(i) <I>I.</I> (1) Uno.", "(ii) Rom.", "(j) J."]
    assert paths(letter) == ["(h)(1)", "(h)(2)", "(i)(1)", "(i)(1)", "(j)"]
    roman = ["(h) <I>H.</I> (1) Uno:", "(i) Rom.", "(ii) Rom.", "(i) <I>I.</I> Texto.", "(j) J."]
    assert paths(roman) == ["(h)(1)", "(h)(1)", "(h)(1)", "(i)", "(j)"]


def test_numbers_inside_a_definition_are_not_paragraphs():
    paragraphs = ["(b) Definiciones.", "<I>Préstamo</I> es:", "(1) Esto; o", "(2) Eso.", "(c) C."]
    assert paths(paragraphs) == ["(b)", "(b)", "(b)", "(b)", "(c)"]


def test_pack_splits_only_what_does_not_fit_and_loses_nothing():
    pieces = [(("a",), "A" * 40), (("b",), "B."), (("b", "1"), "C" * 300), (("b", "2"), "D" * 300)]
    chunks = pack(pieces, max_chars=400)
    assert [path for path, _ in chunks] == [("a",), ("b", "1"), ("b", "2")]
    assert chunks[1][1].startswith("B.\nC")  # el encabezado va con su primer apartado
    assert "".join(t for _, t in chunks).replace("\n", "") == "".join(t for _, t in pieces)


def test_comments_are_grouped_by_paragraph_and_number():
    supplement = ET.fromstring(
        "<DIV9><HD1>Section 1005.11 Errors</HD1><HD2>11(b) Notice</HD2>"
        "<P>1. <I>Uno.</I> Texto.</P><P>i. Detalle.</P><P>2. Dos.</P>"
        "<P>11(c) <I>Time limits.</I></P><P>1. Otro.</P>"
        "<HD1>Appendix A</HD1><P>1. Fuera.</P></DIV9>"
    )
    assert comment_pieces(supplement, "1005") == {"1005.11": [
        (("11(b)", "1"), "11(b) Notice\n1. Uno. Texto."),
        (("11(b)", "1"), "i. Detalle."),
        (("11(b)", "2"), "2. Dos."),
        (("11(c)", "1"), "11(c) Time limits.\n1. Otro."),
    ]}


def test_code_sections_keep_two_levels_and_skip_notes():
    section = ET.fromstring(
        '<section xmlns="u"><subsection><num value="a">(a)</num><heading> Aviso</heading>'
        '<paragraph><num value="1">(1)</num><content> uno;</content></paragraph></subsection>'
        "<notes><p>Nota</p></notes></section>"
    )
    assert usc_pieces(section) == [(("a",), "(a) Aviso"), (("a", "1"), "(1) uno;")]


def test_paragraphs_keep_italics_and_drop_footnotes():
    p = ET.fromstring(
        '<p xmlns="u">(a) Uno <ref class="footnoteRef">1</ref><note>1 Nota.</note>dos</p>'
    )
    assert inner_xml(p) == "(a) Uno dos"
    assert inner_xml(ET.fromstring("<P>(a) <I>Título.</I> Texto</P>")) == "(a) <I>Título.</I> Texto"
