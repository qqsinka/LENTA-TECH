from src.pipeline.parser import FieldParser, validate_ean13, normalize_price


def test_price_extraction(sample_text_blocks):
    result = FieldParser().parse(sample_text_blocks)
    assert result["price_default"] == "4421,09"
    assert result["price_card"] == "2749,99"


def test_barcode_extraction(sample_text_blocks):
    result = FieldParser().parse(sample_text_blocks)
    assert result["barcode"] == "4690491121887"


def test_discount_extraction(sample_text_blocks):
    result = FieldParser().parse(sample_text_blocks)
    assert result["discount_amount"] == "-37%"


# --- validate_ean13 ---

def test_ean13_valid():
    assert validate_ean13("4690491121887") is True
    assert validate_ean13("4607072770907") is True


def test_ean13_invalid_checksum():
    assert validate_ean13("4690491121880") is False  # последняя цифра неверна


def test_ean13_wrong_length():
    assert validate_ean13("469049112188") is False   # 12 цифр
    assert validate_ean13("46904911218870") is False  # 14 цифр


def test_ean13_non_digits():
    assert validate_ean13("469049112188O") is False   # O вместо 0


# --- normalize_price ---

def test_normalize_price_spaces():
    assert normalize_price("4 421,09") == "4421,09"


def test_normalize_price_dot_separator():
    assert normalize_price("4421.09") == "4421,09"


def test_normalize_price_thousand_dot():
    assert normalize_price("4.421,09") == "4421,09"


def test_normalize_price_already_clean():
    assert normalize_price("249,99") == "249,99"
