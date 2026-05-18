from src.pipeline.qr_reader import (
    _parse_qr_data,
    absent_qr_result,
    empty_qr_result,
    _QR_COLUMNS,
    _ABSENT,
)


# --- _parse_qr_data ---

def test_parse_long_keys():
    raw = "barcode=4690491121887&price1=4421.09&price4=2749.99"
    result = _parse_qr_data(raw)
    assert result["qr_code_barcode"] == "4690491121887"
    assert result["price1_qr"] == "4421.09"
    assert result["price4_qr"] == "2749.99"


def test_parse_short_keys():
    raw = "b=1234567890128&p1=100.00&p4=80.00&aP=75.00&aC=SALE2026"
    result = _parse_qr_data(raw)
    assert result["qr_code_barcode"] == "1234567890128"
    assert result["action_price_qr"] == "75.00"
    assert result["action_code_qr"] == "SALE2026"


# --- Трёхуровневая логика ---

def test_absent_qr_all_net():
    result = absent_qr_result()
    assert all(v == _ABSENT for v in result.values())
    assert set(result.keys()) == set(_QR_COLUMNS)


def test_empty_qr_all_blank():
    result = empty_qr_result()
    assert all(v == "" for v in result.values())


def test_filled_qr_missing_fields_are_net():
    from src.pipeline.qr_reader import _filled_qr_result
    parsed = {"qr_code_barcode": "4690491121887", "price1_qr": "100.00"}
    result = _filled_qr_result(parsed)
    assert result["qr_code_barcode"] == "4690491121887"
    assert result["price1_qr"] == "100.00"
    # Поле декодировано но отсутствует в payload → "нет"
    assert result["price2_qr"] == _ABSENT
    assert result["action_code_qr"] == _ABSENT
