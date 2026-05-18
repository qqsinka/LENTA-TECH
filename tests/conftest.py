import pytest
import numpy as np


@pytest.fixture
def dummy_frame():
    return np.zeros((480, 640, 3), dtype=np.uint8)


@pytest.fixture
def sample_text_blocks():
    from src.pipeline.ocr import TextBlock
    return [
        TextBlock(text="Вино GUIGAL Кот дю Рон кр. сух. (Франция) 0.75L", confidence=0.95, bbox=(0, 0, 300, 30)),
        TextBlock(text="4421,09", confidence=0.99, bbox=(0, 40, 100, 60)),
        TextBlock(text="2749,99", confidence=0.99, bbox=(100, 40, 200, 60)),
        TextBlock(text="-37%", confidence=0.97, bbox=(200, 40, 260, 60)),
        TextBlock(text="4690491121887", confidence=0.98, bbox=(0, 70, 200, 90)),
    ]
