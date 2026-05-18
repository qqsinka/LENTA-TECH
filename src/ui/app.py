"""Streamlit UI: загрузка видео → обработка → скачивание CSV."""

from __future__ import annotations

import logging
import os
from pathlib import Path
import sys
import tempfile

import streamlit as st

root_dir = str(Path(__file__).resolve().parents[2])
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)
    
from src.pipeline import PriceTagPipeline

logging.basicConfig(level=logging.INFO)

st.set_page_config(
    page_title="Lenta Price Tag Reader",
    page_icon="🏷️",
    layout="wide",
)

_MAX_FILE_SIZE_MB = 500
_MAX_FILE_SIZE_BYTES = _MAX_FILE_SIZE_MB * 1024 * 1024


@st.cache_resource(show_spinner="Загрузка моделей…")
def get_pipeline():
    device = os.getenv("DEVICE", "cpu")
    model = os.getenv("YOLO_MODEL", "yolo11n.pt")
    stride = int(os.getenv("FRAME_STRIDE_MS", "100"))
    conf = float(os.getenv("DETECTOR_CONF", "0.35"))
    return PriceTagPipeline(yolo_model=model, device=device, stride_ms=stride, detector_conf=conf)


def main():
    st.title("🏷️ Lenta Price Tag Reader")
    st.caption("Автоматическое распознавание ценников с видеопотока робота")
    st.divider()

    uploaded = st.file_uploader(
        f"Загрузите MP4-видео (до {_MAX_FILE_SIZE_MB} МБ)",
        type=["mp4", "avi", "mov"],
    )

    if uploaded is None:
        st.info("Загрузите видеофайл для начала распознавания.", icon="ℹ️")
        return

    if uploaded.size > _MAX_FILE_SIZE_BYTES:
        st.error(
            f"Файл слишком большой ({uploaded.size / 1024 / 1024:.0f} МБ). "
            f"Максимум: {_MAX_FILE_SIZE_MB} МБ."
        )
        return

    col1, col2 = st.columns([2, 1])
    with col1:
        st.video(uploaded)
    with col2:
        st.markdown(f"**Файл:** `{uploaded.name}`")
        st.markdown(f"**Размер:** {uploaded.size / 1024 / 1024:.1f} МБ")

    if not st.button("▶ Запустить распознавание", type="primary", use_container_width=True):
        return

    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
        tmp.write(uploaded.read())
        tmp_path = tmp.name

    pipeline = get_pipeline()
    progress_bar = st.progress(0, text="Обработка видео…")

    def on_progress(done: int, total: int) -> None:
        pct = min(done / total, 1.0)
        progress_bar.progress(pct, text=f"Обработка кадров: {int(pct * 100)}%")

    try:
        with st.spinner("Анализирую ценники…"):
            df, all_crops = pipeline.process(tmp_path, progress_cb=on_progress)
    except Exception as exc:
        st.error(f"Ошибка при обработке видео: {exc}")
        return
    finally:
        os.unlink(tmp_path)

    progress_bar.progress(1.0, text="Готово!")
    st.success(f"Распознано уникальных ценников: **{len(df)}**", icon="✅")
    st.divider()

    # --- Фильтры и таблица ---
    st.subheader("Результаты")
    fcols = st.columns(3)
    color_filter = fcols[0].selectbox("Цвет ценника", ["все", "red", "yellow"])
    name_filter  = fcols[1].text_input("Поиск по названию")
    sym_filter   = fcols[2].selectbox("Символ выкладки", ["все", "К", "Ш", "нет"])

    filtered = df.copy()
    if color_filter != "все":
        filtered = filtered[filtered["color"] == color_filter]
    if name_filter:
        filtered = filtered[
            filtered["product_name"].str.contains(name_filter, case=False, na=False)
        ]
    if sym_filter != "все":
        filtered = filtered[filtered["special_symbols"] == sym_filter]

    st.dataframe(filtered, use_container_width=True, height=420)
    st.caption(f"Показано: {len(filtered)} из {len(df)}")

    # --- Скачивание ---
    csv_bytes = df.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
    out_name = uploaded.name.rsplit(".", 1)[0] + "_results.csv"
    st.download_button(
        label="⬇ Скачать CSV",
        data=csv_bytes,
        file_name=out_name,
        mime="text/csv",
        use_container_width=True,
        type="primary",
    )

    # --- Кропы по трекам ---
    st.divider()
    st.subheader("🔍 Кропы по трекам")
    for track_id, crops in all_crops.items():
        with st.expander(f"Трек {track_id} — {len(crops)} кадр(ов)"):
            cols = st.columns(min(len(crops), 6))
            for i, (frm, det) in enumerate(crops):
                import cv2
                rgb = cv2.cvtColor(det.crop, cv2.COLOR_BGR2RGB)
                cols[i % 6].image(rgb, caption=f"#{frm.index} {frm.timestamp_ms}ms", use_container_width=True)


if __name__ == "__main__":
    main()
