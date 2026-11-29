"""Run with `python -m retail_analysis` from the project root."""
from __future__ import annotations

from datetime import datetime, timezone
from importlib.metadata import version
import io
import json
from pathlib import Path
import platform

import openpyxl
import pandas as pd

from .download import download_archive, excel_bytes
from .metrics import analyze


def main():
    root = Path(__file__).resolve().parents[1]
    out = root / "outputs"
    out.mkdir(parents=True, exist_ok=True)
    print("Загрузка архива UCI в память и проверка размера, SHA-256 и CRC ZIP...", flush=True)
    archive, source = download_archive()
    print(f"Проверено {source['size_bytes']:,} байт, SHA-256 {source['sha256']}", flush=True)
    print("Чтение Excel и расчёт метрик...", flush=True)
    raw = pd.read_excel(io.BytesIO(excel_bytes(archive)), engine="openpyxl", dtype={
        "InvoiceNo": "string", "StockCode": "string", "CustomerID": "string"})
    del archive
    summary, tables = analyze(raw)
    del raw
    for name, frame in tables.items():
        frame.to_csv(out / f"{name}.csv", index=False, float_format="%.4f", encoding="utf-8")
    metadata = {"generated_at_utc": datetime.now(timezone.utc).isoformat(), "source": source,
                "python_version": platform.python_version(), "pandas_version": pd.__version__,
                "openpyxl_version": openpyxl.__version__, "matplotlib_version": version("matplotlib"),
                "summary": summary}
    (out / "summary.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    from .charts import save_charts
    print("Построение графиков...", flush=True)
    save_charts(tables["monthly_metrics"], out)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print(f"Готово: {out}. Исходные данные на диск не записывались.", flush=True)


if __name__ == "__main__":
    main()
