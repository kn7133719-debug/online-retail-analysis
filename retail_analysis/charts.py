"""Generate publication-ready charts from aggregated, never raw, data."""
from __future__ import annotations

from pathlib import Path
import os

# Keep matplotlib's font cache within the project rather than writing to a user directory.
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / "data" / ".matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd

INK, BLUE, ORANGE, GRID = "#203043", "#267184", "#d99055", "#dce3e6"


def _style():
    plt.style.use("default")
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11, "text.color": INK,
        "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
        "axes.edgecolor": "#b5c3c8", "axes.spines.top": False,
        "axes.spines.right": False, "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.facecolor": "white", "axes.grid": False,
    })


def _base(ax, labels):
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color=GRID, linewidth=.8)
    ax.set_xticks(np.arange(len(labels)), labels, rotation=35, ha="right")
    ax.tick_params(axis="both", length=0, pad=6)


def _bars(ax, x, heights, partial):
    bars = ax.bar(x, heights, color=[ORANGE if p else BLUE for p in partial], width=.68)
    for bar, is_partial in zip(bars, partial):
        if is_partial:
            bar.set_hatch("///")
            bar.set_edgecolor("white")
    return bars


def _heading(fig, title, subtitle):
    fig.text(.07, .96, title, fontsize=19, fontweight="bold", va="top", color=INK)
    fig.text(.07, .91, subtitle, fontsize=10.7, va="top", color="#526773")


def _footnote(fig, extra=""):
    text = "Источник: Chen, UCI Online Retail • 2010–2011 • оранжевый: неполный месяц"
    if extra:
        text += "\n" + extra
    fig.text(.07, .02, text, fontsize=9, color="#526773", va="bottom")


def save_charts(monthly: pd.DataFrame, out: Path):
    _style()
    x = np.arange(len(monthly))
    labels = monthly["month"].tolist()
    partial = monthly["partial_calendar_month"].astype(bool).tolist()

    fig, ax = plt.subplots(figsize=(12, 6.5))
    _heading(fig, "Ноябрь 2011 — пик оборота в окне данных", "Gross по положительным строкам; строки отмен и возвратов исключены • £ млн")
    _bars(ax, x, monthly["gross_turnover_gbp"] / 1_000_000, partial)
    _base(ax, labels)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"£{value:.1f}"))
    ax.set_ylabel("Оборот, млн £")
    ax.set_ylim(0, max(monthly["gross_turnover_gbp"]) / 1_000_000 * 1.18)
    _footnote(fig, "Декабрь 2011: данные до 09.12.2011 12:50; величина не сопоставима с полным месяцем.")
    fig.subplots_adjust(left=.08, right=.98, top=.80, bottom=.22)
    fig.savefig(out / "01_monthly_gross.png", dpi=170)
    plt.close(fig)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8.3), sharex=True)
    _heading(fig, "Количество заказов и средний чек", "Заказ = уникальный InvoiceNo после очистки • средний чек = gross / заказы")
    _bars(ax1, x, monthly["orders"], partial)
    ax1.yaxis.grid(True, color=GRID, linewidth=.8)
    ax1.set_axisbelow(True)
    ax1.tick_params(axis="both", length=0, pad=6, labelbottom=False)
    ax1.set_ylabel("Заказы, шт.")
    ax2.plot(x, monthly["aov_gbp"], color=BLUE, marker="o", linewidth=2.3, markersize=4.8)
    for i, is_partial in enumerate(partial):
        if is_partial:
            ax2.scatter([x[i]], [monthly["aov_gbp"].iloc[i]], color=ORANGE, s=55, zorder=4)
    _base(ax2, labels)
    ax2.set_ylabel("Средний чек, £")
    _footnote(fig, "Все заказы, в том числе без CustomerID; декабрь 2011 — до 09.12.2011 12:50.")
    fig.subplots_adjust(left=.08, right=.98, top=.84, bottom=.17, hspace=.28)
    fig.savefig(out / "02_orders_aov.png", dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 6.5))
    _heading(fig, "Доля вернувшихся покупателей в активной базе", "Покупали в текущем месяце и хотя бы раз в предыдущие месяцы наблюдения")
    _bars(ax, x, monthly["returning_customer_share_pct"], partial)
    _base(ax, labels)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.0f}%"))
    ax.set_ylabel("Доля активных покупателей с известным ID")
    ax.set_ylim(0, 100)
    _footnote(fig, "Декабрь 2010 равен 0% по определению: более ранние покупки вне окна не видны.")
    fig.subplots_adjust(left=.08, right=.98, top=.80, bottom=.22)
    fig.savefig(out / "03_repeat_customers.png", dpi=170)
    plt.close(fig)
