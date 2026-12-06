"""Разбиение снимков объявлений по датам и идентификаторам."""
from random import Random

import pandas as pd

PERIODS = {"train": "2026-03", "validation": "2026-06", "test": "2026-09"}
WEIGHTS = {"2026-03": 3, "2026-06": 1, "2026-09": 1}


def split_listings(frame):
    """Возвращает три выборки, между которыми listing_id не пересекаются."""
    data = frame.dropna(subset=["price", "listing_id"]).copy()
    data["_month"] = pd.to_datetime(data["snapshot_date"], errors="raise").dt.strftime("%Y-%m")
    data = data[data["_month"].isin(PERIODS.values())]

    months_by_listing = data.groupby("listing_id")["_month"].agg(
        lambda months: sorted(set(months))
    )
    rng = Random(42)
    # Повторяющееся объявление оставляем в одном из его снимков.
    month_by_listing = months_by_listing.map(
        lambda months: rng.choices(months, weights=[WEIGHTS[month] for month in months])[0]
    )
    selected = data[data["_month"].eq(data["listing_id"].map(month_by_listing))]
    parts = {
        name: selected.loc[selected["_month"].eq(month)].drop(columns="_month")
        for name, month in PERIODS.items()
    }
    small_parts = [name for name, part in parts.items() if len(part) < 2]
    if small_parts:
        raise ValueError(f"Недостаточно строк для оценки: {', '.join(small_parts)}")
    return parts
