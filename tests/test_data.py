from io import BytesIO
from unittest.mock import Mock

import pandas as pd

from data_split import PERIODS, split_listings
import train


def test_read_listings(monkeypatch):
    body = BytesIO(b"listing_id,price\n001,95\n")
    client = Mock()
    client.get_object.return_value = {"Body": body}
    monkeypatch.setattr(train.boto3, "client", Mock(return_value=client))
    monkeypatch.setenv("S3_BUCKET", "fixture-bucket")
    monkeypatch.setenv("S3_KEY", "listings.csv")

    frame = train.read_listings()

    client.get_object.assert_called_once_with(Bucket="fixture-bucket", Key="listings.csv")
    assert frame.to_dict("records") == [{"listing_id": "001", "price": 95}]
    assert body.closed


def test_split_listings_has_no_id_overlap():
    frame = pd.DataFrame(
        [(f"{month}-{i}", month + "-01", 100) for month in PERIODS.values() for i in range(2)]
        + [("repeated", month + "-01", 120) for month in PERIODS.values()]
        + [("missing-price", "2026-03-01", None)],
        columns=["listing_id", "snapshot_date", "price"],
    )

    parts = split_listings(frame)
    for name, month in PERIODS.items():
        assert parts[name]["snapshot_date"].str.startswith(month).all()
    ids = pd.concat(parts.values())["listing_id"]
    assert ids.is_unique
    assert len(ids) == 7
    assert "missing-price" not in set(ids)
