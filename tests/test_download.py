import io
import json

import pytest

from pipeline import download


def test_weather_url_covers_whole_month():
    url = download.weather_url("2024-02")
    assert "start_date=2024-02-01" in url
    assert "end_date=2024-02-29" in url


def test_existing_file_is_not_downloaded_again(tmp_path, monkeypatch):
    calls = []

    def fake_fetch(url):
        calls.append(url)
        return io.BytesIO(b"data")

    monkeypatch.setattr(download, "fetch", fake_fetch)
    path = tmp_path / "trips" / "file.parquet"
    download.download_file("http://example.test", path)
    download.download_file("http://example.test", path)
    assert path.read_bytes() == b"data"
    assert len(calls) == 1


def test_failed_download_leaves_no_file(tmp_path, monkeypatch):
    def broken_fetch(url):
        raise OSError("no network")

    monkeypatch.setattr(download, "fetch", broken_fetch)
    path = tmp_path / "file.parquet"
    with pytest.raises(OSError):
        download.download_file("http://example.test", path)
    assert not path.exists()


def test_weather_is_saved_as_csv(tmp_path, monkeypatch):
    hourly = {"time": ["2024-01-01T00:00"]}
    hourly.update({field: [1.5] for field in download.WEATHER_FIELDS})
    body = json.dumps({"hourly": hourly}).encode()
    monkeypatch.setattr(download, "fetch", lambda url: io.BytesIO(body))
    path = tmp_path / "weather.csv"
    download.download_weather("2024-01", path)
    assert path.read_text().splitlines() == [
        "time,temperature_2m,precipitation,snowfall,wind_speed_10m",
        "2024-01-01T00:00,1.5,1.5,1.5,1.5",
    ]
