import pandas as pd
import pytest

import data


def test_load_cleans_duplicates_and_offsets(tmp_path):
    csv = tmp_path / "x.csv"
    csv.write_text(
        "https://www.CryptoDataDownload.com\n"
        "Unix,Date,Symbol,Open,High,Low,Close,Volume BTC,Volume USDT,tradecount\n"
        "3,2020-01-01 03:00:00,BTCUSDT,4,5,3,4,1,4,1\n"
        "2,2020-01-01 01:28:14.789,BTCUSDT,2,3,1,2,1,2,1\n"
        "1,2020-01-01 00:00:00,BTCUSDT,1,2,0.5,1,1,1,1\n"
        "1,2020-01-01 00:00:00,BTCUSDT,1,2,0.5,1,1,1,1\n")
    df = data.load_ohlcv(csv)
    assert list(df.index.strftime("%H")) == ["00", "01", "03"]
    assert list(df["gap_h"]) == [1, 1, 2]
    assert df.attrs["cleaning"]["duplicates_dropped"] == 1
    assert df.attrs["cleaning"]["missing_hours"] == 1


def test_real_file_rows():
    df = data.load_ohlcv()
    assert len(df) == 75_082
    assert df.index[0] == pd.Timestamp("2017-08-17 04:00") and df.index[-1] == pd.Timestamp("2026-04-26 23:00")
    c = df.attrs["cleaning"]
    assert (c["raw_rows"], c["duplicates_dropped"], c["missing_hours"]) == (75_588, 506, 1_114)


def test_load_rejects_duplicate_hour_with_different_close(tmp_path):
    csv = tmp_path / "x.csv"
    csv.write_text(
        "https://www.CryptoDataDownload.com\n"
        "Unix,Date,Symbol,Open,High,Low,Close,Volume BTC,Volume USDT,tradecount\n"
        "2,2020-01-01 00:00:00,BTCUSDT,1,2,0.5,1.5,1,1,1\n"
        "1,2020-01-01 00:00:00,BTCUSDT,1,2,0.5,1,1,1,1\n")
    with pytest.raises(ValueError, match="OHLC distinto"):
        data.load_ohlcv(csv)
