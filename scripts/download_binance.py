"""Download Binance BTCUSDT 1h spot klines (public, no key) into raw/binance/.

The repository already ships these zips; run this only to refresh or extend them.
Monthly files: data.binance.vision/data/spot/monthly/klines/BTCUSDT/1h/
Daily files (current month): data.binance.vision/data/spot/daily/klines/BTCUSDT/1h/
"""
import datetime as dt
import os
import urllib.request

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "raw", "binance")
BASE = "https://data.binance.vision/data/spot"
END = dt.date(2026, 12, 4)  # last day used in the paper


def get(url, path):
    if os.path.exists(path):
        return
    try:
        urllib.request.urlretrieve(url, path)
        print("ok", os.path.basename(path))
    except Exception:
        pass  # month not published (yet)


os.makedirs(os.path.join(ROOT, "daily"), exist_ok=True)
for y in range(2017, END.year + 1):
    for m in range(1, 13):
        if dt.date(y, m, 1) > END:
            break
        f = f"BTCUSDT-1h-{y}-{m:02d}.zip"
        get(f"{BASE}/monthly/klines/BTCUSDT/1h/{f}", os.path.join(ROOT, f))
d = dt.date(END.year, END.month - 1 if END.month > 1 else 12, 1)  # the last month may only exist as daily files
while d <= END:
    if not os.path.exists(os.path.join(ROOT, f"BTCUSDT-1h-{d.year}-{d.month:02d}.zip")):
        f = f"BTCUSDT-1h-{d}.zip"
        get(f"{BASE}/daily/klines/BTCUSDT/1h/{f}", os.path.join(ROOT, "daily", f))
    d += dt.timedelta(days=1)
