"""Extra public Binance data: BTCUSDT perpetual funding rate (from 2019-09), ETHUSDT spot 1h klines,
and BTCUSDT futures metrics (open interest, long/short ratios; 5-minute, from 2021-12)."""
import datetime as dt, os, urllib.request
from concurrent.futures import ThreadPoolExecutor
R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "raw")
B = "https://data.binance.vision/data"
jobs = []
for y in range(2017, 2027):
    for m in range(1, 13):
        if dt.date(y, m, 1) > dt.date(2026, 11, 1): break
        jobs.append((f"{B}/spot/monthly/klines/ETHUSDT/1h/ETHUSDT-1h-{y}-{m:02d}.zip", f"{R}/eth/ETHUSDT-1h-{y}-{m:02d}.zip"))
        jobs.append((f"{B}/futures/um/monthly/fundingRate/BTCUSDT/BTCUSDT-fundingRate-{y}-{m:02d}.zip", f"{R}/funding/BTCUSDT-fundingRate-{y}-{m:02d}.zip"))
d = dt.date(2021, 12, 1)
while d <= dt.date(2026, 12, 4):
    jobs.append((f"{B}/futures/um/daily/metrics/BTCUSDT/BTCUSDT-metrics-{d}.zip", f"{R}/metrics/BTCUSDT-metrics-{d}.zip")); d += dt.timedelta(1)
d = dt.date(2026, 11, 1)
while d <= dt.date(2026, 12, 4):
    jobs.append((f"{B}/spot/daily/klines/ETHUSDT/1h/ETHUSDT-1h-{d}.zip", f"{R}/eth/daily/ETHUSDT-1h-{d}.zip")); d += dt.timedelta(1)
for sub in ["eth/daily", "funding", "metrics"]: os.makedirs(f"{R}/{sub}", exist_ok=True)
def get(j):
    u, p = j
    if os.path.exists(p): return 1
    try: urllib.request.urlretrieve(u, p); return 1
    except Exception: return 0
with ThreadPoolExecutor(8) as ex: print(sum(ex.map(get, jobs)), "of", len(jobs))
