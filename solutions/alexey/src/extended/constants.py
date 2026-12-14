from src.common import MIN as MINUTE_MS, ROOT, read
LOOKBACK=64
TF_MINUTES={"1m":1,"5m":5,"15m":15,"1h":60,"4h":240,"1D":1440}
CONFIG=read(ROOT/"configs/extended.json")
