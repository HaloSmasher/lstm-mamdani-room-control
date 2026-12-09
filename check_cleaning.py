"""Count duplicate and incomplete rows in the apartment CSV.

Prints raw rows, duplicate room-time rows, rows missing occupancy or
indoor temperature, rows removed by both steps, that share as a percent,
and how many steps are not exactly 15 minutes apart. Does not rewrite the file.
"""

import pandas as pd

df = pd.read_csv("data/apartment_iot_12m.csv")
df["timestamp"] = pd.to_datetime(df["timestamp"])

n_raw = len(df)

n_dup = df.duplicated(subset=["room_id", "timestamp"]).sum()
df = df.drop_duplicates(subset=["room_id", "timestamp"], keep="first")

cols = ["occupancy", "t_indoor"]
n_miss = df[cols].isna().any(axis=1).sum()
df = df.dropna(subset=cols)

n_removed = n_raw - len(df)
pct = 100 * n_removed / n_raw
print(n_raw, n_dup, n_miss, n_removed, round(pct, 2))

gaps = (
    df.sort_values(["room_id", "timestamp"])
    .groupby("room_id")["timestamp"]
    .diff()
    .dropna()
)
n_gaps = (gaps != pd.Timedelta(minutes=15)).sum()
print("gaps:", n_gaps)
