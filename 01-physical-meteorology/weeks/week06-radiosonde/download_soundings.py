import io
import re
import ssl
import time
import urllib.request
import pandas as pd
from datetime import datetime, timedelta

STATION_ID = "03953"
START_DATE = datetime(2024, 11, 20)
END_DATE   = datetime(2024, 11, 26)
HOURS      = ["00:00:00", "12:00:00"]   # soundings are twice daily

def fetch_sounding(station_id, date_str, retries=5, wait=10):
    encoded_date = date_str.replace(" ", "%20")
    url = f"https://weather.uwyo.edu/wsgi/sounding?datetime={encoded_date}&id={station_id}&type=TEXT:LIST"
    ssl_context = ssl._create_unverified_context()

    for attempt in range(1, retries + 1):
        print(f"  Attempt {attempt}/{retries}: {date_str}")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, context=ssl_context, timeout=15) as resp:
                html = resp.read().decode("utf-8")

            match = re.search(r"<PRE>(.*?)</PRE>", html, re.DOTALL | re.IGNORECASE)
            if not match:
                raise ValueError("No tabular data found in response.")

            raw = match.group(1).strip()
            lines = raw.splitlines()
            data_lines = [l for l in lines[5:] if l.strip() and not l.startswith("Station")]

            df = pd.read_fwf(
                io.StringIO("\n".join(data_lines)),
                widths=[7]*11,
                names=["PRES","HGHT","TEMP","DWPT","RELH","MIXR","DRCT","SKNT","THTA","THTE","THTV"]
            )
            df = df.apply(pd.to_numeric, errors="coerce").dropna(subset=["PRES","TEMP","DWPT"])
            df.insert(0, "DATETIME", date_str)
            print(f"  OK — {len(df)} levels")
            return df

        except Exception as e:
            print(f"  Failed: {e}")
            if attempt < retries:
                time.sleep(wait)

    print(f"  All retries exhausted for {date_str}, skipping.")
    return None


def main():
    all_frames = []
    current = START_DATE

    while current <= END_DATE:
        for hour in HOURS:
            date_str = current.strftime("%Y-%m-%d") + " " + hour
            print(f"\nFetching {date_str} ...")
            df = fetch_sounding(STATION_ID, date_str)
            if df is not None:
                all_frames.append(df)
            time.sleep(2)   # polite delay between requests
        current += timedelta(days=1)

    if all_frames:
        combined = pd.concat(all_frames, ignore_index=True)
        out_file = f"soundings_{STATION_ID}_nov20_26_2024.csv"
        combined.to_csv(out_file, index=False)
        print(f"\nSaved {len(combined)} rows to {out_file}")
    else:
        print("\nNo data downloaded.")

if __name__ == "__main__":
    main()