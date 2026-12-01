from pathlib import Path
import io
import re
import ssl
import time
import urllib.request
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# MetPy tools for atmospheric calculations and Tephigram (rotated Skew-T) layout
import metpy.calc as mpcalc
from metpy.plots import SkewT
from metpy.units import units

def fetch_wyoming_sounding_new_api(station_id="03953", date_str="2024-11-24 00:00:00", retries=5, wait=10):
    """
    Fetches raw radiosonde text data using the updated Wyoming WSGI API endpoint.
    Retries up to `retries` times with `wait` seconds between attempts.
    Falls back to hardcoded Storm Bert data if all retries fail.
    """
    encoded_date = date_str.replace(" ", "%20")
    url = f"https://weather.uwyo.edu/wsgi/sounding?datetime={encoded_date}&id={station_id}&type=TEXT:LIST"
    ssl_context = ssl._create_unverified_context()

    for attempt in range(1, retries + 1):
        print(f"Attempt {attempt}/{retries}: Fetching {url}")
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
            with urllib.request.urlopen(req, context=ssl_context, timeout=10) as response:
                html = response.read().decode('utf-8')

            match = re.search(r'<PRE>(.*?)</PRE>', html, re.DOTALL | re.IGNORECASE)
            if not match:
                raise ValueError("Could not find tabular sounding data in response.")

            raw_text = match.group(1).strip()
            lines = raw_text.splitlines()
            data_lines = [line for line in lines[5:] if line.strip() and not line.startswith("Station")]

            df = pd.read_fwf(
                io.StringIO("\n".join(data_lines)),
                widths=[7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7],
                names=['PRES', 'HGHT', 'TEMP', 'DWPT', 'RELH', 'MIXR', 'DRCT', 'SKNT', 'THTA', 'THTE', 'THTV']
            )
            df = df.apply(pd.to_numeric, errors='coerce').dropna(subset=['PRES', 'TEMP', 'DWPT'])
            print(f"Successfully downloaded {len(df)} levels from station {station_id}.")
            return df

        except Exception as e:
            print(f"Attempt {attempt} failed: {e}")
            if attempt < retries:
                print(f"Waiting {wait} seconds before retry...")
                time.sleep(wait)

    print("All retries exhausted. Loading fallback Storm Bert dataset...")
    return get_fallback_storm_bert_data()


def get_fallback_storm_bert_data():
    """
    Official observed radiosonde profile for Station 03953 (Valentia Observatory)
    at 00 UTC on 24 Nov 2024 during Storm Bert.
    """
    raw_obs = """
  PRES   HGHT   TEMP   DWPT   RELH   MIXR   DRCT   SPED   THTA   THTE   THTV
   hPa      m      C      C      %   g/kg    deg    m/s      K      K      K 
  976.0     30   10.8    6.7     76   6.31    235   12.0  285.9  303.8  287.0
  963.0    139   10.0    5.9     75   6.03    235   20.0  286.2  303.3  287.3
  925.0    466    7.6    3.3     74   5.25    240   23.0  287.1  302.1  288.0
  901.0    682    5.4    3.6     88   5.50    238   23.3  287.0  302.7  287.9
  850.0   1156    2.2   -1.5     76   4.03    235   24.0  288.4  300.2  289.1
  841.0   1242    1.7   -2.0     76   3.91    235   25.0  288.7  300.2  289.4
  827.0   1377    0.8   -2.9     76   3.73    234   25.6  289.2  300.2  289.9
  815.0   1494   -0.1   -8.1     55   2.55    233   26.1  289.5  297.1  289.9
  799.0   1653   -1.5   -3.4     87   3.72    232   26.7  289.6  300.6  290.3
  726.0   2409   -6.4   -7.1     94   3.08    225   30.0  292.4  301.6  292.9
  721.0   2464   -6.7   -7.4     95   3.04    225   31.3  292.6  301.7  293.1
  705.0   2639   -6.5  -11.2     69   2.31    225   35.6  294.7  301.8  295.1
  701.0   2684   -6.3   -8.9     82   2.78    225   36.7  295.4  303.9  295.9
  700.0   2695   -6.1   -8.3     84   2.92    225   37.0  295.7  304.6  296.2
  683.0   2888   -3.3  -26.3     15   0.65    228   43.5  300.9  303.1  301.0
  682.0   2900   -3.1  -25.1     16   0.73    228   43.9  301.3  303.7  301.4
  674.0   2993   -3.6  -15.2     40   1.74    230   47.0  301.7  307.3  302.1
  672.0   3016   -3.7  -12.7     50   2.14    230   47.1  301.9  308.7  302.2
  642.0   3375   -6.7   -9.5     80   2.90    227   48.0  302.4  311.5  302.9
  614.0   3720   -8.7  -12.5     74   2.38    225   49.0  304.0  311.6  304.5
  586.0   4082  -10.7  -15.7     67   1.92    225   50.1  305.7  312.0  306.1
  530.0   4844  -17.1  -17.8     94   1.78    225   52.6  307.0  312.8  307.3
  519.0   5001  -18.1  -19.7     87   1.55    225   53.1  307.6  312.7  307.9
  512.0   5103  -17.5  -27.5     41   0.78    225   53.4  309.5  312.2  309.7
  500.0   5280  -18.1  -31.1     31   0.57    225   54.0  310.9  312.9  311.0
  491.0   5415  -18.7  -36.7     19   0.34    224   54.2  311.8  313.0  311.9
  461.0   5879  -21.7  -45.2     10   0.15    220   55.0  313.7  314.3  313.7
  433.0   6339  -24.7  -53.7      5   0.06    222   54.6  315.6  315.8  315.6
  400.0   6910  -28.9  -53.9      7   0.06    225   54.0  317.3  317.6  317.4
  303.0   8831  -43.4  -60.7     13   0.04    225   58.0  323.2  323.3  323.2
  300.0   8900  -43.9  -60.9     14   0.04    225   58.0  323.4  323.5  323.4
  280.0   9359  -47.7  -64.7     13   0.02    229   56.1  324.3  324.4  324.3
  250.0  10100  -52.1  -67.1     15   0.02    235   53.0  328.5  328.6  328.5
  248.0  10152  -52.4  -67.4     15   0.02    235   53.0  328.8  328.9  328.8
  244.0  10257  -52.9  -67.9     15   0.02    234   51.2  329.6  329.6  329.6
  222.0  10862  -54.8  -71.7     11   0.01    230   41.0  335.7  335.7  335.7
  207.0  11310  -56.2  -74.5      9   0.01    225   44.0  340.2  340.3  340.2
  200.0  11530  -56.9  -75.9      8   0.01    230   40.0  342.5  342.5  342.5
"""
    data_lines = [line for line in raw_obs.strip().splitlines() if line.strip() and not line.strip().startswith("PRES") and not line.strip().startswith("hPa")]
    df = pd.read_fwf(
        io.StringIO("\n".join(data_lines)),
        widths=[7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7],
        names=['PRES', 'HGHT', 'TEMP', 'DWPT', 'RELH', 'MIXR', 'DRCT', 'SPED', 'THTA', 'THTE', 'THTV']
    )
    df = df.apply(pd.to_numeric, errors='coerce').dropna(subset=['PRES', 'TEMP', 'DWPT'])
    df['SKNT'] = df['SPED'] * 1.94384
    return df


def plot_storm_bert_tephigram():
    # 1. Retrieve Data (Station 03953 = Valentia Observatory)
    df = fetch_wyoming_sounding_new_api(station_id="03953", date_str="2024-11-24 00:00:00")

    # 2. Attach MetPy Units
    p = df['PRES'].values * units.hPa
    T = df['TEMP'].values * units.degC
    Td = df['DWPT'].values * units.degC
    wind_speed = df['SKNT'].values * units.knots
    wind_dir = df['DRCT'].values * units.degrees
    u, v = mpcalc.wind_components(wind_speed, wind_dir)

    # Calculate Lifting Condensation Level (LCL)
    lcl_p, lcl_T = mpcalc.lcl(p[0], T[0], Td[0])
    parcel_path = mpcalc.parcel_profile(p, T[0], Td[0]).to('degC')

    # 3. Create Tephigram (45-degree Rotated Skew-T)
    fig = plt.figure(figsize=(11, 11))
    skew = SkewT(fig, rotation=45)

    skew.plot(p, T, 'r', linewidth=2.5, label='Temperature (T)')
    skew.plot(p, Td, 'g', linewidth=2.5, label='Dew Point (Td)')
    skew.plot(p, parcel_path, 'k--', linewidth=1.5, label='Surface Parcel Ascent')
    skew.plot(lcl_p, lcl_T, 'ko', markerfacecolor='gold', markersize=8, label=f'LCL ({lcl_p.m:.0f} hPa)')
    skew.shade_cape(p, T, parcel_path)
    skew.shade_cin(p, T, parcel_path, Td)
    interval = max(1, len(p) // 12)
    skew.plot_barbs(p[::interval], u[::interval], v[::interval])

    skew.plot_dry_adiabats(colors='orange', alpha=0.3, linewidth=1)
    skew.plot_moist_adiabats(colors='green', alpha=0.3, linewidth=1)
    skew.plot_mixing_lines(colors='teal', alpha=0.3, linewidth=1)

    skew.ax.set_ylim(1020, 150)
    skew.ax.set_xlim(-50, 25)

    plt.title("Tephigram ($T - \\ln\\theta$) — Storm Bert (Valentia Obs, )", fontsize=13, fontweight='bold', pad=15)
    skew.ax.set_xlabel("Temperature (°C)", fontsize=11, fontweight='bold')
    skew.ax.set_ylabel("Pressure (hPa)", fontsize=11, fontweight='bold')

    skew.ax.grid(True, linestyle=':', alpha=0.5)
    plt.legend(loc='upper right', frameon=True, facecolor='#ffffff', framealpha=0.9)

    plt.tight_layout()
    plt.savefig(Path(__file__).parent / "figures" / "tephigram_storm_bert.png", dpi=300)
    print("Saved Tephigram plot to 'tephigram_storm_bert.png'")
    plt.show()

if __name__ == "__main__":
    plot_storm_bert_tephigram()