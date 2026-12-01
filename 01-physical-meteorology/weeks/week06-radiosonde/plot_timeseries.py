import io
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import metpy.calc as mpcalc
from metpy.units import units
from pathlib import Path
from datetime import datetime

DATA_DIR = Path(__file__).parent / "data"
FILES = {
    "2024-11-21": "nov21.txt",
    "2024-11-22": "nov22.txt",
    "2024-11-23": "nov23.txt",
    "2024-11-24": "nov24.txt",
    "2024-11-25": "nov25.txt",
    "2024-11-26": "nov26.txt",
    "2024-11-27": "nov27.txt",
}


def load_sounding_txt(filepath):
    with open(filepath, "r") as f:
        lines = f.readlines()
    data_lines = [l for l in lines if l.strip() and l.strip()[0].lstrip("-").isdigit()]
    df = pd.read_fwf(
        io.StringIO("".join(data_lines)),
        widths=[7]*11,
        names=["PRES","HGHT","TEMP","DWPT","RELH","MIXR","DRCT","SPED","THTA","THTE","THTV"]
    )
    df = df.apply(pd.to_numeric, errors="coerce").dropna(subset=["PRES","TEMP","DWPT"])
    if "SKNT" not in df.columns:
        df["SKNT"] = df["SPED"] * 1.94384
    return df


def extract_indices(df):
    p  = df["PRES"].values * units.hPa
    T  = df["TEMP"].values * units.degC
    Td = df["DWPT"].values * units.degC

    lcl_p, _   = mpcalc.lcl(p[0], T[0], Td[0])
    parcel      = mpcalc.parcel_profile(p, T[0], Td[0]).to("degC")
    Tw          = mpcalc.wet_bulb_temperature(p, T, Td).to("degC")
    theta_w     = mpcalc.wet_bulb_potential_temperature(p, T, Td).to("degC")
    cape, cin   = mpcalc.cape_cin(p, T, Td, parcel)

    try:
        lfc_p, _  = mpcalc.lfc(p, T, Td)
        lfc_val   = lfc_p.m
    except Exception:
        lfc_val   = float("nan")

    try:
        el_p, _   = mpcalc.el(p, T, Td)
        el_val    = el_p.m
    except Exception:
        el_val    = float("nan")

    return {
        "T_sfc"   : T[0].m,
        "Td_sfc"  : Td[0].m,
        "Tw_sfc"  : Tw[0].m,
        "theta"   : df["THTA"].iloc[0],
        "theta_w" : theta_w[0].m,
        "theta_e" : df["THTE"].iloc[0],
        "LCL_hPa" : lcl_p.m,
        "LFC_hPa" : lfc_val,
        "EL_hPa"  : el_val,
        "CAPE"    : cape.m,
        "CIN"     : cin.m,
    }


def main():
    rows = []
    for date_str, filename in FILES.items():
        filepath = DATA_DIR / filename
        if not filepath.exists():
            print(f"Missing: {filepath}, skipping.")
            continue
        print(f"Processing {filename} ...")
        df = load_sounding_txt(filepath)
        row = extract_indices(df)
        row["date"] = datetime.strptime(date_str, "%Y-%m-%d")
        rows.append(row)

    ts = pd.DataFrame(rows).set_index("date").sort_index()
    print("\nSummary table:")
    print(ts.to_string())

    # Storm Bert landfall reference line
    bert = datetime(2024, 11, 24)

    fig, axes = plt.subplots(2, 1, figsize=(12, 14), sharex=True)
    fig.suptitle("Storm Bert — Radiosonde Indices (Valentia Obs, 00Z)",
                 fontsize=14, fontweight="bold")

   
    # Panel 3: LCL / LFC / EL pressures (inverted — lower pressure = higher altitude)
    ax = axes[0]
    ax.plot(ts.index, ts["LCL_hPa"], "c-^", label="LCL")
    ax.plot(ts.index, ts["LFC_hPa"], "y-^", label="LFC")
    ax.plot(ts.index, ts["EL_hPa"],  "k-^", label="EL")
    ax.axvline(bert, color="k", linestyle="--", alpha=0.5)
    ax.invert_yaxis()
    ax.set_ylabel("Pressure (hPa) ↑ altitude")
    ax.legend(fontsize=8)
    ax.grid(True, linestyle=":", alpha=0.5)

    # Panel 4: CAPE and CIN
    ax = axes[1]
    ax.bar(ts.index, ts["CAPE"], width=0.3, color="red",  alpha=0.7, label="CAPE (J/kg)")
    ax.bar(ts.index, ts["CIN"],  width=0.3, color="blue", alpha=0.7, label="CIN (J/kg)")
    ax.axvline(bert, color="k", linestyle="--", alpha=0.5)
    ax.axhline(0, color="k", linewidth=0.8)
    ax.set_ylabel("Energy (J/kg)")
    ax.legend(fontsize=8)
    ax.grid(True, linestyle=":", alpha=0.5)

    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    plt.xlabel("Date (Nov 2024)")
    plt.tight_layout()
    plt.savefig(Path(__file__).parent / "figures" / "storm_bert_timeseries.png", dpi=300)
    print("\nSaved to storm_bert_timeseries.png")
    plt.show()


if __name__ == "__main__":
    main()