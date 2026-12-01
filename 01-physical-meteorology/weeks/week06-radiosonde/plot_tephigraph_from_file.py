import io
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import metpy.calc as mpcalc
from metpy.plots import SkewT
from metpy.units import units
from pathlib import Path
from datetime import datetime

DATA_DIR = Path(__file__).parent / "data"
FILES = {
    "2024-11-20": "nov20.txt",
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

    lcl_p, _  = mpcalc.lcl(p[0], T[0], Td[0])
    parcel     = mpcalc.parcel_profile(p, T[0], Td[0]).to("degC")
    cape, cin  = mpcalc.cape_cin(p, T, Td, parcel)

    return {
        "p": p, "T": T, "Td": Td,
        "parcel": parcel,
        "lcl_p": lcl_p,
        "CAPE": cape.m,
        "CIN": cin.m,
        "theta_e": df["THTE"].iloc[0],
    }


def main():
    dates, indices, rows = [], [], []
    for date_str, filename in FILES.items():
        filepath = DATA_DIR / filename
        if not filepath.exists():
            print(f"Missing: {filepath}, skipping.")
            continue
        print(f"Loading {filename} ...")
        df = load_sounding_txt(filepath)
        idx = extract_indices(df)
        dates.append(datetime.strptime(date_str, "%Y-%m-%d"))
        indices.append(idx)
        rows.append({"date": dates[-1], "CAPE": idx["CAPE"], "CIN": idx["CIN"], "theta_e": idx["theta_e"]})

    ts = pd.DataFrame(rows).set_index("date").sort_index()
    bert = datetime(2024, 11, 24)
    n = len(dates)

    # --- Figure 1: Tephigrams 2 per row ---
    ncols = 2
    nrows = (n + ncols - 1) // ncols
    fig1 = plt.figure(figsize=(ncols * 5, nrows * 5))
    fig1.suptitle("Storm Bert — Daily Tephigrams (Valentia Obs, 00Z)",
                  fontsize=13, fontweight="bold")

    for i, (date, idx) in enumerate(zip(dates, indices)):
        skew = SkewT(fig1, subplot=(nrows, ncols, i + 1), rotation=45)
        p, T, Td, parcel = idx["p"], idx["T"], idx["Td"], idx["parcel"]
        lcl_p = idx["lcl_p"]

        skew.plot(p, T,      "r",   linewidth=1.5)
        skew.plot(p, Td,     "g",   linewidth=1.5)
        skew.plot(p, parcel, "k--", linewidth=1.0)
        skew.plot(lcl_p, mpcalc.lcl(p[0], T[0], Td[0])[1],
                  "ko", markerfacecolor="gold", markersize=5)
        skew.shade_cape(p, T, parcel)
        skew.shade_cin(p, T, parcel, Td)
        skew.plot_dry_adiabats(colors="orange", alpha=0.2, linewidth=0.5)
        skew.plot_moist_adiabats(colors="green", alpha=0.2, linewidth=0.5)

        skew.ax.set_ylim(1020, 500)
        skew.ax.set_xlim(-20, 20)
        skew.ax.set_title(
            f"{date.strftime('%d %b')}\nCAPE={idx['CAPE']:.0f} | CIN={idx['CIN']:.0f}",
            fontsize=9, fontweight="bold",
            color="darkred" if date == bert else "black"
        )

    fig1.tight_layout()
    fig1.savefig(Path(__file__).parent / "figures" / "storm_bert_tephigrams.png", dpi=200)
    print("Saved to storm_bert_tephigrams.png")

    # --- Figure 2: CAPE / CIN bar chart ---
    fig2, ax_bar = plt.subplots(figsize=(10, 5))
    fig2.suptitle("Storm Bert — CAPE & CIN (Valentia Obs, 00Z)",
                  fontsize=13, fontweight="bold")

    ax_bar.bar(ts.index, ts["CAPE"], width=0.3, color="red",  alpha=0.7, label="CAPE (J/kg)")
    ax_bar.bar(ts.index, ts["CIN"],  width=0.3, color="blue", alpha=0.7, label="CIN (J/kg)")
    ax_bar.axvline(bert, color="k", linestyle="--", alpha=0.6, label="Storm Bert landfall")
    ax_bar.axhline(0, color="k", linewidth=0.8)
    ax_bar.set_ylabel("Energy (J/kg)", fontsize=11)
    ax_bar.set_xlabel("Date (Nov 2024)", fontsize=11)
    ax_bar.legend(fontsize=10, loc="upper left")
    ax_bar.grid(True, linestyle=":", alpha=0.5)
    ax_bar.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))

    fig2.tight_layout()
    fig2.savefig(Path(__file__).parent / "figures" / "storm_bert_cape_cin.png", dpi=200)
    print("Saved to storm_bert_cape_cin.png")

    plt.show()


if __name__ == "__main__":
    main()