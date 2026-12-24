"""Create the three extra UrbanEV overview figures.

Place the UrbanEV CSV files in ``data/`` and run this script from any folder.
Optionally pass a different input folder with ``--data-dir``. PNGs are written
to ``results/``. Zero occupancy is treated as a valid observed value.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data",
                    help="Folder containing occupancy, price, weather, and zone CSV files")
args = parser.parse_args()
BASE = args.data_dir
ZONE_FILE = BASE / "zone-information.csv"
OUT = PROJECT_ROOT / "results"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":10, "axes.titlesize":12,
                     "axes.labelsize":9, "figure.facecolor":"white", "axes.facecolor":"#fbfcfe"})

occ_df = pd.read_csv(BASE / "occupancy.csv", parse_dates=["time"])
occ_cols = [c for c in occ_df.columns if c != "time"]
occ = occ_df.set_index("time")[occ_cols].apply(pd.to_numeric, errors="coerce")
other_tables = {
    "e_price.csv": pd.read_csv(BASE / "e_price.csv"),
    "s_price.csv": pd.read_csv(BASE / "s_price.csv"),
    "weather_central.csv": pd.read_csv(BASE / "weather_central.csv"),
}
zone = pd.read_csv(ZONE_FILE)
zone["TAZID"] = zone["TAZID"].astype(str)
capacity = zone.set_index("TAZID")["charge_count"].reindex(occ_cols)

# 1) A strong opening visual: scale, temporal rhythm, and regional variation.
daily_mean = occ.resample("D").mean().mean(axis=1)
hour_mean = occ.groupby(occ.index.hour).mean().mean(axis=1)
zone_mean = occ.mean(axis=0).sort_values(ascending=False)
fig, ax = plt.subplots(2, 2, figsize=(13.2, 7.4), constrained_layout=True)
fig.suptitle("UrbanEV verisine hızlı bakış", fontsize=18, fontweight="bold", color="#173b57")
ax[0,0].plot(daily_mean.index, daily_mean.values, color="#176b87", lw=1.8)
ax[0,0].fill_between(daily_mean.index, daily_mean.values, color="#9bc9d6", alpha=.25)
ax[0,0].set(title="Günlük ortalama dolu nokta", ylabel="Bölge başına dolu nokta", xlabel="Tarih")
ax[0,0].grid(alpha=.2)
ax[0,1].plot(hour_mean.index, hour_mean.values, color="#e07a5f", marker="o", ms=3.5, lw=1.7)
ax[0,1].set(title="Günün saatine göre ortalama", ylabel="Bölge başına dolu nokta", xlabel="Saat")
ax[0,1].set_xticks(range(0,24,3)); ax[0,1].grid(alpha=.2)
top = zone_mean.head(10).sort_values()
ax[1,0].barh(top.index, top.values, color="#3a7d68")
ax[1,0].set(title="Ortalaması en yüksek 10 bölge", xlabel="Dolu nokta sayısı", ylabel="Bölge")
ax[1,0].grid(axis="x", alpha=.2)
bot = zone_mean.tail(10).sort_values(ascending=False)
ax[1,1].barh(bot.index, bot.values, color="#d79b45")
ax[1,1].set(title="Ortalaması en düşük 10 bölge", xlabel="Dolu nokta sayısı", ylabel="Bölge")
ax[1,1].grid(axis="x", alpha=.2)
fig.savefig(OUT / "01_dataset_overview.png", dpi=190, bbox_inches="tight")
plt.close(fig)

# 2) Data-quality card plus the unusual zero-heavy dates.
duplicate_hours = int(occ_df["time"].duplicated().sum())
missing = int(occ.isna().sum().sum()) + sum(int(t.isna().sum().sum()) for t in other_tables.values())
duplicate_hours += sum(int(t.iloc[:, 0].duplicated().sum()) for t in other_tables.values())
negative = int((occ < 0).sum().sum())
over_capacity = int(occ.gt(capacity, axis="columns").sum().sum())
zero_pct = occ.eq(0).resample("D").mean().mean(axis=1) * 100
flagged = zero_pct[zero_pct >= 15]
fig = plt.figure(figsize=(13.2, 6.4), constrained_layout=True)
gs = fig.add_gridspec(2, 4, height_ratios=[1.0, 1.65])
fig.suptitle("Veri kalitesi ve olağandışı sıfır doluluk günleri", fontsize=17, fontweight="bold", color="#173b57")
metrics = [("Eksik hücre", missing), ("Tekrarlı saat", duplicate_hours),
           ("Negatif doluluk", negative), ("Kapasite aşımı", over_capacity)]
for i,(label,val) in enumerate(metrics):
    a = fig.add_subplot(gs[0,i]); a.axis("off")
    box = FancyBboxPatch((.04,.1),.92,.78,boxstyle="round,pad=.025,rounding_size=.06",
                         transform=a.transAxes,facecolor="#e7f3ed" if val==0 else "#fde9e7",
                         edgecolor="#438a69" if val==0 else "#c65b4b",linewidth=1.4)
    a.add_patch(box); a.text(.5,.59,str(val),ha="center",va="center",fontsize=23,fontweight="bold",
                             color="#246448" if val==0 else "#9c3428",transform=a.transAxes)
    a.text(.5,.28,label,ha="center",va="center",fontsize=9,color="#283b4a",transform=a.transAxes)
a = fig.add_subplot(gs[1,:])
a.plot(zero_pct.index,zero_pct.values,color="#176b87",lw=1.4,label="Sıfır doluluk hücresi (%)")
a.axhline(15,color="#d79b45",ls="--",lw=1.2,label="İnceleme eşiği: %15")
if len(flagged):
    a.scatter(flagged.index,flagged.values,color="#c65b4b",s=36,zorder=3,label="İnceleme gerektiren gün")
a.set(title="Günlük sıfır doluluk oranı",ylabel="Bölge-saat hücrelerinin yüzdesi",xlabel="Tarih")
a.grid(alpha=.2); a.legend(ncol=1,loc="lower left",frameon=True,fontsize=9)
fig.savefig(OUT / "02_data_quality_zero_days.png",dpi=190,bbox_inches="tight")
plt.close(fig)

# 3) Four-model baseline comparison, with distinct units kept in separate panels.
models = ["CNN","LSTM","CNN-BiLSTM","CNN-BiLSTM\nAttention"]
metrics = {"MAE (nokta)":[2.304,1.408,1.522,1.493],
           "RMSE (nokta)":[3.753,2.700,2.686,2.670],
           "WAPE (%)":[12.906,7.889,8.525,8.361]}
colors=["#dc775e","#2d7e70","#5486b2","#a77ab3"]
fig,axes=plt.subplots(1,3,figsize=(13.2,4.7),constrained_layout=True)
fig.suptitle("Dört temel modelin test performansı",fontsize=17,fontweight="bold",color="#173b57")
for ax,(title,vals) in zip(axes,metrics.items()):
    bars=ax.bar(range(4),vals,color=colors,width=.68)
    ax.set_title(title); ax.set_xticks(range(4),models,fontsize=8); ax.grid(axis="y",alpha=.2)
    ax.bar_label(bars,fmt="%.2f",padding=3,fontsize=8)
    ax.spines[["top","right"]].set_visible(False)
fig.savefig(OUT / "03_baseline_model_comparison.png",dpi=190,bbox_inches="tight")
plt.close(fig)

print("Görseller kaydedildi:")
for p in sorted(OUT.glob("*.png")): print(p)
