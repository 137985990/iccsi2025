# -*- coding: utf-8 -*-
# 生成两张图片：EEG.png、EYE.png
# 仅接受精确列名：Epoch, MSE, DTW, Wasserstein
# 文件命名：<model>_EEG.csv / <model>_EYE.csv
# 横轴固定：0..99（从小到大）

from pathlib import Path
import re
import pandas as pd
import matplotlib.pyplot as plt

DATA_DIR = Path(".")
OUT_DIR  = Path("./outputs")
OUT_DIR.mkdir(parents=True, exist_ok=True)

METRICS = ["MSE", "DTW", "Wasserstein"]

def parse_model(p: Path):
    m = re.match(r"(.+)_([A-Za-z]+)$", p.stem)
    return (m.group(1), m.group(2).upper()) if m else (p.stem, "UNK")

def load_csv_exact(p: Path):
    df = pd.read_csv(p)
    required = ["Epoch", "MSE", "DTW", "Wasserstein"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{p.name} 缺少列: {missing}")
    # 转数值并按 Epoch 排序；仅保留 0..99
    df = df.copy()
    for c in required:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["Epoch"])
    df = df[(df["Epoch"] >= 0) & (df["Epoch"] <= 99)]  # 只取 0..99
    df = df.sort_values("Epoch")
    return df

def plot_modality(modality: str, outfile: Path):
    csvs = sorted(DATA_DIR.glob(f"*_{modality}.csv"))
    if not csvs:
        print(f"[警告] 未发现 {modality} 的 CSV，跳过。"); return
    # 读取所有模型
    series = {}
    for p in csvs:
        model, mod = parse_model(p)
        if mod != modality: 
            continue
        try:
            series[model] = load_csv_exact(p)
        except Exception as e:
            print(f"[跳过] {p.name}: {e}")
    if not series:
        print(f"[警告] {modality} 无可用数据，跳过。"); return

    fig, axes = plt.subplots(3, 1, figsize=(8, 10), sharex=True)
    for ax, metric in zip(axes, METRICS):
        for model, df in sorted(series.items()):
            ax.plot(df["Epoch"], df[metric], label=model)
        ax.set_title(f"{modality} — {metric} (lower is better)")
        ax.set_ylabel(metric)
        ax.grid(True, linestyle="--", alpha=0.3)
        ax.legend(fontsize=9)
        # 横轴固定为 0..99，并设置刻度
        ax.set_xlim(0, 99)
        ax.set_xticks(range(0, 100, 10))
    axes[-1].set_xlabel("Epoch")
    fig.tight_layout()
    fig.savefig(outfile, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"[保存] {outfile}")

if __name__ == "__main__":
    plot_modality("EEG", OUT_DIR / "EEG.png")
    plot_modality("EYE", OUT_DIR / "EYE.png")
    print("完成。查看 ./outputs/EEG.png 与 ./outputs/EYE.png")
