"""Задания 1, 2, 4, 5 и 7. Запуск из каталога hw1."""

import json
from pathlib import Path
import re
import subprocess
import sys

from benchmark import ffmpeg, save_csv
from sampling import build_clips, extract_frames
import video_example

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


TEAL, ORANGE, INK = "#007d79", "#be501a", "#172f49"
plt.rcParams.update({
    "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#c0cad6", "axes.labelcolor": INK, "text.color": INK,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlepad": 12,
    "axes.grid": True, "axes.grid.axis": "y", "axes.axisbelow": True,
    "grid.color": "#e0e6ea", "figure.constrained_layout.use": True,
})


def save_plot(fig, path):
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def inspect_timing(out, paths):
    fig, axes = plt.subplots(2, 1, figsize=(9, 4.7), sharex=True)
    streams = []
    for (name, path), ax, color in zip(paths.items(), axes, [TEAL, ORANGE]):
        meta, times = video_example.inspect_video(path)
        gaps = np.diff(times) * 1000
        streams.append(dict(source=name, frames=len(times), first_s=times[0], last_s=times[-1],
                            mean_ms=gaps.mean(), min_ms=gaps.min(), max_ms=gaps.max(), **meta))
        save_csv(out / f"{name}_pts.csv", [
            dict(index=i, pts_s=t, delta_ms=gaps[i-1] if i else "")
            for i, t in enumerate(times)
        ])
        ax.plot(times[1:], gaps, ".-", lw=1.3, color=color)
        ax.set(title=f"{name}   ·   {len(times)} кадров", ylabel="ΔPTS, мс",
               yticks=[0, 1000/30, 2000/30], ylim=(0, 75))
    axes[-1].set_xlabel("PTS второго кадра пары, с")
    save_plot(fig, out / "intervals.png")
    save_csv(out / "streams.csv", streams)


def sample_frames(out, vfr):
    base = json.loads((vfr.parent / "report.json").read_text())["sample"]
    _, times = video_example.inspect_video(vfr)
    rows = []
    for mode in ("uniform", "random"):
        sample = extract_frames(vfr, 8, mode)
        if mode == "uniform":
            np.testing.assert_array_equal(sample.indices, base["selected_indices"])
            assert abs(sample.max_abs_error_ms - base["max_abs_error_ms"]) < .002
        distances = np.abs(np.subtract.outer(sample.targets_s, times))
        np.testing.assert_allclose(np.abs(sample.times_s - sample.targets_s),
                                   distances.min(axis=1), atol=1e-6)
        print(f"{mode} — макс. ошибка {sample.max_abs_error_ms:.3f} мс")
        for i, t, actual in zip(sample.indices, sample.targets_s, sample.times_s):
            rows.append(dict(mode=mode, index=i, target_s=t, pts_s=actual,
                             error_ms=(actual - t) * 1000))
            print(f"{i:3}   {t:9.6f}   {actual:9.6f}")
    save_csv(out / "samples.csv", rows)


def quality(out, cfr):
    _, reference = video_example.inspect_video(cfr)
    rows = []
    for crf in (18, 23, 28, 33):
        path = out / f"crf{crf}.mp4"
        ffmpeg("-i", cfr, "-c:v", "libx264", "-crf", crf, "-pix_fmt", "yuv420p", path)
        _, pts = video_example.inspect_video(path)
        np.testing.assert_allclose(pts, reference, atol=1e-6)
        row = dict(crf=crf, bytes=path.stat().st_size)
        for metric, field in (("psnr", "average"), ("ssim", "All")):
            stats = out / f"{metric}_{crf}.log"
            log = ffmpeg("-i", path, "-i", cfr, "-lavfi", f"{metric}=stats_file={stats}",
                         "-an", "-f", "null", "-")
            if len(stats.read_text().splitlines()) != len(reference):
                raise ValueError(f"{metric}: не все кадры сопоставлены")
            row[metric] = float(re.search(fr"{field}:([0-9.]+)", log)[1])
        rows.append(row)
    save_csv(out / "quality.csv", rows)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.3))
    for ax, metric, label, color in zip(axes, ["psnr", "ssim"], ["PSNR, дБ", "SSIM"], [TEAL, ORANGE]):
        x = [r["crf"] for r in rows]
        ax.plot(x, [r[metric] for r in rows], "o-", color=color)
        ax.set(xlabel="CRF", xticks=x, title=label)
    save_plot(fig, out / "quality.png")


def optical_flow(out, vfr):
    meta, pts = video_example.inspect_video(vfr)
    frames = video_example.decode_rgb(vfr, meta["width"], meta["height"], len(pts))
    prev = cv2.cvtColor(frames[0], cv2.COLOR_RGB2GRAY)
    rows, peak, peak_map = [], -1, None
    for i, frame in enumerate(frames[1:], 1):
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        flow = cv2.calcOpticalFlowFarneback(prev, gray, None, .5, 3, 15, 3, 5, 1.2, 0)
        mag = cv2.magnitude(flow[..., 0], flow[..., 1])
        mean = float(mag.mean())
        dt = pts[i] - pts[i-1]
        rows.append(dict(first=i-1, second=i, pts_s=pts[i], delta_ms=dt * 1000,
                         mean_px=mean, speed_px_s=mean / dt))
        if mean > peak:
            peak, peak_map, index = mean, mag, i
        prev = gray
    save_csv(out / "motion.csv", rows)
    fig = plt.figure(figsize=(10, 5.2))
    grid = fig.add_gridspec(2, 3, height_ratios=(1.15, 1))
    ax = fig.add_subplot(grid[0, :])
    ax.plot(pts[1:], [r["mean_px"] for r in rows], color=TEAL, lw=1.5)
    long = [r for r in rows if r["delta_ms"] > 50]
    ax.scatter([r["pts_s"] for r in long], [r["mean_px"] for r in long],
               s=24, color=ORANGE, label="Интервал 66,7 мс", zorder=3)
    ax.set(title="Средний модуль оптического потока", xlabel="PTS второго кадра, с",
           ylabel="Смещение, пикс.")
    ax.legend(loc="upper left", frameon=False)
    for n, (im, title) in enumerate([(frames[index-1], f"Кадр {index-1}"),
                                      (frames[index], f"Кадр {index}"),
                                      (peak_map, "Модуль потока, пикс.")]):
        ax = fig.add_subplot(grid[1, n])
        artist = ax.imshow(im, cmap="magma")
        ax.set_title(title)
        ax.axis("off")
        if n == 2:
            fig.colorbar(artist, ax=ax, shrink=.75)
    save_plot(fig, out / "motion.png")


def main():
    out = Path("results")
    out.mkdir(exist_ok=True)
    subprocess.run([sys.executable, "video_example.py", "--out-dir", "demo_run"], check=True)
    vfr, cfr = Path("demo_run/demo_vfr.mp4"), out / "demo_cfr.mp4"
    ffmpeg("-f", "lavfi", "-i", "testsrc2=size=320x180:rate=30:duration=4",
           "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
           "-x264-params", "colorprim=bt709:transfer=bt709:colormatrix=bt709", cfr)
    inspect_timing(out, {"CFR": cfr, "VFR": vfr})
    sample_frames(out, vfr)
    quality(out, cfr)
    optical_flow(out, vfr)
    clips = build_clips([cfr, vfr], out / "clips")
    assert clips and all(row["frames"] == 60 for row in clips)
    print(f"Готово {len(clips)} клипа по 60 кадров")


if __name__ == "__main__":
    main()
