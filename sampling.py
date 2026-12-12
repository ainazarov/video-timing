#!/usr/bin/env python3
"""Выбор кадров по PTS и подготовка набора полных клипов (задания 2 и 7).

Пример запуска: python sampling.py demo_run/*.mp4 --out-dir clips
"""

import argparse
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import warnings

import av
import numpy as np
from PIL import Image


@dataclass
class Sample:
    frames: np.ndarray  # RGB, uint8, T × H × W × 3
    indices: np.ndarray
    targets_s: np.ndarray
    times_s: np.ndarray

    @property
    def max_abs_error_ms(self):
        return float(np.max(np.abs(self.times_s - self.targets_s)) * 1000)


def _decode(path):
    """Декодируем первый видеопоток в порядке показа с проверкой PTS."""
    try:
        with av.open(str(path)) as container:
            if not container.streams.video:
                raise ValueError(f"{path}: нет видеопотока")
            stream = container.streams.video[0]
            stream.codec_context.options = {"err_detect": "explode"}
            previous = None
            for i, frame in enumerate(container.decode(stream)):
                if frame.is_corrupt or frame.pts is None or frame.time_base is None:
                    raise ValueError(f"{path}: кадр {i} повреждён или отсутствует PTS")
                t = float(frame.pts * frame.time_base)
                if previous is not None and t <= previous:
                    raise ValueError(f"{path}: PTS не возрастает на кадре {i}")
                previous = t
                yield t, frame
            if previous is None:
                raise ValueError(f"{path}: нет декодированных кадров")
    except av.error.FFmpegError as exc:
        raise ValueError(f"{path}: ошибка открытия или декодирования: {exc}") from exc


def _timeline(path):
    times = []
    for t, frame in _decode(path):
        times.append(t)
    last_duration = float((frame.duration or 0) * frame.time_base)
    return np.asarray(times), last_duration


def _nearest(times, targets):
    """При равных расстояниях оставляем более ранний кадр."""
    right = np.searchsorted(times, targets).clip(0, len(times) - 1)
    left = np.maximum(0, right - 1)
    # Допуск учитывает погрешность float64 в середине интервала.
    eps = 4 * np.spacing(np.maximum(1.0, np.abs(targets)))
    return np.where(times[right] - targets + eps < targets - times[left], right, left)


def _selected_rgb(path, indices):
    """Повторный проход позволяет не хранить все исходные RGB-кадры в памяти."""
    requested = iter(indices)
    target = next(requested, None)
    if target is None:
        return
    for i, (_, frame) in enumerate(_decode(path)):
        if i != target:
            continue
        rgb = frame.to_ndarray(format="rgb24")
        while target == i:  # Несколько запросов могут попасть на один PTS.
            yield rgb
            target = next(requested, None)
        if target is None:
            return
    raise ValueError(f"{path}: не удалось декодировать запрошенный кадр {target}")


def extract_frames(path, T, mode="uniform", seed=42):
    """Запросы между первым и последним PTS. Случайные времена сортируем."""
    if not isinstance(T, (int, np.integer)) or T < 1:
        raise ValueError("T должно быть положительным целым")
    if mode not in ("uniform", "random"):
        raise ValueError("Допустимы режимы uniform и random")
    times, _ = _timeline(path)
    if mode == "uniform":
        targets = np.linspace(times[0], times[-1], T)
    else:
        targets = np.sort(np.random.default_rng(seed).uniform(times[0], times[-1], T))
    indices = _nearest(times, targets)
    frames = np.stack(list(_selected_rgb(path, indices)))
    return Sample(frames, indices, targets, times[indices])


def _make_clips(path, out, fps, seconds):
    times, last_duration = _timeline(path)
    intervals = np.diff(times)
    median = float(np.median(intervals)) if len(intervals) else 0.0
    gaps = [{"index": int(i + 1), "gap_s": float(intervals[i])}
            for i in np.flatnonzero(intervals > 3 * median + 1e-9)]
    if gaps:
        warnings.warn(f"{path}: интервалов длиннее трёх медиан — {len(gaps)}")

    # Отсчёт от первого PTS. Длительность показа последнего кадра включена.
    duration = float(times[-1] - times[0]) + (last_duration if last_duration > 0 else median)
    count = int((duration + 1e-9) // seconds)
    length = fps * seconds
    targets = times[0] + np.arange(count * length) / fps
    indices = _nearest(times, targets)
    rows = []
    for n, rgb in enumerate(_selected_rgb(path, indices)):
        clip_id, k = divmod(n, length)
        if k == 0:
            folder = out / f"{path.stem}_clip_{clip_id:03d}"
            folder.mkdir(exist_ok=True)
        Image.fromarray(rgb).save(folder / f"frame_{k:04d}.png")
        if k == length - 1:
            if len(list(folder.glob("*.png"))) != length:
                raise ValueError(f"{folder}: лишние файлы, укажите пустую выходную папку")
            rows.append(dict(source=str(path), clip=folder.name, start_s=clip_id * seconds,
                             end_s=(clip_id + 1) * seconds, frames=length))

    info = dict(source=str(path), first_pts_s=float(times[0]), duration_s=duration,
                median_gap_s=median, gaps=gaps, clips=count,
                discarded_s=max(0.0, duration - count * seconds))
    return rows, info


def build_clips(paths, out_dir, fps=30, seconds=2):
    """Привести видео к одной частоте и записать клипы [start_s, end_s).

    Папки содержат PNG на равномерной сетке. Неполный хвост отбрасываем.
    Индекс набора — clips.csv. При смене параметров используйте новый каталог.
    """
    paths = [Path(p) for p in paths]
    if not paths or len({p.stem for p in paths}) != len(paths):
        raise ValueError("Нужен непустой список файлов с разными именами без расширения")
    if not all(isinstance(x, int) and x > 0 for x in (fps, seconds)):
        raise ValueError("fps и seconds должны быть положительными целыми")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows, diagnostics = [], []
    for path in paths:
        clips, info = _make_clips(path, out, fps, seconds)
        rows.extend(clips)
        diagnostics.append(info)
    with (out / "clips.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, ["source", "clip", "start_s", "end_s", "frames"])
        writer.writeheader()
        writer.writerows(rows)
    (out / "diagnostics.json").write_text(
        json.dumps(diagnostics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("videos", nargs="+", type=Path)
    parser.add_argument("--out-dir", type=Path, default=Path("clips"))
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--seconds", type=int, default=2)
    args = parser.parse_args()
    result = build_clips(args.videos, args.out_dir, args.fps, args.seconds)
    print(f"Клипов: {len(result)}, кадров в каждом: {args.fps * args.seconds}")
    print(args.out_dir / "clips.csv")
