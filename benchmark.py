"""Замеры декодирования FFmpeg и загрузки клипов PyAV → PyTorch → CUDA."""

import csv
import os
from pathlib import Path
import re
import shlex
import subprocess
from time import perf_counter, sleep

os.environ.setdefault("MKL_THREADING_LAYER", "GNU")

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from sampling import extract_frames


def save_csv(path, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def ffmpeg(*args):
    command = ["ffmpeg", "-y", "-hide_banner", "-nostdin", *map(str, args)]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f"{shlex.join(command)}\n{result.stderr}")
    return shlex.join(command) + "\n" + result.stderr


def measure_decode(out, loops=12, repeats=3):
    # Отдельный длинный вход, чтобы стоимость запуска не доминировала.
    path = out / "benchmark_1080p.mp4"
    ffmpeg("-f", "lavfi", "-i", "testsrc2=size=1920x1080:rate=30:duration=8",
           "-c:v", "libx264", "-crf", 18, "-pix_fmt", "yuv420p", path)
    modes = {
        "CPU": [],
        "NVDEC → RAM": ["-hwaccel", "cuda"],
        "NVDEC → CUDA": ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"],
    }
    logs = out / "decode_logs"
    logs.mkdir(exist_ok=True)
    rows = []
    # После CUDA частоты карты снижаются не сразу. Сначала измеряем CPU,
    # чтобы в его фон не попал хвост потребления после работы NVDEC.
    sleep(8)
    for mode_id, (mode, flags) in enumerate(modes.items()):
        for repeat in range(repeats):
            tag = f"mode{mode_id}_run{repeat + 1}"
            start = perf_counter()
            single = ffmpeg(*flags, "-i", path, "-frames:v", 1, "-f", "null", "-")
            one_ms = (perf_counter() - start) * 1000
            # Потребление и загрузка декодера относятся ко всей видеокарте.
            with (logs / f"{tag}_gpu.csv").open("w") as file:
                monitor = subprocess.Popen([
                    "nvidia-smi", "-i", "0", "--query-gpu=power.draw,utilization.decoder",
                    "--format=csv,noheader,nounits", "--loop-ms=100",
                ], stdout=file)
                try:
                    log = ffmpeg("-benchmark", *flags, "-stream_loop", loops - 1,
                                 "-i", path, "-an", "-f", "null", "-")
                finally:
                    monitor.terminate()
                    monitor.wait()
            (logs / f"{tag}.txt").write_text(single + "\n" + log, encoding="utf-8")
            stats = np.loadtxt(logs / f"{tag}_gpu.csv", delimiter=",", ndmin=2)
            wall = float(re.search(r"rtime=([0-9.]+)s", log)[1])
            cpu = sum(float(re.search(field + r"=([0-9.]+)s", log)[1])
                      for field in ("utime", "stime"))
            n = int(re.findall(r"frame=\s*(\d+)", log)[-1])
            if n != loops * 240 or not len(stats):
                raise RuntimeError(f"Проверьте число кадров и телеметрию в {tag}")
            watts = float(stats[:, 0].mean())
            row = dict(mode=mode, trial=repeat + 1, frames=n, wall_s=wall,
                       process_cpu_s=cpu, fps=n / wall, ms_frame=1000 * wall / n,
                       one_frame_process_ms=one_ms, gpu_watts=watts,
                       gpu_mj_frame=1000 * watts * wall / n,
                       decoder_max_pct=stats[:, 1].max(), gpu_samples=len(stats))
            print(row, flush=True)
            rows.append(row)
    save_csv(out / "decode.csv", rows)
    return rows


class RepeatedClips(Dataset):
    """Цена одного запроса включает два прохода PyAV и конвертацию выборки в RGB."""

    def __init__(self, path, samples, count):
        self.path, self.samples, self.count = path, samples, count

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        start = perf_counter()
        clip = torch.from_numpy(extract_frames(self.path, self.samples).frames)
        return clip, (perf_counter() - start) * 1000


def measure_loader(path, out, samples=8, count=64):
    torch.set_num_threads(1)
    dataset = RepeatedClips(path, samples, count)
    rows, timings = [], []
    for workers in (0, 2, 4):
        for pin in (False, True):
            options = (dict(multiprocessing_context="spawn", prefetch_factor=2,
                            persistent_workers=True) if workers else {})
            loader = DataLoader(dataset, batch_size=1, num_workers=workers,
                                pin_memory=pin, shuffle=False, **options)
            # Прогреваем на полном проходе. Следующий включает заполнение очереди.
            for frames, _ in loader:
                frames.to("cuda", non_blocking=True)
            torch.cuda.synchronize()
            results = []
            t0 = perf_counter()
            iterator = iter(loader)
            for i in range(count):
                start = perf_counter()
                frames, load_ms = next(iterator)
                received = perf_counter()
                if frames.is_pinned() != pin:
                    raise RuntimeError("Режим закрепления памяти не совпал с запросом")
                gpu_clip = frames.to("cuda", non_blocking=True)
                torch.cuda.synchronize()
                end = perf_counter()
                results.append(dict(workers=workers, pin=pin, clip=i,
                                    extract_ms=load_ms.item(),
                                    wait_ms=(received - start) * 1000,
                                    h2d_ms=(end - received) * 1000,
                                    load_ms=(end - start) * 1000))
            elapsed = perf_counter() - t0
            assert gpu_clip.shape[1] == samples
            del iterator, loader
            timings.extend(results)
            extract = np.array([r["extract_ms"] for r in results])
            load = np.array([r["load_ms"] for r in results])
            row = dict(workers=workers, pin=pin, T=samples, clips=count, elapsed_s=elapsed,
                       clips_s=count / elapsed, output_fps=count * samples / elapsed,
                       extract_mean_ms=extract.mean(), extract_std_ms=extract.std(),
                       load_mean_ms=load.mean(), load_std_ms=load.std(),
                       load_p95_ms=np.quantile(load, 0.95),
                       h2d_mean_ms=np.mean([r["h2d_ms"] for r in results]))
            print(row, flush=True)
            rows.append(row)
    save_csv(out / "loader_timings.csv", timings)
    save_csv(out / "loader.csv", rows)
    return rows


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    args.out_dir.mkdir(exist_ok=True, parents=True)
    measure_loader(args.video, args.out_dir, args.samples)
