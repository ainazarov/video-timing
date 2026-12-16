# Video timing

[Read the report](REPORT.md) · [Download the complete results (16.14 MB)](Seminar_1_results.zip)

The archive includes a standalone HTML report, source code, measurements, and all 180 frames from the three generated clips.

How much does a missing frame change a motion estimate? This experiment generates matching constant and variable frame rate clips, selects frames by presentation timestamp (PTS), and measures motion with OpenCV. It also compares H.264 quality settings, CPU and NVIDIA decoding, and PyTorch loader throughput.

![Optical flow over time, including the two frames with the largest displacement](results/motion.png)

**The largest displacement and the highest speed occurred in different frame pairs.** Frames 83–84 moved 1.81 pixels on average over 66.7 ms. After accounting for elapsed time, frames 85–86 had the highest speed at 32.16 px/s.

## Results

| Experiment | Observation | Data |
|---|---|---|
| Sampling | Eight uniform requests had a maximum timing error of 14.29 ms. | [Targets and PTS](results/samples.csv) |
| Decoding | CPU reached 1,890 fps and NVDEC with CUDA output reached 881 fps. NVDEC reduced process CPU time from 14.6 to 1.2 seconds per 2,880 frames. | [Three runs per mode](results/decode.csv) |
| Compression | Moving from CRF 18 to 28 cut file size by 60% and PSNR by 7.59 dB. | [PSNR and SSIM](results/quality.csv) |
| Loading | Four workers delivered 1,048 sampled frames/s without pinned memory and 1,058 with it. | [Throughput and jitter](results/loader.csv) |

Measurements used a Ryzen 7 7800X3D and an RTX 4070 Ti SUPER under Ubuntu WSL2. The [full report in Russian](REPORT.md) covers all seven experiments, including clip boundaries, timing assumptions and the limits of GPU-only power readings.

## Reproduce

Use Python 3.10 or later, a CUDA build of PyTorch, FFmpeg with libx264 and NVDEC, ffprobe and nvidia-smi. The inputs are synthetic. No external dataset is required.

```bash
python -m pip install -r requirements.txt
bash run.sh
```

For a CPU-only run, use `python analyze.py` and `python -m unittest -v test_sampling`. The analysis script runs the course starter [video_example.py](video_example.py), creates the CFR reference, checks the sampling results and writes the figures and fixed-length clips. The 1080p benchmark video and extracted PNG directories are regenerated locally.

To build a clip dataset from your own videos, choose distinct file stems and an empty output directory.

```bash
python sampling.py first.mp4 second.mp4 --fps 30 --seconds 2 --out-dir clips
```

Each complete clip contains 60 PNGs. See [the manifest](results/clips/clips.csv) and [timestamp diagnostics](results/clips/diagnostics.json) for examples.
