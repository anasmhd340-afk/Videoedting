import glob
import json
import math
import os
import re
import shutil
import struct
import subprocess
import wave
from datetime import datetime, timedelta, timezone

import requests

DRIVE_LINK = os.environ.get("DRIVE_LINK", "").strip()
RAW_TITLE = os.environ.get("VIDEO_TITLE", "Highlight_Short").strip()
SAFE_TITLE = re.sub(r"[^a-zA-Z0-9_-]", "_", RAW_TITLE) or "Highlight_Short"
CLIP_SECONDS = float(os.environ.get("CLIP_SECONDS", "3") or "3")
ASPECT_RATIO = os.environ.get("ASPECT_RATIO", "vertical").strip()
COLOR_GRADE = os.environ.get("COLOR_GRADE", "cinematic").strip()
BGM_START = float(os.environ.get("BGM_START", "0") or "0")

ist = timezone(timedelta(hours=5, minutes=30))
timestamp = datetime.now(ist).strftime("%Y%m%d_%H%M")
FINAL_FILE = f"{SAFE_TITLE}_{timestamp}.mp4"


def get_info(path: str):
    out = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "stream=width,height,codec_type:format=duration",
            "-of",
            "json",
            path,
        ]
    ).decode()
    data = json.loads(out)
    w, h, has_aud = 1080, 1920, False
    for s in data.get("streams", []):
        if s.get("codec_type") == "video":
            w = int(s.get("width", 1080))
            h = int(s.get("height", 1920))
        elif s.get("codec_type") == "audio":
            has_aud = True
    dur = float(data.get("format", {}).get("duration", 0.0))
    return w, h, dur, has_aud


def detect_beat_cut_durations(bgm_path: str, bgm_start: float, base_sec: float, num_clips: int):
    """Detect musical onset/beat intervals from BGM using standard library wave energy analysis."""
    wav_path = "work/bgm_analysis.wav"
    res = subprocess.run(
        [
            "ffmpeg", "-y", "-ss", str(max(0.0, bgm_start)), "-i", bgm_path,
            "-vn", "-ac", "1", "-ar", "11025", "-t", "180", wav_path,
        ],
        capture_output=True,
        text=True,
    )
    if res.returncode != 0 or not os.path.exists(wav_path):
        return [base_sec] * num_clips

    try:
        with wave.open(wav_path, "rb") as wf:
            sr = wf.getframerate()
            n_frames = wf.getnframes()
            raw = wf.readframes(n_frames)
        samples = struct.unpack(f"<{len(raw) // 2}h", raw)
        if not samples:
            return [base_sec] * num_clips

        # Compute short-time RMS energy in 50ms windows
        hop = max(1, int(sr * 0.05))
        energies = []
        for idx in range(0, len(samples) - hop, hop):
            chunk = samples[idx : idx + hop]
            rms = math.sqrt(sum(x * x for x in chunk) / hop)
            energies.append(rms)

        if len(energies) < 20:
            return [base_sec] * num_clips

        # Detect strong beat peaks relative to local 1.0s average
        win = 20
        beat_times = [0.0]
        for i in range(1, len(energies) - 1):
            lo = max(0, i - win)
            hi = min(len(energies), i + win)
            local_avg = sum(energies[lo:hi]) / max(1, hi - lo)
            if (
                energies[i] > local_avg * 1.32
                and energies[i] >= energies[i - 1]
                and energies[i] > energies[i + 1]
            ):
                t = i * 0.05
                if t - beat_times[-1] >= 0.35:
                    beat_times.append(t)

        if len(beat_times) < 4:
            return [base_sec] * num_clips

        min_len = max(1.6, base_sec * 0.7)
        max_len = max(2.4, base_sec * 1.35)
        durations = []
        cur_t = 0.0
        for _ in range(num_clips):
            target_t = cur_t + base_sec
            candidates = [bt for bt in beat_times if (cur_t + min_len) <= bt <= (cur_t + max_len)]
            if candidates:
                next_t = min(candidates, key=lambda bt: abs(bt - target_t))
            else:
                next_t = target_t
            durations.append(round(next_t - cur_t, 2))
            cur_t = next_t
        return durations
    except Exception:
        return [base_sec] * num_clips


def pick_smart_window(clip_path: str, duration: float, seg_len: float) -> float:
    """Pick the clearest, steadiest, well-lit segment using FFmpeg signalstats + motion delta."""
    if duration <= seg_len + 0.8:
        return 0.0

    # Sample up to 5 candidate windows across the clip (avoiding very first/last 0.4s)
    usable_start = 0.4 if duration > seg_len + 1.2 else 0.0
    usable_end = max(usable_start, duration - seg_len - 0.3)
    if usable_end <= usable_start:
        return max(0.0, (duration - seg_len) / 2.0)

    n_candidates = min(5, max(2, int((usable_end - usable_start) / 1.5) + 1))
    step = (usable_end - usable_start) / max(1, n_candidates - 1)
    candidates = [round(usable_start + i * step, 2) for i in range(n_candidates)]

    best_st = max(0.0, (duration - seg_len) / 2.0)
    best_score = -1e9

    for st in candidates:
        res = subprocess.run(
            [
                "ffmpeg", "-y", "-ss", str(st), "-t", str(min(seg_len, 2.0)), "-i", clip_path,
                "-vf", "scale=160:-2,fps=4,signalstats,metadata=print:file=-",
                "-f", "null", "-",
            ],
            capture_output=True,
            text=True,
        )
        if res.returncode != 0:
            continue

        yavg_vals = [float(m.group(1)) for m in re.finditer(r"lavfi\.signalstats\.YAVG=([0-9.]+)", res.stdout)]
        ydif_vals = [float(m.group(1)) for m in re.finditer(r"lavfi\.signalstats\.YDIF=([0-9.]+)", res.stdout)]
        sat_vals = [float(m.group(1)) for m in re.finditer(r"lavfi\.signalstats\.SATAVG=([0-9.]+)", res.stdout)]

        if not yavg_vals:
            continue

        avg_y = sum(yavg_vals) / len(yavg_vals)
        avg_dif = sum(ydif_vals) / len(ydif_vals) if ydif_vals else 5.0
        avg_sat = sum(sat_vals) / len(sat_vals) if sat_vals else 30.0

        # Ideal brightness near luma 125 (penalize under/overexposed), moderate motion (not blurry shake), rich color
        exposure_score = -abs(avg_y - 125.0) * 0.8
        motion_score = -abs(avg_dif - 6.0) * 1.5
        color_score = min(avg_sat, 80.0) * 0.25
        score = exposure_score + motion_score + color_score

        if score > best_score:
            best_score = score
            best_st = st

    return best_st


def run_encode(clip_path: str, st: float, cd: float, vf_str: str, has_audio: bool, smart_audio: bool, out_path: str):
    if os.path.exists(out_path):
        os.remove(out_path)
    if has_audio:
        if smart_audio:
            af_str = (
                "highpass=f=160,"
                "compand=attacks=0.05:decays=0.35:points=-70/-79|-35/-44|-24/-24|0/-1:soft-knee=6,"
                "loudnorm=I=-16:TP=-1.5:LRA=11"
            )
        else:
            af_str = "highpass=f=160,volume=0.85"
        cmd = [
            "ffmpeg", "-y", "-ss", str(st), "-t", str(cd), "-i", clip_path,
            "-vf", vf_str, "-af", af_str, "-r", "30",
            "-c:v", "libx264", "-preset", "fast", "-crf", "25", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-ar", "44100", "-ac", "2", "-b:a", "112k", "-shortest", out_path,
        ]
    else:
        cmd = [
            "ffmpeg", "-y", "-ss", str(st), "-t", str(cd), "-i", clip_path,
            "-f", "lavfi", "-t", str(cd), "-i", "anullsrc=channel_layout=stereo:sample_rate=44100",
            "-vf", vf_str, "-map", "0:v:0", "-map", "1:a:0", "-r", "30",
            "-c:v", "libx264", "-preset", "fast", "-crf", "25", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-ar", "44100", "-ac", "2", "-b:a", "112k", "-shortest", out_path,
        ]
    return subprocess.run(cmd, capture_output=True, text=True)


def main():
    os.makedirs("raw", exist_ok=True)
    os.makedirs("work", exist_ok=True)

    print(f"📥 Google Drive-ൽ നിന്ന് ഫയലുകൾ ഡൗൺലോഡ് ചെയ്യുന്നു ({SAFE_TITLE})...", flush=True)
    os.system(f'gdown --folder "{DRIVE_LINK}" -O raw --continue')

    clips = sorted(
        [
            c
            for c in glob.glob("raw/**/*.*", recursive=True)
            if c.lower().endswith((".mp4", ".mov", ".mkv"))
            and not os.path.basename(c).startswith(SAFE_TITLE)
            and not os.path.basename(c).startswith("Edited_Vlog")
        ]
    )
    bgm = sorted(
        [
            f
            for f in glob.glob("raw/**/*.*", recursive=True)
            if f.lower().endswith((".mp3", ".m4a", ".wav"))
        ]
    )
    lut_files = glob.glob("raw/**/*.cube", recursive=True)

    if not clips:
        raise FileNotFoundError("No videos downloaded! Check Drive folder link and permissions.")

    valid_items = []
    for c in clips:
        info = get_info(c)
        if info[2] > 0.4:
            valid_items.append((c, info))

    if not valid_items:
        raise RuntimeError("No valid video clips with sufficient duration found!")

    if ASPECT_RATIO == "vertical":
        W, H = (1080, 1920)
    else:
        first_info = valid_items[0][1]
        W, H = (1080, 1920) if first_info[1] > first_info[0] else (1920, 1080)

    # Determine per-clip target durations (BGM Beat-Sync if BGM exists)
    if bgm:
        print(f"🥁 BGM Beat-Sync പരിശോധിക്കുന്നു (Start: {BGM_START:.1f}s)...", flush=True)
        cut_durations = detect_beat_cut_durations(bgm[0], BGM_START, CLIP_SECONDS, len(valid_items))
    else:
        cut_durations = [CLIP_SECONDS] * len(valid_items)

    # Auto-Exposure & White Balance + Color Grade
    auto_wb_exp = "normalize=independence=0:strength=0.30:smoothing=15"
    presets = {
        "cinematic": f"{auto_wb_exp},colorbalance=rs=-0.03:gs=0.02:bs=0.04:rh=0.04:gh=0.02:bh=-0.03,eq=contrast=1.07:saturation=1.15",
        "natural": f"{auto_wb_exp},eq=contrast=1.03:saturation=1.05",
        "vibrant": f"{auto_wb_exp},eq=contrast=1.09:saturation=1.26",
        "none": auto_wb_exp,
    }
    default_color = presets.get(COLOR_GRADE, presets["cinematic"])

    if lut_files:
        print(f"🎨 Auto-Exposure + Custom LUT: {os.path.basename(lut_files[0])}", flush=True)
        color_filter = f"{auto_wb_exp},lut3d=file='{lut_files[0]}':interp=trilinear,eq=contrast=1.04:saturation=1.08"
    else:
        print(f"🎨 Auto-Exposure & White Balance + Preset: {COLOR_GRADE}", flush=True)
        color_filter = default_color

    parts, idx_p = [], 0
    for (c, info), target_cd in zip(valid_items, cut_durations):
        _, _, d, has_audio = info
        cname = os.path.basename(c)

        cd = min(d, target_cd)
        st = pick_smart_window(c, d, cd)
        print(f"✂️ [{cname}] ({d:.1f}s) -> Smart Pick: {st:.2f}s മുതൽ {cd:.2f}s എടുക്കുന്നു", flush=True)

        trf, out = f"work/t_{idx_p}.trf", f"work/p_{idx_p:04d}.mp4"
        sp = f"scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2,format=yuv420p"

        det = subprocess.run(
            [
                "ffmpeg", "-y", "-ss", str(st), "-t", str(cd), "-i", c,
                "-vf", f"{sp},vidstabdetect=shakiness=5:accuracy=8:result={trf}",
                "-f", "null", "-",
            ],
            capture_output=True,
            text=True,
        )

        if det.returncode == 0 and os.path.exists(trf):
            vf_primary = f"{sp},vidstabtransform=input={trf}:smoothing=14:zoom=4,{color_filter}"
        else:
            vf_primary = f"{sp},{color_filter}"

        res = run_encode(c, st, cd, vf_primary, has_audio, True, out)
        if res.returncode != 0 or not os.path.exists(out) or os.path.getsize(out) < 1024:
            vf_safe = f"{sp},eq=contrast=1.05:saturation=1.10"
            res = run_encode(c, st, cd, vf_safe, has_audio, False, out)

        if res.returncode == 0 and os.path.exists(out) and os.path.getsize(out) > 1024:
            parts.append(out)
            idx_p += 1
        else:
            if os.path.exists(out):
                os.remove(out)
            print(f"⚠️ Segment {idx_p} skipped.", flush=True)

    if not parts:
        raise RuntimeError("No valid video segments were rendered!")

    print(f"✅ ആകെ {len(parts)} ക്ലിപ്പുകളിൽ നിന്നുള്ള ഹൈലൈറ്റ് കട്ടുകൾ കൂട്ടിച്ചേർക്കുന്നു...", flush=True)
    with open("work/list.txt", "w", encoding="utf-8") as f:
        for p in parts:
            f.write(f"file '{os.path.abspath(p)}'\n")

    merge_res = subprocess.run(
        ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", "work/list.txt", "-c", "copy", "work/merged.mp4"],
        capture_output=True,
        text=True,
    )
    if merge_res.returncode != 0:
        raise RuntimeError(f"Merge failed: {merge_res.stderr}")

    # Smart BGM Ducking with Custom BGM Start Time
    if bgm:
        print(
            f"🎵 Smart Audio Ducking ഉപയോഗിച്ച് BGM ചേർക്കുന്നു ({os.path.basename(bgm[0])}, Start: {BGM_START:.1f}s)...",
            flush=True,
        )
        duck_filter = (
            "[1:a]aformat=sample_rates=44100:channel_layouts=stereo,volume=0.25[bg];"
            "[0:a]asplit=2[orig][sc];"
            "[bg][sc]sidechaincompress=threshold=0.035:ratio=6:attack=150:release=800[bg_ducked];"
            "[orig][bg_ducked]amix=inputs=2:duration=first:dropout_transition=2[aout]"
        )
        bgm_cmd = ["ffmpeg", "-y", "-i", "work/merged.mp4", "-stream_loop", "-1"]
        if BGM_START > 0:
            bgm_cmd.extend(["-ss", str(BGM_START)])
        bgm_cmd.extend(
            [
                "-i", bgm[0],
                "-filter_complex", duck_filter,
                "-map", "0:v", "-map", "[aout]", "-c:v", "copy", "-c:a", "aac", "-b:a", "128k", "-shortest", FINAL_FILE,
            ]
        )
        bgm_res = subprocess.run(bgm_cmd, capture_output=True, text=True)
        if bgm_res.returncode != 0:
            shutil.move("work/merged.mp4", FINAL_FILE)
    else:
        shutil.move("work/merged.mp4", FINAL_FILE)

    # Google Drive Upload
    cid = os.environ.get("GDRIVE_CLIENT_ID")
    csec = os.environ.get("GDRIVE_CLIENT_SECRET")
    rtok = os.environ.get("GDRIVE_REFRESH_TOKEN")
    m = re.search(r"folders/([a-zA-Z0-9_-]+)", DRIVE_LINK)
    if not (cid and csec and rtok and m):
        raise RuntimeError("Google Drive Secrets അല്ലെങ്കിൽ Folder Link കൃത്യമല്ല!")

    print(f"☁️ '{FINAL_FILE}' Google Drive-ലേക്ക് അപ്‌ലോഡ് ചെയ്യുന്നു...", flush=True)
    folder_id = m.group(1)
    tok_res = requests.post(
        "https://oauth2.googleapis.com/token",
        data={
            "client_id": cid,
            "client_secret": csec,
            "refresh_token": rtok,
            "grant_type": "refresh_token",
        },
    ).json()
    access_token = tok_res["access_token"]

    meta = {"name": FINAL_FILE, "parents": [folder_id]}
    init_res = requests.post(
        "https://www.googleapis.com/upload/drive/v3/files?uploadType=resumable",
        headers={"Authorization": f"Bearer {access_token}", "Content-Type": "application/json"},
        json=meta,
    )
    upload_url = init_res.headers["Location"]
    with open(FINAL_FILE, "rb") as vf_data:
        up = requests.put(upload_url, data=vf_data)
    if up.status_code in (200, 201):
        print(f"🎉 '{FINAL_FILE}' വിജയകരമായി Google Drive ഫോൾഡറിൽ സേവ് ആയി!", flush=True)
    else:
        raise RuntimeError(f"Drive upload failed: {up.status_code} {up.text}")


if __name__ == "__main__":
    main()
