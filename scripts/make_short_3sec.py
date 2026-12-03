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
ASPECT_RATIO = os.environ.get("ASPECT_RATIO", "vertical").strip().lower()
COLOR_GRADE = os.environ.get("COLOR_GRADE", "cinematic").strip().lower()
BGM_START = float(os.environ.get("BGM_START", "0") or "0")
FILL_MODE = os.environ.get("FILL_MODE", "crop").strip().lower()
TRANSITION_STYLE = os.environ.get("TRANSITION_STYLE", "fade").strip().lower()
HOOK_TEXT = os.environ.get("HOOK_TEXT", "").strip()
AUDIO_MODE = os.environ.get("AUDIO_MODE", "ducking").strip().lower()

VIDEO_EXTS = (".mp4", ".mov", ".mkv")
AUDIO_EXTS = (".mp3", ".m4a", ".wav", ".aac", ".ogg", ".opus", ".flac", ".webm")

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


def prepare_bgm_wav(bgm_path: str, bgm_start: float, out_wav: str):
    """Decode and trim BGM into a clean 44.1kHz stereo WAV so looping and mixing never fail."""
    _, _, bgm_dur, _ = get_info(bgm_path)
    actual_start = bgm_start
    if bgm_dur > 0 and bgm_start >= max(0.0, bgm_dur - 1.0):
        print(
            f"⚠️ BGM_START ({bgm_start:.1f}s) പാട്ടിന്റെ ദൈർഘ്യത്തേക്കാൾ ({bgm_dur:.1f}s) കൂടുതലായതിനാൽ 0.0s മുതൽ തുടങ്ങുന്നു.",
            flush=True,
        )
        actual_start = 0.0

    cmd = ["ffmpeg", "-y"]
    if actual_start > 0:
        cmd.extend(["-ss", str(actual_start)])
    cmd.extend(["-i", bgm_path, "-vn", "-ar", "44100", "-ac", "2", "-c:a", "pcm_s16le", out_wav])
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0 or not os.path.exists(out_wav) or os.path.getsize(out_wav) < 1024:
        print(f"⚠️ BGM decode failed ({res.stderr[-300:]})", flush=True)
        return None, actual_start
    return out_wav, actual_start


def detect_beat_cut_durations(bgm_wav: str, base_sec: float, num_clips: int):
    """Detect musical onset/beat intervals from prepared BGM WAV using standard library wave energy analysis."""
    wav_path = "work/bgm_analysis.wav"
    res = subprocess.run(
        [
            "ffmpeg", "-y", "-i", bgm_wav,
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

        hop = max(1, int(sr * 0.05))
        energies = []
        for idx in range(0, len(samples) - hop, hop):
            chunk = samples[idx : idx + hop]
            rms = math.sqrt(sum(x * x for x in chunk) / hop)
            energies.append(rms)

        if len(energies) < 20:
            return [base_sec] * num_clips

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

        exposure_score = -abs(avg_y - 125.0) * 0.8
        motion_score = -abs(avg_dif - 6.0) * 1.5
        color_score = min(avg_sat, 80.0) * 0.25
        score = exposure_score + motion_score + color_score

        if score > best_score:
            best_score = score
            best_st = st

    return best_st


def build_video_filter(W: int, H: int, fill_mode: str, post_filter: str, is_landscape_to_vertical: bool = False):
    """Return (is_complex, filter_str) with Anti-Double-Zoom for landscape->vertical clips."""
    suffix = f",{post_filter}" if post_filter else ""
    if fill_mode == "crop":
        if is_landscape_to_vertical:
            # Cap zoom at 1.15x max (instead of 1.78x) to prevent double-zoom on already zoomed shots,
            # filling the remaining vertical canvas with a subtly darkened blurred background.
            gentle_w = int(round((W * 1.15) / 2.0) * 2)
            fc = (
                f"[0:v]split=2[bg_in][fg_in];"
                f"[bg_in]scale={W}:{H}:force_original_aspect_ratio=increase:flags=lanczos,"
                f"crop={W}:{H},boxblur=28:5,eq=brightness=-0.08[bg];"
                f"[fg_in]scale={gentle_w}:-2:flags=lanczos,crop={W}:min(ih\\,{H})[fg];"
                f"[bg][fg]overlay=(W-w)/2:(H-h)/2,setsar=1,fps=30,format=yuv420p{suffix}[vout]"
            )
            return True, fc
        return (
            False,
            f"scale={W}:{H}:force_original_aspect_ratio=increase:flags=lanczos,crop={W}:{H},setsar=1,fps=30,format=yuv420p{suffix}",
        )
    if fill_mode == "blur_bg":
        fc = (
            f"[0:v]split=2[bg_in][fg_in];"
            f"[bg_in]scale={W}:{H}:force_original_aspect_ratio=increase:flags=lanczos,"
            f"crop={W}:{H},boxblur=28:5,eq=brightness=-0.08[bg];"
            f"[fg_in]scale={W}:{H}:force_original_aspect_ratio=decrease:flags=lanczos[fg];"
            f"[bg][fg]overlay=(W-w)/2:(H-h)/2,setsar=1,fps=30,format=yuv420p{suffix}[vout]"
        )
        return True, fc
    return (
        False,
        f"scale={W}:{H}:force_original_aspect_ratio=decrease:flags=lanczos,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2,setsar=1,fps=30,format=yuv420p{suffix}",
    )


def build_color_filter(color_grade: str, lut_files: list, is_landscape_to_vertical: bool) -> str:
    """Build denoise + auto-exposure + color grade filter tuned to keep clips crisp without grain."""
    if is_landscape_to_vertical:
        denoise = "hqdn3d=2.2:1.8:4.0:3.0"
        auto_wb_exp = "normalize=independence=0:strength=0.22:smoothing=15"
        crisp_sharp = "unsharp=3:3:0.25:3:3:0.0"
    else:
        denoise = "hqdn3d=1.4:1.0:2.5:2.0"
        auto_wb_exp = "normalize=independence=0:strength=0.28:smoothing=15"
        crisp_sharp = "unsharp=3:3:0.35:3:3:0.0"

    if lut_files:
        return f"{denoise},{auto_wb_exp},lut3d=file='{lut_files[0]}':interp=trilinear,eq=contrast=1.05:saturation=1.08,{crisp_sharp}"

    presets = {
        "cinematic": (
            f"{denoise},{auto_wb_exp},"
            "colorbalance=rs=-0.03:gs=0.02:bs=0.05:rh=0.04:gh=0.02:bh=-0.03,"
            f"eq=contrast=1.08:saturation=1.18:gamma=1.01,{crisp_sharp},vignette=PI/5"
        ),
        "natural": f"{denoise},{auto_wb_exp},eq=contrast=1.04:saturation=1.06,{crisp_sharp}",
        "vibrant": f"{denoise},{auto_wb_exp},eq=contrast=1.10:saturation=1.26,{crisp_sharp}",
        "none": f"{denoise},{auto_wb_exp}",
    }
    return presets.get(color_grade, presets["cinematic"])


def run_encode(
    clip_path: str,
    st: float,
    cd: float,
    is_complex: bool,
    v_filter: str,
    has_audio: bool,
    smart_audio: bool,
    out_path: str,
):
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

        if is_complex:
            cmd = [
                "ffmpeg", "-y", "-ss", str(st), "-t", str(cd), "-i", clip_path,
                "-filter_complex", v_filter, "-map", "[vout]", "-map", "0:a:0",
                "-af", af_str, "-r", "30",
                "-c:v", "libx264", "-preset", "fast", "-crf", "23", "-maxrate", "6500k", "-bufsize", "13000k", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-ar", "44100", "-ac", "2", "-b:a", "128k", "-shortest", out_path,
            ]
        else:
            cmd = [
                "ffmpeg", "-y", "-ss", str(st), "-t", str(cd), "-i", clip_path,
                "-vf", v_filter, "-af", af_str, "-r", "30",
                "-c:v", "libx264", "-preset", "fast", "-crf", "23", "-maxrate", "6500k", "-bufsize", "13000k", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-ar", "44100", "-ac", "2", "-b:a", "128k", "-shortest", out_path,
            ]
    else:
        if is_complex:
            cmd = [
                "ffmpeg", "-y", "-ss", str(st), "-t", str(cd), "-i", clip_path,
                "-f", "lavfi", "-t", str(cd), "-i", "anullsrc=channel_layout=stereo:sample_rate=44100",
                "-filter_complex", v_filter, "-map", "[vout]", "-map", "1:a:0", "-r", "30",
                "-c:v", "libx264", "-preset", "fast", "-crf", "23", "-maxrate", "6500k", "-bufsize", "13000k", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-ar", "44100", "-ac", "2", "-b:a", "128k", "-shortest", out_path,
            ]
        else:
            cmd = [
                "ffmpeg", "-y", "-ss", str(st), "-t", str(cd), "-i", clip_path,
                "-f", "lavfi", "-t", str(cd), "-i", "anullsrc=channel_layout=stereo:sample_rate=44100",
                "-vf", v_filter, "-map", "0:v:0", "-map", "1:a:0", "-r", "30",
                "-c:v", "libx264", "-preset", "fast", "-crf", "23", "-maxrate", "6500k", "-bufsize", "13000k", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-ar", "44100", "-ac", "2", "-b:a", "128k", "-shortest", out_path,
            ]
    return subprocess.run(cmd, capture_output=True, text=True)


def merge_clips(parts: list, transition_style: str, out_path: str):
    """Merge encoded clips using snappy xfade/acrossfade transitions or fast concat."""
    valid_transitions = {"fade", "dissolve", "slideleft", "wipeleft"}
    if transition_style in valid_transitions and len(parts) > 1:
        durs = [get_info(p)[2] for p in parts]
        min_d = min(durs)
        td = round(min(0.24, max(0.14, min_d * 0.20)), 3)
        if min_d > td * 2.1:
            print(f"✨ '{transition_style}' ട്രാൻസിഷൻ ({td}s) ഉപയോഗിച്ച് ക്ലിപ്പുകൾ കൂട്ടിച്ചേർക്കുന്നു...", flush=True)
            cmd = ["ffmpeg", "-y"]
            for p in parts:
                cmd.extend(["-i", p])

            v_filters = []
            a_filters = []
            cur_v = "[0:v]"
            cur_a = "[0:a]"
            cum_dur = durs[0]

            for i in range(1, len(parts)):
                offset = max(0.0, round(cum_dur - td, 3))
                next_v = f"[v{i}]"
                next_a = f"[a{i}]"
                v_filters.append(
                    f"{cur_v}[{i}:v]xfade=transition={transition_style}:duration={td}:offset={offset:.3f}{next_v}"
                )
                a_filters.append(f"{cur_a}[{i}:a]acrossfade=d={td}:c1=tri:c2=tri{next_a}")
                cur_v = next_v
                cur_a = next_a
                cum_dur = offset + durs[i]

            fc = ";".join(v_filters + a_filters)
            cmd.extend(
                [
                    "-filter_complex", fc,
                    "-map", cur_v, "-map", cur_a,
                    "-c:v", "libx264", "-preset", "fast", "-crf", "23", "-maxrate", "6500k", "-bufsize", "13000k", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-ar", "44100", "-ac", "2", "-b:a", "128k",
                    out_path,
                ]
            )
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode == 0 and os.path.exists(out_path) and os.path.getsize(out_path) > 1024:
                return
            print(f"⚠️ xfade ട്രാൻസിഷൻ പരാജയപ്പെട്ടു ({res.stderr[-200:]}), സാധാരണ concat ഉപയോഗിക്കുന്നു...", flush=True)

    with open("work/list.txt", "w", encoding="utf-8") as f:
        for p in parts:
            f.write(f"file '{os.path.abspath(p)}'\n")

    merge_res = subprocess.run(
        ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", "work/list.txt", "-c", "copy", out_path],
        capture_output=True,
        text=True,
    )
    if merge_res.returncode != 0:
        raise RuntimeError(f"Merge failed: {merge_res.stderr}")


def write_hook_ass(hook_text: str, W: int, H: int, total_dur: float, ass_path: str):
    """Generate an ASS subtitle file for opening hook text (supports Malayalam & English via libass)."""
    safe_text = hook_text.replace("\\", "\\\\").replace("{", "\\{").replace("}", "\\}").replace("\n", "\\N")
    end_sec = min(3.2, max(1.2, total_dur - 0.3))
    end_ts = f"0:00:{end_sec:05.2f}"
    font_size = int(W * 0.062) if H >= W else int(H * 0.062)
    margin_v = int(H * 0.14)
    margin_lr = int(W * 0.07)

    ass_content = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {W}
PlayResY: {H}
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Hook,Noto Sans Malayalam,{font_size},&H00FFFFFF,&H000000FF,&H00000000,&H90000000,-1,0,0,0,100,100,0,0,1,4,2,8,{margin_lr},{margin_lr},{margin_v},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
Dialogue: 0,0:00:00.20,{end_ts},Hook,,0,0,0,,{{\\fad(250,350)}}{safe_text}
"""
    with open(ass_path, "w", encoding="utf-8") as f:
        f.write(ass_content)


def main():
    os.makedirs("raw", exist_ok=True)
    os.makedirs("work", exist_ok=True)

    print(f"📥 Google Drive-ൽ നിന്ന് ഫയലുകൾ ഡൗൺലോഡ് ചെയ്യുന്നു ({SAFE_TITLE})...", flush=True)
    os.system(f'gdown --folder "{DRIVE_LINK}" -O raw --continue')

    all_files = sorted(glob.glob("raw/**/*.*", recursive=True))
    clips = [
        c
        for c in all_files
        if c.lower().endswith(VIDEO_EXTS)
        and not os.path.basename(c).startswith(SAFE_TITLE)
        and not os.path.basename(c).startswith("Edited_Vlog")
    ]
    bgm = [f for f in all_files if f.lower().endswith(AUDIO_EXTS)]
    lut_files = [f for f in all_files if f.lower().endswith(".cube")]
    watermark_files = [
        f for f in all_files if os.path.basename(f).lower() in ("watermark.png", "logo.png")
    ]
    watermark_path = watermark_files[0] if watermark_files else None

    print(
        f"📂 കണ്ടെത്തിയ ഫയലുകൾ: {len(clips)} വീഡിയോ, {len(bgm)} ഓഡിയോ/BGM, {len(lut_files)} LUT",
        flush=True,
    )
    if bgm:
        print(f"🎵 BGM ഫയൽ: {os.path.basename(bgm[0])} (Audio Mode: {AUDIO_MODE})", flush=True)
    else:
        other_files = [os.path.basename(f) for f in all_files if not f.lower().endswith(VIDEO_EXTS)]
        print(f"⚠️ BGM ഓഡിയോ ഫയൽ കണ്ടെത്തിയില്ല! മറ്റ് ഫയലുകൾ: {other_files}", flush=True)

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

    # Prepare clean BGM WAV if BGM is available and not original_only
    bgm_wav = None
    actual_bgm_start = BGM_START
    if bgm and AUDIO_MODE != "original_only":
        bgm_wav, actual_bgm_start = prepare_bgm_wav(bgm[0], BGM_START, "work/bgm_ready.wav")

    # Determine per-clip target durations (BGM Beat-Sync when BGM is ready)
    if bgm_wav:
        print(f"🥁 BGM Beat-Sync പരിശോധിക്കുന്നു (Start: {actual_bgm_start:.1f}s)...", flush=True)
        cut_durations = detect_beat_cut_durations(bgm_wav, CLIP_SECONDS, len(valid_items))
    else:
        cut_durations = [CLIP_SECONDS] * len(valid_items)

    if lut_files:
        print(f"🎨 Denoise + Custom LUT: {os.path.basename(lut_files[0])} | Framing: {FILL_MODE}", flush=True)
    else:
        print(f"🎨 Denoise + Preset: {COLOR_GRADE} | Framing: {FILL_MODE}", flush=True)

    parts, idx_p = [], 0
    for (c, info), target_cd in zip(valid_items, cut_durations):
        orig_w, orig_h, d, has_audio = info
        cname = os.path.basename(c)

        cd = min(d, target_cd)
        st = pick_smart_window(c, d, cd)
        is_landscape_to_vertical = (orig_w > orig_h) and (H > W)
        mode_note = " (Anti-Double-Zoom Active)" if is_landscape_to_vertical and FILL_MODE == "crop" else ""
        print(f"✂️ [{cname}] ({d:.1f}s) -> Smart Pick: {st:.2f}s മുതൽ {cd:.2f}s എടുക്കുന്നു{mode_note}", flush=True)

        color_filter = build_color_filter(COLOR_GRADE, lut_files, is_landscape_to_vertical)
        stab_opts = "smoothing=14:zoom=0:optzoom=0" if is_landscape_to_vertical else "smoothing=14:zoom=3"

        trf, out = f"work/t_{idx_p}.trf", f"work/p_{idx_p:04d}.mp4"
        det_mode = "pad" if is_landscape_to_vertical else ("crop" if FILL_MODE == "crop" else "pad")
        _, sp_det = build_video_filter(W, H, det_mode, "", is_landscape_to_vertical=False)

        det = subprocess.run(
            [
                "ffmpeg", "-y", "-ss", str(st), "-t", str(cd), "-i", c,
                "-vf", f"{sp_det},vidstabdetect=shakiness=5:accuracy=8:result={trf}",
                "-f", "null", "-",
            ],
            capture_output=True,
            text=True,
        )

        if det.returncode == 0 and os.path.exists(trf):
            post_primary = f"vidstabtransform=input={trf}:{stab_opts},{color_filter}"
        else:
            post_primary = color_filter

        is_complex, vf_primary = build_video_filter(W, H, FILL_MODE, post_primary, is_landscape_to_vertical)
        res = run_encode(c, st, cd, is_complex, vf_primary, has_audio, True, out)
        if res.returncode != 0 or not os.path.exists(out) or os.path.getsize(out) < 1024:
            safe_post = "hqdn3d=2.0:1.5:3.5:2.5,eq=contrast=1.05:saturation=1.10"
            is_c_safe, vf_safe = build_video_filter(W, H, FILL_MODE, safe_post, is_landscape_to_vertical)
            res = run_encode(c, st, cd, is_c_safe, vf_safe, has_audio, False, out)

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
    merge_clips(parts, TRANSITION_STYLE, "work/merged.mp4")

    _, _, total_dur, _ = get_info("work/merged.mp4")
    enable_fades = total_dur > 2.5

    # Final pass: Hook Text + Watermark + Smooth Intro/Outro Fades + 10% Video / Full BGM Audio Mix + Bitrate Cap
    cmd = ["ffmpeg", "-y", "-i", "work/merged.mp4"]
    next_idx = 1
    bgm_idx = None
    wm_idx = None

    if bgm_wav:
        cmd.extend(["-stream_loop", "-1", "-i", bgm_wav])
        bgm_idx = next_idx
        next_idx += 1

    if watermark_path:
        cmd.extend(["-i", watermark_path])
        wm_idx = next_idx
        next_idx += 1

    fc_parts = []
    v_cur = "[0:v]"
    v_filters = []

    if HOOK_TEXT:
        ass_path = "work/hook.ass"
        write_hook_ass(HOOK_TEXT, W, H, total_dur, ass_path)
        print(f"📝 Opening Hook Text ചേർക്കുന്നു: {HOOK_TEXT}", flush=True)
        v_filters.append(f"ass={ass_path}")

    if enable_fades:
        v_fade_st = max(0.0, total_dur - 1.0)
        v_filters.append("fade=t=in:st=0:d=0.35")
        v_filters.append(f"fade=t=out:st={v_fade_st:.2f}:d=1.0")

    if v_filters:
        fc_parts.append(f"{v_cur}{','.join(v_filters)}[vbase]")
        v_cur = "[vbase]"

    if wm_idx is not None:
        wm_w = max(80, int(W * 0.14))
        print(f"🏷️ Watermark ചേർക്കുന്നു: {os.path.basename(watermark_path)}", flush=True)
        fc_parts.append(f"[{wm_idx}:v]scale={wm_w}:-1,format=rgba,colorchannelmixer=aa=0.85[wm]")
        fc_parts.append(f"{v_cur}[wm]overlay=W-w-36:36[vfinal]")
        v_cur = "[vfinal]"

    need_v_reencode = v_cur != "[0:v]"

    a_fades = (
        f",afade=t=in:st=0:d=0.35,afade=t=out:st={max(0.0, total_dur - 1.2):.2f}:d=1.2"
        if enable_fades
        else ""
    )
    if bgm_idx is not None and AUDIO_MODE == "bgm_only":
        print(f"🎵 BGM Only (100% Music) മോഡ് ({os.path.basename(bgm[0])}, Start: {actual_bgm_start:.1f}s)...", flush=True)
        fc_parts.append(
            f"[{bgm_idx}:a]aformat=sample_rates=44100:channel_layouts=stereo,"
            f"loudnorm=I=-15:TP=-1.5:LRA=11,volume=1.0{a_fades}[afinal]"
        )
        a_cur = "[afinal]"
    elif bgm_idx is not None:
        print(
            f"🎵 10% വീഡിയോ ശബ്ദം + ഫുൾ മ്യൂസിക് മിക്സ് ({os.path.basename(bgm[0])}, Start: {actual_bgm_start:.1f}s)...",
            flush=True,
        )
        fc_parts.append("[0:a]volume=0.10[orig]")
        fc_parts.append(
            f"[{bgm_idx}:a]aformat=sample_rates=44100:channel_layouts=stereo,"
            f"loudnorm=I=-15:TP=-1.5:LRA=11,volume=0.95[bg]"
        )
        fc_parts.append(
            f"[orig][bg]amix=inputs=2:duration=first:dropout_transition=2:normalize=0,"
            f"alimiter=limit=0.95{a_fades}[afinal]"
        )
        a_cur = "[afinal]"
    else:
        if AUDIO_MODE == "bgm_only" and not bgm_wav:
            print("⚠️ BGM ഫയൽ ലഭ്യമല്ലാത്തതിനാൽ ഒറിജിനൽ ഓഡിയോ ഉപയോഗിക്കുന്നു.", flush=True)
        elif AUDIO_MODE == "original_only":
            print("🔊 Original Audio Only മോഡ് ഉപയോഗിക്കുന്നു.", flush=True)
        if enable_fades:
            fc_parts.append(
                f"[0:a]afade=t=in:st=0:d=0.35,afade=t=out:st={max(0.0, total_dur - 1.2):.2f}:d=1.2[afinal]"
            )
            a_cur = "[afinal]"
        else:
            a_cur = "0:a"

    if fc_parts:
        cmd.extend(["-filter_complex", ";".join(fc_parts)])
        cmd.extend(["-map", v_cur if need_v_reencode else "0:v", "-map", a_cur])
        if need_v_reencode:
            cmd.extend([
                "-c:v", "libx264", "-preset", "medium", "-crf", "24",
                "-maxrate", "5500k", "-bufsize", "11000k", "-pix_fmt", "yuv420p",
            ])
        else:
            cmd.extend(["-c:v", "copy"])
        if a_cur != "0:a":
            cmd.extend(["-c:a", "aac", "-ar", "44100", "-ac", "2", "-b:a", "128k"])
        else:
            cmd.extend(["-c:a", "copy"])
        cmd.extend(["-movflags", "+faststart", "-t", f"{total_dur:.3f}", "-shortest", FINAL_FILE])

        final_res = subprocess.run(cmd, capture_output=True, text=True)
        if final_res.returncode != 0 or not os.path.exists(FINAL_FILE) or os.path.getsize(FINAL_FILE) < 1024:
            print(f"⚠️ Final polish pass failed:\n{final_res.stderr[-600:]}", flush=True)
            if bgm_wav:
                print("🔁 BGM മാത്രം ചേർത്ത് fallback ശ്രമിക്കുന്നു...", flush=True)
                fb_af = (
                    f"[1:a]volume=1.0{a_fades}[aout]"
                    if AUDIO_MODE == "bgm_only"
                    else f"[0:a]volume=0.10[orig];[1:a]volume=0.95[bg];[orig][bg]amix=inputs=2:duration=first:normalize=0,alimiter=limit=0.95{a_fades}[aout]"
                )
                fb_res = subprocess.run(
                    [
                        "ffmpeg", "-y", "-i", "work/merged.mp4", "-stream_loop", "-1", "-i", bgm_wav,
                        "-filter_complex", fb_af, "-map", "0:v", "-map", "[aout]",
                        "-c:v", "copy", "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart",
                        "-t", f"{total_dur:.3f}", "-shortest", FINAL_FILE,
                    ],
                    capture_output=True,
                    text=True,
                )
                if fb_res.returncode != 0 or not os.path.exists(FINAL_FILE):
                    print(f"⚠️ BGM fallback failed:\n{fb_res.stderr[-400:]}", flush=True)
                    shutil.move("work/merged.mp4", FINAL_FILE)
            else:
                shutil.move("work/merged.mp4", FINAL_FILE)
    else:
        shutil.move("work/merged.mp4", FINAL_FILE)

    size_mb = os.path.getsize(FINAL_FILE) / (1024 * 1024)
    print(f"📦 ഫൈനൽ വീഡിയോ സൈസ്: {size_mb:.1f} MB ({total_dur:.1f}s)", flush=True)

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
