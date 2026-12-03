import glob
import json
import os
import re
import shutil
import subprocess
from datetime import datetime, timedelta, timezone

import requests

DRIVE_LINK = os.environ.get("DRIVE_LINK", "").strip()
RAW_TITLE = os.environ.get("VIDEO_TITLE", "Highlight_Short").strip()
SAFE_TITLE = re.sub(r"[^a-zA-Z0-9_-]", "_", RAW_TITLE) or "Highlight_Short"
CLIP_SECONDS = float(os.environ.get("CLIP_SECONDS", "3") or "3")
ASPECT_RATIO = os.environ.get("ASPECT_RATIO", "vertical").strip()
COLOR_GRADE = os.environ.get("COLOR_GRADE", "cinematic").strip()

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

    infos = [get_info(c) for c in clips]
    if ASPECT_RATIO == "vertical":
        W, H = (1080, 1920)
    else:
        W, H = (1080, 1920) if infos[0][1] > infos[0][0] else (1920, 1080)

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
    for c, info in zip(clips, infos):
        _, _, d, has_audio = info
        cname = os.path.basename(c)
        if d <= 0.4:
            continue

        cd = min(d, CLIP_SECONDS)
        st = max(0.0, (d - cd) / 2.0) if d > (cd + 1.0) else 0.0
        print(f"✂️ [{cname}] ({d:.1f}s) -> {st:.2f}s മുതൽ {cd:.2f}s എടുക്കുന്നു", flush=True)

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
        raise RuntimeError("No valid 3-second video segments were rendered!")

    print(f"✅ ആകെ {len(parts)} ക്ലിപ്പുകളിൽ നിന്നുള്ള 3-സെക്കൻഡ് കട്ടുകൾ കൂട്ടിച്ചേർക്കുന്നു...", flush=True)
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

    # Smart BGM Ducking
    if bgm:
        print(f"🎵 Smart Audio Ducking ഉപയോഗിച്ച് BGM ചേർക്കുന്നു ({os.path.basename(bgm[0])})...", flush=True)
        duck_filter = (
            "[1:a]aformat=sample_rates=44100:channel_layouts=stereo,volume=0.25[bg];"
            "[0:a]asplit=2[orig][sc];"
            "[bg][sc]sidechaincompress=threshold=0.035:ratio=6:attack=150:release=800[bg_ducked];"
            "[orig][bg_ducked]amix=inputs=2:duration=first:dropout_transition=2[aout]"
        )
        bgm_res = subprocess.run(
            [
                "ffmpeg", "-y", "-i", "work/merged.mp4", "-stream_loop", "-1", "-i", bgm[0],
                "-filter_complex", duck_filter,
                "-map", "0:v", "-map", "[aout]", "-c:v", "copy", "-c:a", "aac", "-b:a", "128k", "-shortest", FINAL_FILE,
            ],
            capture_output=True,
            text=True,
        )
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
