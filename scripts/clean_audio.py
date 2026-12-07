import glob
import os
import re
import subprocess
from datetime import datetime, timedelta, timezone

import numpy as np
import requests
import soundfile as sf

try:
    import noisereduce as nr
except ImportError:
    nr = None

DRIVE_LINK = os.environ.get("DRIVE_LINK", "").strip()
RAW_PREFIX = os.environ.get("OUTPUT_PREFIX", "Clean_Audio").strip()
SAFE_PREFIX = re.sub(r"[^a-zA-Z0-9_-]", "_", RAW_PREFIX) or "Clean_Audio"
NOISE_LEVEL = os.environ.get("NOISE_LEVEL", "medium").strip().lower()
VOICE_CLARITY = os.environ.get("VOICE_CLARITY", "studio").strip().lower()
OUTPUT_FORMAT = os.environ.get("OUTPUT_FORMAT", "mp3").strip().lower()
EXTRACT_FROM_VIDEO = os.environ.get("EXTRACT_FROM_VIDEO", "false").strip().lower() == "true"

AUDIO_EXTS = (".mp3", ".wav", ".m4a", ".aac", ".ogg", ".opus", ".flac", ".webm", ".amr", ".wma")
VIDEO_EXTS = (".mp4", ".mov", ".mkv")

if OUTPUT_FORMAT not in ("mp3", "wav", "m4a"):
    OUTPUT_FORMAT = "mp3"

ist = timezone(timedelta(hours=5, minutes=30))
timestamp = datetime.now(ist).strftime("%Y%m%d_%H%M")


def decode_to_wav(src_path: str, wav_path: str) -> bool:
    """Extract and decode any audio/video file to clean 44.1kHz PCM WAV."""
    res = subprocess.run(
        [
            "ffmpeg", "-y", "-i", src_path,
            "-vn", "-ar", "44100", "-c:a", "pcm_s16le", wav_path,
        ],
        capture_output=True,
        text=True,
    )
    if res.returncode != 0 or not os.path.exists(wav_path) or os.path.getsize(wav_path) < 1024:
        print(f"⚠️ Decode failed for {os.path.basename(src_path)}: {res.stderr[-250:]}", flush=True)
        return False
    return True


def apply_spectral_denoise(in_wav: str, out_wav: str, noise_level: str) -> str:
    """Apply spectral gating noise cancellation via noisereduce (handles mono & stereo)."""
    if nr is None:
        print("⚠️ noisereduce ലഭ്യമല്ല, FFmpeg afftdn മാത്രം ഉപയോഗിക്കുന്നു.", flush=True)
        return in_wav

    prop_map = {
        "light": 0.60,
        "medium": 0.80,
        "strong": 0.92,
    }
    prop_decrease = prop_map.get(noise_level, 0.80)
    stationary = noise_level == "light"

    try:
        data, sr = sf.read(in_wav, dtype="float32", always_2d=True)
        # noisereduce expects (channels, samples) for multi-channel audio
        y = data.T if data.shape[1] > 1 else data[:, 0]
        reduced = nr.reduce_noise(
            y=y,
            sr=sr,
            stationary=stationary,
            prop_decrease=prop_decrease,
            n_fft=2048,
        )
        out_data = reduced.T if data.shape[1] > 1 else reduced
        out_data = np.clip(out_data, -1.0, 1.0)
        sf.write(out_wav, out_data, sr, subtype="PCM_16")
        return out_wav
    except Exception as exc:
        print(f"⚠️ Spectral denoise skipped ({exc}); falling back to FFmpeg denoise.", flush=True)
        return in_wav


def build_clarity_filter(noise_level: str, voice_clarity: str) -> str:
    """Build FFmpeg broadcast voice clarity EQ + compression + loudness chain."""
    pre_denoise = []
    if noise_level == "strong":
        pre_denoise.append("afftdn=nf=-22:tn=1")
    elif noise_level == "medium":
        pre_denoise.append("afftdn=nf=-28:tn=1")

    if voice_clarity == "podcast":
        clarity = [
            "highpass=f=75",
            "lowpass=f=14500",
            "equalizer=f=140:t=q:w=1.2:g=2.0",
            "equalizer=f=260:t=q:w=1.2:g=-2.5",
            "equalizer=f=2800:t=q:w=1.1:g=3.0",
            "equalizer=f=8000:t=q:w=1.0:g=1.5",
            "acompressor=threshold=-20dB:ratio=3.2:attack=15:release=180:makeup=2",
            "alimiter=limit=0.95",
            "loudnorm=I=-16:TP=-1.5:LRA=9",
        ]
    elif voice_clarity == "natural":
        clarity = [
            "highpass=f=80",
            "lowpass=f=15500",
            "acompressor=threshold=-22dB:ratio=2.2:attack=20:release=200:makeup=1",
            "alimiter=limit=0.95",
            "loudnorm=I=-16:TP=-1.5:LRA=11",
        ]
    else:  # studio (default)
        clarity = [
            "highpass=f=85",
            "lowpass=f=14500",
            "equalizer=f=220:t=q:w=1.2:g=-2.5",
            "equalizer=f=3200:t=q:w=1.1:g=3.5",
            "equalizer=f=8500:t=q:w=1.0:g=2.0",
            "acompressor=threshold=-20dB:ratio=3:attack=15:release=180:makeup=2",
            "alimiter=limit=0.95",
            "loudnorm=I=-16:TP=-1.5:LRA=11",
        ]

    return ",".join(pre_denoise + clarity)


def encode_final_audio(in_wav: str, out_path: str, af_chain: str, out_fmt: str) -> bool:
    """Apply clarity chain and encode to MP3, WAV, or M4A."""
    cmd = ["ffmpeg", "-y", "-i", in_wav, "-af", af_chain, "-ar", "44100"]
    if out_fmt == "wav":
        cmd.extend(["-c:a", "pcm_s16le", out_path])
    elif out_fmt == "m4a":
        cmd.extend(["-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", out_path])
    else:
        cmd.extend(["-c:a", "libmp3lame", "-b:a", "192k", out_path])

    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0 or not os.path.exists(out_path) or os.path.getsize(out_path) < 1024:
        print(f"⚠️ Final encode failed: {res.stderr[-300:]}", flush=True)
        return False
    return True


def get_drive_access_token() -> tuple:
    cid = os.environ.get("GDRIVE_CLIENT_ID")
    csec = os.environ.get("GDRIVE_CLIENT_SECRET")
    rtok = os.environ.get("GDRIVE_REFRESH_TOKEN")
    m = re.search(r"folders/([a-zA-Z0-9_-]+)", DRIVE_LINK)
    if not (cid and csec and rtok and m):
        raise RuntimeError("Google Drive Secrets അല്ലെങ്കിൽ Folder Link കൃത്യമല്ല!")

    tok_res = requests.post(
        "https://oauth2.googleapis.com/token",
        data={
            "client_id": cid,
            "client_secret": csec,
            "refresh_token": rtok,
            "grant_type": "refresh_token",
        },
    ).json()
    if "access_token" not in tok_res:
        raise RuntimeError(f"Drive OAuth token error: {tok_res}")
    return tok_res["access_token"], m.group(1)


def upload_to_drive(file_path: str, folder_id: str, access_token: str):
    file_name = os.path.basename(file_path)
    meta = {"name": file_name, "parents": [folder_id]}
    init_res = requests.post(
        "https://www.googleapis.com/upload/drive/v3/files?uploadType=resumable",
        headers={"Authorization": f"Bearer {access_token}", "Content-Type": "application/json"},
        json=meta,
    )
    upload_url = init_res.headers["Location"]
    with open(file_path, "rb") as f_data:
        up = requests.put(upload_url, data=f_data)
    if up.status_code not in (200, 201):
        raise RuntimeError(f"Drive upload failed for {file_name}: {up.status_code} {up.text}")


def main():
    os.makedirs("raw", exist_ok=True)
    os.makedirs("work", exist_ok=True)
    os.makedirs("out", exist_ok=True)

    print("📥 Google Drive ഫോൾഡറിൽ നിന്ന് ഓഡിയോ ഫയലുകൾ ഡൗൺലോഡ് ചെയ്യുന്നു...", flush=True)
    os.system(f'gdown --folder "{DRIVE_LINK}" -O raw --continue')

    all_files = sorted(glob.glob("raw/**/*.*", recursive=True))
    audio_files = [
        f
        for f in all_files
        if f.lower().endswith(AUDIO_EXTS)
        and not os.path.basename(f).startswith(SAFE_PREFIX)
    ]
    video_files = [
        f
        for f in all_files
        if f.lower().endswith(VIDEO_EXTS)
        and not os.path.basename(f).startswith(SAFE_PREFIX)
    ]

    targets = list(audio_files)
    if EXTRACT_FROM_VIDEO or (not targets and video_files):
        if not targets and video_files:
            print("ℹ️ ഓഡിയോ ഫയലുകൾ കണ്ടെത്തിയില്ല; വീഡിയോ ഫയലുകളിൽ നിന്ന് ഓഡിയോ എടുത്ത് ക്ലീൻ ചെയ്യുന്നു.", flush=True)
        targets.extend(video_files)

    print(
        f"📂 കണ്ടെത്തിയ ഫയലുകൾ: {len(audio_files)} ഓഡിയോ, {len(video_files)} വീഡിയോ | പ്രോസസ്സ് ചെയ്യുന്നത്: {len(targets)}",
        flush=True,
    )
    if not targets:
        raise FileNotFoundError("No audio files found in Drive folder! Check folder link and permissions.")

    access_token, folder_id = get_drive_access_token()
    af_chain = build_clarity_filter(NOISE_LEVEL, VOICE_CLARITY)
    print(
        f"🎙️ Settings -> Noise Level: {NOISE_LEVEL} | Clarity: {VOICE_CLARITY} | Output: .{OUTPUT_FORMAT}",
        flush=True,
    )

    uploaded = 0
    for idx, src in enumerate(targets, start=1):
        base = os.path.splitext(os.path.basename(src))[0]
        safe_base = re.sub(r"[^a-zA-Z0-9_-]", "_", base) or f"track_{idx}"
        out_name = f"{SAFE_PREFIX}_{safe_base}_{timestamp}.{OUTPUT_FORMAT}"
        out_path = os.path.join("out", out_name)

        raw_wav = os.path.join("work", f"raw_{idx}.wav")
        nr_wav = os.path.join("work", f"nr_{idx}.wav")

        print(f"🧹 [{idx}/{len(targets)}] ക്ലീൻ ചെയ്യുന്നു: {os.path.basename(src)}", flush=True)
        if not decode_to_wav(src, raw_wav):
            continue

        denoised_wav = apply_spectral_denoise(raw_wav, nr_wav, NOISE_LEVEL)
        if not encode_final_audio(denoised_wav, out_path, af_chain, OUTPUT_FORMAT):
            continue

        size_mb = os.path.getsize(out_path) / (1024 * 1024)
        print(f"☁️ അപ്‌ലോഡ് ചെയ്യുന്നു: {out_name} ({size_mb:.2f} MB)...", flush=True)
        upload_to_drive(out_path, folder_id, access_token)
        print(f"🎉 സേവ് ആയി: {out_name}", flush=True)
        uploaded += 1

    if uploaded == 0:
        raise RuntimeError("No audio files could be cleaned and uploaded!")

    print(f"✅ ആകെ {uploaded} ഓഡിയോ ഫയലുകൾ ക്ലീൻ ചെയ്ത് Google Drive-ൽ അപ്‌ലോഡ് ചെയ്തു!", flush=True)


if __name__ == "__main__":
    main()
