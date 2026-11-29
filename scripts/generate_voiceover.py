import asyncio
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from google import genai
from google.genai import types
from google.oauth2.credentials import Credentials
from google.auth.transport.requests import Request
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload, MediaIoBaseDownload


OUTPUT_DIR = Path("output_scripts")
TEMP_DIR = Path("temp_video")
DEFAULT_MALAYALAM_VOICE = "ml-IN-MidhunNeural"


def ensure_ffmpeg_tools():
    """Ensure both ffmpeg and ffprobe are available on PATH."""
    if shutil.which("ffmpeg") and shutil.which("ffprobe"):
        return
    print("Installing static-ffmpeg for ffmpeg/ffprobe support...", flush=True)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "static-ffmpeg"])
    import static_ffmpeg

    static_ffmpeg.add_paths(weak=True)


def ensure_edge_tts():
    try:
        import edge_tts  # noqa: F401
        return edge_tts
    except ImportError:
        print("Installing edge-tts for Malayalam voiceover audio generation...", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "edge-tts"])
        import edge_tts  # noqa: F401
        return edge_tts


def get_media_duration(file_path: Path) -> float:
    """Return exact duration in seconds using ffprobe (with ffmpeg stderr fallback)."""
    ensure_ffmpeg_tools()
    if shutil.which("ffprobe"):
        cmd = [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(file_path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        return float(res.stdout.strip())

    # Fallback via ffmpeg -i output
    res = subprocess.run(["ffmpeg", "-i", str(file_path)], capture_output=True, text=True)
    match = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", res.stderr)
    if not match:
        raise RuntimeError(f"Could not determine media duration for {file_path.name}")
    hours, mins, secs = map(float, match.groups())
    return hours * 3600 + mins * 60 + secs


def get_drive_service():
    client_id = os.environ.get("GDRIVE_CLIENT_ID", "").strip()
    client_secret = os.environ.get("GDRIVE_CLIENT_SECRET", "").strip()
    refresh_token = os.environ.get("GDRIVE_REFRESH_TOKEN", "").strip()

    if not (client_id and client_secret and refresh_token):
        raise RuntimeError(
            "Missing Google Drive OAuth secrets (GDRIVE_CLIENT_ID, GDRIVE_CLIENT_SECRET, GDRIVE_REFRESH_TOKEN)."
        )

    # Omit explicit scopes so Google refreshes using the exact scope(s) granted to the refresh token
    creds = Credentials(
        token=None,
        refresh_token=refresh_token,
        token_uri="https://oauth2.googleapis.com/token",
        client_id=client_id,
        client_secret=client_secret,
    )
    creds.refresh(Request())
    return build("drive", "v3", credentials=creds)


def extract_drive_file_id(raw_input: str) -> str | None:
    if not raw_input:
        return None
    patterns = [
        r"/file/d/([a-zA-Z0-9_-]+)",
        r"[?&]id=([a-zA-Z0-9_-]+)",
        r"^([a-zA-Z0-9_-]{25,})$",
    ]
    for pattern in patterns:
        match = re.search(pattern, raw_input.strip())
        if match:
            return match.group(1)
    return None


def resolve_target_video(service, video_input: str, folder_id: str) -> dict:
    file_id = extract_drive_file_id(video_input)
    if file_id:
        return (
            service.files()
            .get(fileId=file_id, fields="id, name, parents, mimeType, size")
            .execute()
        )

    if video_input:
        safe_name = video_input.replace("'", "\\'")
        query = f"name = '{safe_name}' and trashed = false"
        if folder_id:
            query += f" and '{folder_id}' in parents"
        res = (
            service.files()
            .list(
                q=query,
                orderBy="createdTime desc",
                pageSize=1,
                fields="files(id, name, parents, mimeType, size)",
            )
            .execute()
        )
        files = res.get("files", [])
        if files:
            return files[0]

    # Default: pick latest Edited_Vlog_*.mp4
    query = "mimeType contains 'video/' and name contains 'Edited_Vlog_' and trashed = false"
    if folder_id:
        query += f" and '{folder_id}' in parents"

    res = (
        service.files()
        .list(
            q=query,
            orderBy="createdTime desc",
            pageSize=1,
            fields="files(id, name, parents, mimeType, size)",
        )
        .execute()
    )
    files = res.get("files", [])
    if not files:
        fallback_q = "mimeType = 'video/mp4' and trashed = false"
        res = (
            service.files()
            .list(
                q=fallback_q,
                orderBy="createdTime desc",
                pageSize=1,
                fields="files(id, name, parents, mimeType, size)",
            )
            .execute()
        )
        files = res.get("files", [])

    if not files:
        raise FileNotFoundError("No matching video found in Google Drive.")
    return files[0]


def download_drive_file(service, file_id: str, dest_path: Path):
    request = service.files().get_media(fileId=file_id)
    with open(dest_path, "wb") as fh:
        downloader = MediaIoBaseDownload(fh, request, chunksize=10 * 1024 * 1024)
        done = False
        while not done:
            status, done = downloader.next_chunk()
            if status:
                print(f"Download progress: {int(status.progress() * 100)}%", flush=True)


def upload_to_drive(service, local_path: Path, parent_id: str | None, mime_type: str) -> str:
    metadata = {"name": local_path.name}
    if parent_id:
        metadata["parents"] = [parent_id]
    media = MediaFileUpload(str(local_path), mimetype=mime_type, resumable=True)
    created = (
        service.files()
        .create(body=metadata, media_body=media, fields="id, webViewLink")
        .execute()
    )
    return created.get("webViewLink", "")


def generate_with_retry(client, uploaded_file, prompt: str, max_attempts: int = 4) -> str:
    delays = [15, 30, 60]
    last_error = None
    for attempt in range(1, max_attempts + 1):
        try:
            print(
                f"Generating Malayalam voiceover script with gemini-2.5-flash (attempt {attempt}/{max_attempts})...",
                flush=True,
            )
            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=[uploaded_file, prompt],
                config=types.GenerateContentConfig(
                    temperature=0.75,
                ),
            )
            return response.text or ""
        except Exception as err:
            last_error = err
            err_str = str(err)
            is_transient = any(
                code in err_str
                for code in ("503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED", "500", "502", "504")
            )
            if is_transient and attempt < max_attempts:
                wait_sec = delays[min(attempt - 1, len(delays) - 1)]
                print(
                    f"Gemini server busy/rate-limited ({err_str[:120]}...). Retrying in {wait_sec}s...",
                    flush=True,
                )
                time.sleep(wait_sec)
            else:
                raise
    raise last_error


def format_mm_ss(seconds: float) -> str:
    total = int(round(seconds))
    mins, secs = divmod(total, 60)
    return f"{mins:02d}:{secs:02d}"


def format_srt_timestamp(seconds: float) -> str:
    total_ms = max(0, int(round(seconds * 1000)))
    hours, rem = divmod(total_ms, 3_600_000)
    mins, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{mins:02d}:{secs:02d},{ms:03d}"


def generate_malayalam_script(
    video_path: Path, video_duration: float, style: str, extra_notes: str
) -> tuple[str, str]:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY secret is not set in GitHub repository secrets.")

    client = genai.Client(api_key=api_key)
    print(f"Uploading {video_path.name} to Gemini File API...", flush=True)
    uploaded_file = client.files.upload(file=str(video_path))

    try:
        while uploaded_file.state.name == "PROCESSING":
            print("Waiting for Gemini video processing...", flush=True)
            time.sleep(8)
            uploaded_file = client.files.get(name=uploaded_file.name)

        if uploaded_file.state.name != "ACTIVE":
            raise RuntimeError(f"Gemini file processing failed with state: {uploaded_file.state.name}")

        extra_section = f"\nCreator's Journey / Situation Notes: {extra_notes}" if extra_notes else ""
        dur_str = format_mm_ss(video_duration)

        prompt = f"""You are a charismatic, grounded Malayalam travel & lifestyle vlogger narrating your own personal experience—NOT an AI describing visuals on a screen.
Watch this entire video from start to finish first (total duration: {dur_str}, i.e. {video_duration:.1f} seconds) so you understand the **full story, route, mood, time of day, weather, and journey context**, and then write a natural, engaging Malayalam vlog voiceover script.

Style requested: {style}{extra_section}

Strict Storytelling & Timing Rules:
1. Provide TWO clearly separated sections using the exact markers `===SCRIPT_TXT===` and `===SUBTITLES_SRT===`.
2. **AUTHENTIC VLOG STORYTELLING (SHOW, DON'T JUST LABEL):**
   - Speak in **first-person conversational Malayalam** as if talking directly to a close friend watching your vlog.
   - **Understand the WHY and FEELING behind every scene:** Never merely name or report what is visible on screen.
     - *Bad (robotic scene captioning):* "ഇപ്പോൾ നമ്മൾ ഒരു പെട്രോൾ പമ്പാണ് കാണുന്നത്. അടുത്തതായി റോഡിലൂടെ ഒരു ബസ് പോകുന്നു."
     - *Good (real vlogger context):* "ദൂരയാത്രയല്ലേ, ചുരം കയറുന്നതിന് മുമ്പ് തന്നെ വണ്ടിയുടെ ടാങ്ക് ഒന്ന് ഫുൾ ആക്കുകയാണ്... ആലുവ വിട്ടപ്പോഴേക്കും റോഡിൽ നല്ല തിരക്കായി തുടങ്ങിയിട്ടുണ്ട്."
   - **BANNED CLICHÉS:** NEVER use robotic visual-description phrases like `"ഇപ്പോൾ നമ്മൾ കാണുന്നത്"`, `"ഈ ദൃശ്യത്തിൽ"`, `"അടുത്തതായി കാണാം"`, `"വീഡിയോയിൽ കാണുന്നത് പോലെ"`, or `"സ്ക്രീനിൽ കാണാം"`.
   - **Scene Bridging & Natural Flow:** Group rapid consecutive shots that belong to the same moment/beat into a single smooth narrative thought instead of choppy 2-second caption fragments. Connect one moment to the next naturally (anticipation, small observations, weather/ambience, humor, and occasional viewer engagement like `"ഒന്ന് കറങ്ങിയാലോ?"` or `"നിങ്ങൾ ഇതുവഴി പോയിട്ടുണ്ടോ?"`).
   - Use warm, contemporary, everyday spoken Malayalam—avoid stiff, bookish, or overly Sanskritized phrasing.
3. **EXACT VISUAL-ONSET SYNC:**
   - Start each vlog beat at the **exact second that moment/visual begins on screen** (`0.0s` onset) so the narration feels tightly locked to the edit without lagging behind cuts.
   - Leave natural 1–4 second breathing pauses during scenic/musical moments so the viewer can enjoy the visuals and ambient sound.
   - Ensure each spoken line is concise (~2–2.5 words per second) and finishes cleanly before the next segment's start timestamp so segments never overlap.
4. Under `===SCRIPT_TXT===`:
   - Cover the video smoothly from `00:00` to `{dur_str}`.
   - Start at `00:00` with a natural, welcoming vlog hook matching the opening mood.
   - Use `[MM:SS - MM:SS]` timestamps for each spoken segment (never exceeding `{dur_str}`), preceded by a brief one-line Malayalam context note `(ദൃശ്യം: ...)`.
5. Under `===SUBTITLES_SRT===`:
   - Output valid `.srt` subtitle blocks using standard `HH:MM:SS,mmm --> HH:MM:SS,mmm` format (for example `00:00:00,000 --> 00:00:07,000`, `00:00:08,000 --> 00:00:15,000`) matching EVERY SINGLE spoken segment from `===SCRIPT_TXT===` with clean Malayalam lines only (no scene tags).
"""

        raw_text = generate_with_retry(client, uploaded_file, prompt)
    finally:
        try:
            client.files.delete(name=uploaded_file.name)
            print("Cleaned up temporary file from Gemini File API.", flush=True)
        except Exception as cleanup_err:
            print(f"Warning: could not delete remote Gemini file: {cleanup_err}", flush=True)

    script_txt = raw_text
    srt_txt = ""
    if "===SCRIPT_TXT===" in raw_text and "===SUBTITLES_SRT===" in raw_text:
        after_script = raw_text.split("===SCRIPT_TXT===", 1)[1]
        script_part, srt_part = after_script.split("===SUBTITLES_SRT===", 1)
        script_txt = script_part.strip()
        srt_txt = re.sub(r"^```[a-zA-Z]*\n|\n```$", "", srt_part.strip()).strip()

    return script_txt, srt_txt


def _parse_any_timestamp(ts: str) -> float | None:
    """Parse HH:MM:SS,mmm / MM:SS,mmm / HH:MM:SS / MM:SS into seconds."""
    cleaned = ts.strip().replace(",", ".")
    parts = cleaned.split(":")
    try:
        if len(parts) == 3:
            return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
        if len(parts) == 2:
            return int(parts[0]) * 60 + float(parts[1])
        if len(parts) == 1:
            return float(parts[0])
    except ValueError:
        return None
    return None


def _clean_spoken_text(raw: str) -> str:
    text = re.sub(r"\(ദൃശ്യം:.*?\)", "", raw)
    text = text.replace("**", "").strip()
    return re.sub(r"\s+", " ", text).strip()


def _parse_from_srt(srt_txt: str, max_duration: float) -> list[dict]:
    segments: list[dict] = []
    if not srt_txt:
        return segments

    blocks = re.split(r"\n\s*\n", srt_txt.strip())
    for block in blocks:
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        time_line_idx = next((i for i, ln in enumerate(lines) if "-->" in ln or "->" in ln), None)
        if time_line_idx is None:
            continue
        sep = "-->" if "-->" in lines[time_line_idx] else "->"
        start_str, end_str = lines[time_line_idx].split(sep, 1)
        start_sec = _parse_any_timestamp(start_str)
        end_sec = _parse_any_timestamp(end_str)
        if start_sec is None or end_sec is None:
            continue
        start_sec = max(0.0, start_sec)
        end_sec = min(max_duration, end_sec)
        text = _clean_spoken_text(" ".join(lines[time_line_idx + 1 :]))
        if text and start_sec < max_duration:
            segments.append({"start": start_sec, "end": max(end_sec, start_sec + 1.0), "text": text})
    return segments


def _parse_from_txt(script_txt: str, max_duration: float) -> list[dict]:
    segments: list[dict] = []
    current_start = None
    current_end = None
    current_lines: list[str] = []
    # Match optional leading bullets/bold like "- **[00:08 - 00:12]**" or "[00:08 – 00:12]"
    ts_pattern = re.compile(
        r"^(?:[-*•]\s*|\d+\.\s*)?(?:\*\*)?\[?(\d{1,2}:\d{2}(?::\d{2})?(?:[.,]\d+)?)\s*[-–—]\s*(\d{1,2}:\d{2}(?::\d{2})?(?:[.,]\d+)?)\]?(?:\*\*)?:?\s*"
    )

    for raw_line in script_txt.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("(ദൃശ്യം:") or line.startswith("#"):
            continue
        m = ts_pattern.match(line)
        if m:
            if current_start is not None and current_lines:
                cleaned = _clean_spoken_text(" ".join(current_lines))
                if cleaned:
                    segments.append(
                        {
                            "start": current_start,
                            "end": min(max_duration, current_end),
                            "text": cleaned,
                        }
                    )
            s_val = _parse_any_timestamp(m.group(1))
            e_val = _parse_any_timestamp(m.group(2))
            if s_val is not None and e_val is not None and s_val < max_duration:
                current_start = max(0.0, s_val)
                current_end = e_val
                remainder = ts_pattern.sub("", line).strip()
                current_lines = [remainder] if remainder else []
            else:
                current_start = None
                current_lines = []
        elif current_start is not None:
            if not line.startswith("(ദൃശ്യം:"):
                current_lines.append(line)

    if current_start is not None and current_lines:
        cleaned = _clean_spoken_text(" ".join(current_lines))
        if cleaned:
            segments.append(
                {
                    "start": current_start,
                    "end": min(max_duration, current_end),
                    "text": cleaned,
                }
            )
    return segments


def parse_timed_segments(script_txt: str, srt_txt: str, max_duration: float) -> tuple[list[dict], bool]:
    """Parse both SRT and TXT, selecting whichever source preserves fuller timeline coverage."""
    srt_segments = _parse_from_srt(srt_txt, max_duration)
    txt_segments = _parse_from_txt(script_txt, max_duration)

    srt_unique_starts = len({round(s["start"], 1) for s in srt_segments})
    txt_unique_starts = len({round(s["start"], 1) for s in txt_segments})

    print(
        f"Parsed segments -> SRT: {len(srt_segments)} ({srt_unique_starts} timestamps), TXT: {len(txt_segments)} ({txt_unique_starts} timestamps)",
        flush=True,
    )

    used_txt_fallback = False
    if len(txt_segments) > len(srt_segments) and txt_unique_starts > 1:
        print("Using full TXT script timestamps because SRT had fewer parsed segments.", flush=True)
        segments = txt_segments
        used_txt_fallback = True
    elif srt_segments and srt_unique_starts > 1:
        segments = srt_segments
    else:
        segments = txt_segments or srt_segments
        used_txt_fallback = bool(txt_segments)

    segments.sort(key=lambda s: s["start"])
    return segments, used_txt_fallback


def render_srt_from_segments(segments: list[dict]) -> str:
    blocks = []
    for idx, seg in enumerate(segments, start=1):
        blocks.append(
            f"{idx}\n{format_srt_timestamp(seg['start'])} --> {format_srt_timestamp(seg['end'])}\n{seg['text']}"
        )
    return "\n\n".join(blocks)


async def _synthesize_segment_with_retry(
    edge_tts, text: str, voice: str, out_mp3: Path, max_retries: int = 3
) -> bool:
    for attempt in range(1, max_retries + 1):
        try:
            if out_mp3.exists():
                out_mp3.unlink()
            communicate = edge_tts.Communicate(text=text, voice=voice)
            await communicate.save(str(out_mp3))
            if out_mp3.exists() and out_mp3.stat().st_size > 0:
                return True
        except Exception as err:
            print(f"  TTS retry {attempt}/{max_retries} failed ({err}): {text[:35]}...", flush=True)
        await asyncio.sleep(0.6 * attempt)
    return False


async def _synthesize_all_segments(segments: list[dict], voice: str, work_dir: Path) -> list[Path | None]:
    edge_tts = ensure_edge_tts()
    clip_paths: list[Path | None] = []
    for idx, seg in enumerate(segments):
        raw_clip = work_dir / f"seg_{idx:03d}_raw.mp3"
        ok = await _synthesize_segment_with_retry(edge_tts, seg["text"], voice, raw_clip)
        if not ok:
            print(f"  Warning: TTS failed for segment {idx + 1:02d}: {seg['text'][:50]}", flush=True)
            clip_paths.append(None)
        else:
            clip_paths.append(raw_clip)
        await asyncio.sleep(0.15)
    return clip_paths


def build_time_synced_mp3(
    segments: list[dict],
    video_duration: float,
    output_mp3: Path,
    voice: str,
) -> bool:
    ensure_ffmpeg_tools()
    if not segments:
        print("Warning: No timed narration segments found for synced TTS audio.", flush=True)
        return False

    print(
        f"Synthesizing {len(segments)} timed Malayalam voiceover segments ({voice}) to match {video_duration:.2f}s video...",
        flush=True,
    )
    seg_dir = TEMP_DIR / "tts_segments"
    seg_dir.mkdir(parents=True, exist_ok=True)

    raw_clips = asyncio.run(_synthesize_all_segments(segments, voice, seg_dir))

    concat_entries: list[str] = []
    cursor_sec = 0.0
    spoken_count = 0

    try:
        for idx, (seg, raw_clip) in enumerate(zip(segments, raw_clips)):
            if raw_clip is None or not raw_clip.exists() or raw_clip.stat().st_size == 0:
                continue

            target_start = max(seg["start"], cursor_sec)
            if target_start >= video_duration - 0.25:
                break

            # Insert exact silence gap from current timeline cursor up to target_start
            gap_sec = target_start - cursor_sec
            if gap_sec > 0.02:
                gap_wav = seg_dir / f"gap_{idx:03d}.wav"
                subprocess.run(
                    [
                        "ffmpeg",
                        "-y",
                        "-v",
                        "error",
                        "-f",
                        "lavfi",
                        "-i",
                        f"anullsrc=r=24000:cl=mono:d={gap_sec:.4f}",
                        "-c:a",
                        "pcm_s16le",
                        str(gap_wav),
                    ],
                    check=True,
                )
                concat_entries.append(f"file '{gap_wav.resolve().as_posix()}'")
                cursor_sec += gap_sec

            next_start = (
                max(segments[idx + 1]["start"], cursor_sec + 1.0)
                if idx + 1 < len(segments)
                else video_duration
            )
            max_allowed = max(0.8, min(next_start - cursor_sec - 0.10, video_duration - cursor_sec))
            if max_allowed <= 0.25:
                continue

            raw_dur = get_media_duration(raw_clip)
            seg_wav = seg_dir / f"seg_{idx:03d}.wav"
            audio_filters = ["aresample=24000"]

            if raw_dur > max_allowed:
                speed = min(1.50, raw_dur / max_allowed)
                audio_filters.append(f"atempo={speed:.4f}")

            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-v",
                    "error",
                    "-i",
                    str(raw_clip),
                    "-ac",
                    "1",
                    "-ar",
                    "24000",
                    "-filter:a",
                    ",".join(audio_filters),
                    "-c:a",
                    "pcm_s16le",
                    str(seg_wav),
                ],
                check=True,
            )

            actual_dur = get_media_duration(seg_wav)
            if cursor_sec + actual_dur > video_duration:
                trimmed_wav = seg_dir / f"seg_{idx:03d}_trim.wav"
                remain = max(0.1, video_duration - cursor_sec)
                subprocess.run(
                    [
                        "ffmpeg",
                        "-y",
                        "-v",
                        "error",
                        "-i",
                        str(seg_wav),
                        "-t",
                        f"{remain:.4f}",
                        "-c:a",
                        "pcm_s16le",
                        str(trimmed_wav),
                    ],
                    check=True,
                )
                seg_wav = trimmed_wav
                actual_dur = get_media_duration(seg_wav)

            concat_entries.append(f"file '{seg_wav.resolve().as_posix()}'")
            print(
                f"  Segment {idx + 1:02d}: {cursor_sec:06.2f}s -> {cursor_sec + actual_dur:06.2f}s | {seg['text'][:45]}...",
                flush=True,
            )
            cursor_sec += actual_dur
            spoken_count += 1

        if spoken_count == 0 or not concat_entries:
            return False

        # Pad trailing silence so final MP3 matches exact video_duration
        tail_gap = video_duration - cursor_sec
        if tail_gap > 0.02:
            tail_wav = seg_dir / "tail_gap.wav"
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    f"anullsrc=r=24000:cl=mono:d={tail_gap:.4f}",
                    "-c:a",
                    "pcm_s16le",
                    str(tail_wav),
                ],
                check=True,
            )
            concat_entries.append(f"file '{tail_wav.resolve().as_posix()}'")

        concat_list = seg_dir / "concat_list.txt"
        concat_list.write_text("\n".join(concat_entries) + "\n", encoding="utf-8")

        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_list),
                "-c:a",
                "libmp3lame",
                "-q:a",
                "2",
                str(output_mp3),
            ],
            check=True,
        )
    finally:
        for f in seg_dir.glob("*"):
            try:
                f.unlink()
            except Exception:
                pass
        try:
            seg_dir.rmdir()
        except Exception:
            pass

    return output_mp3.exists() and output_mp3.stat().st_size > 0


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    TEMP_DIR.mkdir(parents=True, exist_ok=True)

    video_input = os.environ.get("VIDEO_INPUT", "").strip()
    style = os.environ.get(
        "VOICEOVER_STYLE",
        "Engaging, warm, conversational Malayalam travel vlog storytelling",
    ).strip()
    extra_notes = os.environ.get("EXTRA_NOTES", "").strip()
    folder_id = os.environ.get("GDRIVE_OUTPUT_FOLDER_ID", "").strip()
    tts_voice = os.environ.get("VOICEOVER_VOICE", DEFAULT_MALAYALAM_VOICE).strip() or DEFAULT_MALAYALAM_VOICE

    drive = get_drive_service()
    video_meta = resolve_target_video(drive, video_input, folder_id)
    video_id = video_meta["id"]
    video_name = video_meta["name"]
    parents = video_meta.get("parents", [])
    target_parent = parents[0] if parents else (folder_id or None)

    print(f"Target video found: {video_name}", flush=True)
    local_video = TEMP_DIR / video_name
    download_drive_file(drive, video_id, local_video)

    try:
        video_duration = get_media_duration(local_video)
        print(f"Detected exact video duration: {video_duration:.2f}s ({format_mm_ss(video_duration)})", flush=True)
        script_txt, srt_txt = generate_malayalam_script(local_video, video_duration, style, extra_notes)
    finally:
        if local_video.exists():
            local_video.unlink()
            print("Cleaned up local temporary video.", flush=True)

    segments, used_txt_fallback = parse_timed_segments(script_txt, srt_txt, video_duration)
    if (not srt_txt or used_txt_fallback) and segments:
        srt_txt = render_srt_from_segments(segments)

    stem = Path(video_name).stem
    txt_path = OUTPUT_DIR / f"{stem}_voiceover.txt"
    txt_path.write_text(script_txt + "\n", encoding="utf-8")
    txt_link = upload_to_drive(drive, txt_path, target_parent, "text/plain")
    print(f"Uploaded TXT script to Google Drive: {txt_link}", flush=True)

    if srt_txt:
        srt_path = OUTPUT_DIR / f"{stem}_voiceover.srt"
        srt_path.write_text(srt_txt + "\n", encoding="utf-8")
        srt_link = upload_to_drive(drive, srt_path, target_parent, "application/x-subrip")
        print(f"Uploaded SRT subtitles to Google Drive: {srt_link}", flush=True)

    mp3_path = OUTPUT_DIR / f"{stem}_voiceover.mp3"
    if build_time_synced_mp3(segments, video_duration, mp3_path, tts_voice):
        final_audio_dur = get_media_duration(mp3_path)
        print(f"Generated time-synced MP3 duration: {final_audio_dur:.2f}s", flush=True)
        mp3_link = upload_to_drive(drive, mp3_path, target_parent, "audio/mpeg")
        print(f"Uploaded time-synced MP3 voiceover audio to Google Drive: {mp3_link}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        sys.stdout.flush()
        print(f"\nError: {exc}", flush=True)
        sys.exit(1)
