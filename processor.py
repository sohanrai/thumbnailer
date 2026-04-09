import os
import sys
import time
import subprocess
import json
import cv2
import numpy as np
import base64
import io
import re
from typing import Optional, Tuple, List
from PIL import Image, ImageDraw, ImageFont, ImageEnhance
from google import genai
from google.genai import types
import shutil
import uuid
from rembg import remove, new_session

# --- Config ---
OUTPUT_DIR = "downloads"
os.makedirs(OUTPUT_DIR, exist_ok=True)
API_KEY = os.environ.get("GEMINI_API_KEY", "AIzaSyCwbrqC6ZyqyN8bGMBYnXoOEzqjbTHOcrk")

# --- Cached rembg session (load once, reuse) ---
_rembg_session = None
def _get_rembg_session():
    global _rembg_session
    if _rembg_session is None:
        _rembg_session = new_session("u2netp")
    return _rembg_session

THEME_PROMPTS = {
    "mrbeast": (
        "THEME: MrBeast / Hyper-Clickable. "
        "COLORS: Extremely high saturation, bright primary colors (cyan, magenta, yellow). "
        "FACES: Enlarged, highly retouched faces with extreme, exaggerated expressions (shock, joy, fear). "
        "ELEMENTS: Glowing objects, thick red arrows, big red circles, heavy drop shadows. "
        "BACKGROUND: Simplified, slightly blurred or synthetic 3D background to make subjects pop. "
        "TEXT: Max 2-3 words, massive blocky fonts with heavy outlines and 3D effects."
    ),
    "cinematic": (
        "THEME: Cinematic / Documentary. "
        "COLORS: Muted, moody, teal and orange color grading with deep shadows. "
        "FACES: Serious, dramatically lit, high-contrast silhouettes. "
        "ELEMENTS: Film grain, light leaks, dust particles, glowing edges, torn paper/collage effects. "
        "BACKGROUND: Detailed but dark, atmospheric environments. "
        "TEXT: Elegant serif or clean cinematic sans-serif, in gold, white, or glowing neon."
    ),
    "gaming": (
        "THEME: Gaming / Streamer. "
        "COLORS: Neon greens, purples, blues (Twitch-inspired). "
        "FACES: Intense reactions, placed on one side of the frame. "
        "ELEMENTS: 3D character renders, glowing loot, motion blur, hit-markers/UI elements. "
        "BACKGROUND: In-game screenshots heavily blurred or warped. "
        "TEXT: Aggressive, slanted, 'esports' style fonts with metallic/glowing textures."
    ),
    "minimalist": (
        "THEME: Tech / Minimalist. "
        "COLORS: Clean, high-contrast, dark mode (blacks/grays). "
        "FACES: Professional, looking directly at camera. "
        "ELEMENTS: Floating objects, perfect symmetry, macro details, subtle lens flares. "
        "BACKGROUND: Studio backdrops, clean wooden desks, stark gradients. "
        "TEXT: Tiny, sleek, ultra-modern font like Helvetica or Roboto (if any)."
    ),
    "drama": (
        "THEME: Drama / Tea. "
        "COLORS: High contrast, red and black (danger/urgency). "
        "FACES: Split screens, black and white vs color, crying/angry expressions. "
        "ELEMENTS: 'Censored' bars over eyes, glowing question marks, fake DM bubbles, cracked glass. "
        "BACKGROUND: Abstract dark textures, blurred courtroom/set. "
        "TEXT: Clickbaity phrases like 'IT'S OVER' or 'THE TRUTH', bold and urgent."
    ),
    "raw": (
        "THEME: Raw / Vlogger. "
        "COLORS: Natural, warm Instagram-filter style. "
        "FACES: Candid mid-action shots, laughing, looking away, or exhausted. "
        "ELEMENTS: Minimal editing, subtle film border, timestamp overlay. "
        "BACKGROUND: Real-world locations (bedroom, car, cafe) in focus. "
        "TEXT: Handwritten marker or typewriter style, personal diary feel."
    )
}

def extract_full_audio(video_path: str, output_dir: str) -> Optional[str]:
    """Extract the full audio using ffmpeg to analyze the complete narrative."""
    try:
        audio_path = os.path.join(output_dir, f"{os.path.basename(video_path)}_audio.mp3")
        cmd = [
            "ffmpeg", "-i", video_path,
            "-vn", "-acodec", "libmp3lame", "-q:a", "2",
            audio_path, "-y", "-loglevel", "error"
        ]
        subprocess.run(cmd, check=True)
        return audio_path
    except Exception as e:
        print(f"Full audio extraction failed: {e}")
        return None

def download_video(url: str, output_dir: str) -> Optional[Tuple[str, dict]]:
    """Download an Instagram URL and return file path and info."""
    import yt_dlp
    
    # Strip query parameters for cleaner input
    if "?" in url:
        url = url.split("?")[0]
    ydl_opts = {
        "format": "bestvideo+bestaudio/best",
        "outtmpl": os.path.join(output_dir, "%(uploader)s_%(id)s.%(ext)s"),
        "merge_output_format": "mp4",
        "quiet": False,
        "no_warnings": False,
        "socket_timeout": 30,
        "noprogress": True,
        "http_headers": {
            "User-Agent": (
                "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/125.0.0.0 Safari/537.36"
            ),
        },
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        try:
            info = ydl.extract_info(url, download=True)
            path = info.get('filepath') or info.get('requested_downloads', [{}])[0].get('filepath')
            return path, info
        except Exception as e:
            print(f"Error downloading {url}: {e}")
            return None



def get_analysis_timestamps(video_path: str, num_frames: int = 8) -> list[float]:
    """Gets frames specifically for narrative context (Hook + Timeline)."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return []

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = frame_count / (fps if fps > 0 else 30)
    cap.release()

    if duration <= 0:
        return []

    # 1. Capture the Hook (1s, 3s, 5s)
    hook_stamps = [0.5, 3.0, 5.0]
    hook_stamps = [ts for ts in hook_stamps if ts < duration]

    # 2. Capture the Narrative (25%, 50%, 75%, 90% of duration)
    remaining_count = num_frames - len(hook_stamps)
    if remaining_count > 0:
        timeline_stamps = list(np.linspace(duration * 0.15, duration * 0.95, remaining_count))
    else:
        timeline_stamps = []

    all_stamps = sorted(list(set(hook_stamps + timeline_stamps)))
    return all_stamps

def get_thumbnail_timestamps(video_path: str, num_thumbnails: int = 5) -> list[float]:
    """Analyzes the video for sharpness and face count constancy to pick best frames."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return []

    # Load Haar Cascade for face detection
    cascade_path = os.path.join(os.path.dirname(cv2.__file__), 'data', 'haarcascade_frontalface_default.xml')
    face_cascade = cv2.CascadeClassifier(cascade_path) if os.path.exists(cascade_path) else None

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = frame_count / (fps if fps > 0 else 30)

    # Sample more frames to understand the distribution
    sample_count = 25
    timestamps = np.linspace(0.1 * duration, duration * 0.95, sample_count)
    
    frame_data = []
    face_counts = []

    for ts in timestamps:
        cap.set(cv2.CAP_PROP_POS_MSEC, ts * 1000)
        ret, frame = cap.read()
        if not ret: continue
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # 1. Calculate sharpness
        sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()
        
        # 2. Detect faces
        num_faces = 0
        if face_cascade:
             faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5, minSize=(60, 60))
             num_faces = len(faces)
        
        frame_data.append({
            "ts": ts,
            "faces": num_faces,
            "sharpness": sharpness
        })
        face_counts.append(num_faces)

    cap.release()

    common_face_count = 1
    if face_counts:
        # Filter out 0 faces if other counts exist to prioritize frames with subjects
        filtered = [fc for fc in face_counts if fc > 0]
        source = filtered if filtered else face_counts
        from collections import Counter
        common_face_count = Counter(source).most_common(1)[0][0]


    def sort_key(data):
        face_priority = 1000 if data["faces"] == common_face_count else (500 if data["faces"] > 0 else 0)
        return (face_priority, data["sharpness"])

    frame_data.sort(key=sort_key, reverse=True)
    
    best_timestamps = []
    min_gap = duration / (num_thumbnails * 2.5) if duration > 0 else 1
    
    for item in frame_data:
        ts = item["ts"]
        if len(best_timestamps) >= num_thumbnails:
            break
        if all(abs(ts - existing_ts) > min_gap for existing_ts in best_timestamps):
            best_timestamps.append(ts)
    
    return sorted(best_timestamps)


def save_thumbnail_frames(video_path: str, timestamps: list[float], output_base: str) -> list[str]:
    """Extracts frames at the given timestamps and saves them as images."""
    video_filename = os.path.basename(video_path)
    base_name = os.path.splitext(video_filename)[0]
    thumb_dir = os.path.join(output_base, f"{base_name}_thumbnails")
    os.makedirs(thumb_dir, exist_ok=True)
    
    saved_paths = []
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return []

    for idx, ts in enumerate(timestamps, 1):
        cap.set(cv2.CAP_PROP_POS_MSEC, ts * 1000)
        ret, frame = cap.read()
        if ret:
            out_filename = f"thumb_{idx}_{ts:.2f}s.jpg"
            out_path = os.path.join(thumb_dir, out_filename)
            cv2.imwrite(out_path, frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            saved_paths.append(out_path)
    
    cap.release()
    return saved_paths

def _resize_for_api(img: Image.Image, max_dim: int = 512) -> Image.Image:
    """Downscale image before sending to Gemini to save tokens and bandwidth."""
    w, h = img.size
    if max(w, h) <= max_dim:
        return img
    scale = max_dim / max(w, h)
    return img.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)

def full_video_intel(analysis_frame_paths: list[str], audio_path: Optional[str] = None) -> dict:
    """CONSOLIDATED: Analyze entire video narrative and decide on a thumbnail-optimized title."""
    try:
        client = genai.Client(api_key=API_KEY)
        contents = []
        
        # Use all provided analysis frames (usually 8) to get full timeline context
        for path in analysis_frame_paths:
            if os.path.exists(path):
                contents.append(_resize_for_api(Image.open(path), 640))
            
        if audio_path and os.path.exists(audio_path):
            with open(audio_path, "rb") as f:
                audio_data = f.read()
            contents.append(types.Part.from_bytes(data=audio_data, mime_type="audio/mp3"))
        
        prompt = (
            "You are a viral media architect. Analyze these frames and the FULL audio of this Instagram Reel.\n\n"
            "CONTEXTUAL ANALYSIS:\n"
            "1. Listen to the audio carefully. What is being said? What is the core message or payoff?\n"
            "2. Observe the visual progression. Is there a consistent theme or is it random footage?\n\n"
            "RULES FOR TITLE GENERATION:\n"
            "- If the video is just a random clipping, meme, or footage with no clear specific message or actionable payoff, return EMPTY string for 'title'.\n"
            "- If there IS a clear message, create a hyper-specific, 3-5 word viral title best suited for a THUMBNAIL.\n"
            "- The title must create a 'Curiosity Gap' based on the video's actual payoff.\n"
            "- STRONGLY PROHIBITED: Do not use generic filler or overused clickbait templates.\n"
            "- MANDATORY: Analyze the specific characters, objects, or spoken words to create a 100% unique 3-5 word title.\n\n"
            "TASKS:\n"
            "1. TITLE: The thumbnail-optimized title (or empty string if random/no-message).\n"
            "2. VIBE: 3-5 descriptors of the video energy.\n"
            "3. BEST_FRAME_REASON: Briefly justify why a certain part of the video is the peak moment.\n\n"
            "OUTPUT FORMAT (JSON ONLY):\n"
            '{"title": "...", "vibe": "...", "reason": "..."}'
        )
        
        response = client.models.generate_content(
            model='gemini-2.0-flash-exp',
            contents=[prompt] + contents,
            config=types.GenerateContentConfig(response_mime_type="application/json")
        )
        import json
        result = json.loads(response.text)
        
        # Super Guard: Eliminate any generic 'Secret Strategy' style clones
        title = result.get("title", "").strip()
        
        # Blacklist substrings - if any exist, we clear the title
        blacklist = [
            "secret strategy", "exposed", "viral moment", "must watch", 
            "top secret", "truth revealed", "interesting find", "amazing clip",
            "revealed", "the truth", "uncovered"
        ]
        
        clean_title = re.sub(r'[^\w\s]', '', title.lower()).strip()
        if any(term in clean_title for term in blacklist) or len(title.split()) > 7:
             print(f"DEBUG: Generic/Long title detected ('{title}'), clearing to empty.")
             result["title"] = "" 
             
        return result

        
    except Exception as e:
        print(f"Deep Intel failed: {e}")
        import traceback
        traceback.print_exc()
        return {"title": "", "vibe": "Neutral", "reason": f"Error: {str(e)}"}

def generate_explicit_viral_title(frame_paths: list[str]) -> str:
    """Fallback title generator that tries one last time before giving up on text."""
    try:
        client = genai.Client(api_key=API_KEY)
        images = [Image.open(f) for f in frame_paths[:5]]
        prompt = (
            "Look at these keyframes. If this video has a specific message, write a 3-word viral thumbnail title. "
            "If it is random or lacks a clear message, return nothing. No generic filler."
        )
        response = client.models.generate_content(
            model='gemini-2.0-flash-exp',
            contents=[prompt] + images,
        )
        text = response.text.strip().replace('"', '')
        if len(text.split()) > 7 or "viral" in text.lower():
            return ""
        return text
    except:
        return ""


def select_best_frame(frame_paths: list[str], title: str) -> int:
    """Choose the best index for a thumbnail."""
    try:
        client = genai.Client(api_key=API_KEY)
        images = [Image.open(f) for f in frame_paths[:5]]
        prompt = (
            f"Video Title: '{title}'\n"
            "Analyze these 5 frames. Which index (0-4) is the best for a viral thumbnail? "
            "PRIORITY: Identify the frame with the BRIGHTEST lighting and the most SHARP, CLEAR face. "
            "Return ONLY the index number."
        )
        response = client.models.generate_content(
            model='gemini-3-flash-preview', 
            contents=[prompt] + images,
        )
        match = re.search(r'\d', response.text)
        return int(match.group()) if match else 0
    except:
        return 0

def analyze_reference_image(image_path: str) -> Optional[str]:
    """Analyze a reference thumbnail to extract its design theme, colors, and fonts."""
    try:
        client = genai.Client(api_key=API_KEY)
        img = Image.open(image_path)
        
        prompt = (
            "Analyze this reference thumbnail image. Extract exactly the following:\n"
            "1. DESIGN THEME: Overall style (e.g., minimalist, chaotic, cinematic, high-energy).\n"
            "2. COLOR PALETTE: Dominant colors (provide hex codes if possible) and their usage (e.g., background, accents).\n"
            "3. TYPOGRAPHY: Font style (serif, sans-serif, handwritten), weight (bold, thin), and effects (outline, shadow, 3D).\n"
            "4. COMPOSITION: Key layout elements (position of subject, text placement, usage of symbols/arrows).\n"
            "Provide a concise summary that can be used as a style guide for generating a new image in EXACTLY this style."
        )
        
        response = client.models.generate_content(
            model='gemini-3-flash-preview',
            contents=[prompt, img],
        )
        return response.text.strip() if response and response.text else None
    except Exception as e:
        print(f"Reference image analysis failed: {e}")
        return None

def extract_subject(image_path: str) -> Optional[Image.Image]:
    """Extract the subject using cached Lite model session."""
    try:
        input_image = Image.open(image_path)
        subject = remove(input_image, session=_get_rembg_session())
        return subject
    except Exception as e:
        print(f"Subject extraction failed: {e}")
        return None

def overlay_subject(background_path: str, subject: Image.Image, output_path: str):
    """Overlay an original extracted subject onto an AI-generated background."""
    try:
        bg = Image.open(background_path).convert("RGBA")
        
        # 9:16 vertical resolution check
        target_w, target_h = 1080, 1920
        if bg.size != (target_w, target_h):
             bg = bg.resize((target_w, target_h), Image.Resampling.LANCZOS)
             
        # Normalize subject size (Instagram reels are 9:16)
        # We assume the subject in the source frame is relative to the frame size.
        # We'll scale the subject to match the target height/width but keep aspect ratio.
        
        s_w, s_h = subject.size
        
        # Scale subject to take up a significant part of the frame (usually bottom-half or center)
        # We match heights if it's a person shot
        scale = target_h / s_h
        new_w = int(s_w * scale)
        new_h = target_h
        
        # If too wide, scale to width instead
        if new_w > target_w:
            scale = target_w / s_w
            new_w = target_w
            new_h = int(s_h * scale)
            
        subject = subject.resize((new_w, new_h), Image.Resampling.LANCZOS)
        
        # Centering subject horizontally, aligning to bottom (vibe for reels)
        x_pos = (target_w - new_w) // 2
        y_pos = target_h - new_h
        
        # Enhance original subject slightly to match AI vibrancy
        enhancer = ImageEnhance.Color(subject)
        subject = enhancer.enhance(1.2)
        enhancer = ImageEnhance.Contrast(subject)
        subject = enhancer.enhance(1.1)
        
        # Create a new image for compositing
        final_img = Image.new("RGBA", (target_w, target_h), (0, 0, 0, 0))
        final_img.paste(bg, (0, 0))
        
        # Paste subject with its own alpha mask
        final_img.paste(subject, (x_pos, y_pos), subject)
        
        # Soft shadow under subject to blend
        # (Could add more complex blending here)
        
        final_img.convert("RGB").save(output_path, "JPEG", quality=95)
        return output_path
    except Exception as e:
        print(f"Compositing failed: {e}")
        return background_path

def create_ai_thumbnail(image_paths: list[str], title: str, output_path: str, vibe_attributes: Optional[str] = None, theme_context: Optional[str] = None, color: str = "auto", reference_style: Optional[str] = None) -> Optional[str]:
    """Use Gemini to generate the final thumbnail image with vibe-aware, theme-specific, or reference-based styling."""
    try:
        client = genai.Client(api_key=API_KEY)
        # Send max 3 key frames, resized for efficiency
        image_parts = [_resize_for_api(Image.open(path), 768) for path in image_paths[:3]]
        
        title_instruction = f"RENDER THIS EXACT TITLE: '{title}'" if title else "DO NOT render any visible text on this image. Keep it purely visual."
        
        if reference_style:
            # PURE REFERENCE STYLE MODE
            prompt = (
                f"TASK: Create a vertical 9:16 viral Instagram Reel thumbnail.\n"
                f"{f'TITLE TO INCLUDE: {title}' if title else 'NO TITLE TEXT: Do not add any text.'}\n"
                f"PRIMARY STYLE DIRECTIVE: You MUST replicate the following design theme EXACTLY.\n"
                f"STYLE GUIDE TO FOLLOW:\n{reference_style}\n\n"
                "MANDATORY CONSTRAINTS:\n"
                f"* {title_instruction}\n"
                "* 9:16 vertical format (1080 × 1920)\n"
                "* Centered text area (middle 40% area, only if title exists)\n"
                "* DO NOT cover faces\n"
                "* ABSOLUTE IDENTITY PROTECTION: Keep the faces EXACTLY as they appear in the source keyframes.\n"
                "* MATCHING: The style MUST be a perfect thematic match to the provided STYLE GUIDE.\n"
            )
        else:
            # STANDARD MODE
            vibe_info = f"Detected Vibe: {vibe_attributes}" if vibe_attributes else ""
            theme_info = f"STRICT THEME OVERRIDE: {theme_context}" if theme_context else ""
            
            prompt = (
                f"TASK: Create a vertical 9:16 viral Instagram Reel thumbnail.\n"
                f"{f'TITLE TO INCLUDE: {title}' if title else 'NO TITLE TEXT: Do not add any text.'}\n"
                f"{f'VISUAL CORE: The entire thumbnail MUST be monochromatic, primarily using the color {color.upper()}. Apply intense {color.upper()} neon highlights, {color.upper()} volumetric light beams, and a deep {color.upper()} cinematic color grade to the entire scene.' if color != 'auto' else ''}\n\n"
                f"CONTEXT: {vibe_info}\n"
                f"{theme_info}\n\n"
                "ADAPTIVE STYLING RULES:\n"
                "- If vibe is SIMPLE, CHILL, RAW, or NATURAL: Keep lighting natural and enhancements subtle.\n"
                "- If vibe is ARTISTIC or PEACE: Use elegant, soft colors and muted tones.\n"
                "- If vibe is EXCITEMENT, ADVENTURE, recovery, or FUN: Use high-energy, vibrant colors and dramatic lighting.\n"
                "- If vibe is BOLD, INTENSE, or ANGER: Use high contrast, aggressive lighting, and deep, punchy saturation.\n\n"
                "GENERAL CONSTRAINTS (MANDATORY):\n"
                f"* {title_instruction}\n"
                f"{f'* COLOR LOCK: {color.upper()} is the only allowed primary color for backgrounds and effects.' if color != 'auto' else ''}\n"
                "* ABSOLUTELY FORBIDDEN: Do NOT render category names anywhere as visible text.\n"
                "* 9:16 vertical format (1080 × 1920)\n"
                "* Subject focal point\n"
                "* Centered text (middle 40% area)\n"
                "* High-impact viral composition\n"
                "* DO NOT cover faces\n"
                "* ABSOLUTE IDENTITY PROTECTION: Keep the faces EXACTLY as they appear in the source keyframes.\n"
            )


        response = client.models.generate_content(
            model='gemini-3-pro-image-preview',
            contents=[prompt] + image_parts,
        )
        
        if response and response.candidates:
            for part in response.candidates[0].content.parts:
                if part.inline_data and part.inline_data.mime_type.startswith('image/'):
                    img_data = part.inline_data.data
                    if isinstance(img_data, str):
                        img_data = base64.b64decode(img_data)
                    with open(output_path, "wb") as f:
                        f.write(img_data)
                    return output_path
    except Exception as e:
        print(f"AI thumbnail generation failed: {e}")
    return None

def create_fallback_thumbnail(image_path: str, title: str, output_path: str) -> str:
    """PIL based fallback for thumbnail generation."""
    target_width, target_height = 1080, 1920
    base_img = Image.open(image_path).convert("RGBA")
    
    base_img = ImageEnhance.Color(base_img).enhance(1.4)
    base_img = ImageEnhance.Contrast(base_img).enhance(1.3)
    
    img_w, img_h = base_img.size
    aspect = target_width / target_height
    if img_w / img_h > aspect:
        new_w = int(img_h * aspect)
        base_img = base_img.crop(((img_w - new_w) // 2, 0, (img_w + new_w) // 2, img_h))
    else:
        new_h = int(img_w / aspect)
        base_img = base_img.crop((0, (img_h - new_h) // 2, img_w, (img_h + new_h) // 2))
    base_img = base_img.resize((target_width, target_height), Image.Resampling.LANCZOS)

    if not title:
        base_img.convert("RGB").save(output_path, "JPEG", quality=95)
        return output_path

    draw = ImageDraw.Draw(base_img)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 120)
    except:
        font = ImageFont.load_default()

    words = title.upper().split()
    lines, current = [], []
    for word in words:
        current.append(word)
        if draw.textlength(" ".join(current), font=font) > 900:
            lines.append(" ".join(current[:-1]))
            current = [word]
    lines.append(" ".join(current))

    y = 1920 // 2 - (len(lines) * 70)
    for line in lines:
        w = draw.textlength(line, font=font)
        x = (1080 - w) // 2
        draw.text((x + 5, y + 5), line, font=font, fill=(0,0,0,150))
        draw.text((x, y), line, font=font, fill=(255, 255, 0, 255))
        y += 140

    base_img.convert("RGB").save(output_path, "JPEG", quality=95)
    return output_path

def process_url(url: str, output_dir: str, custom_title: Optional[str] = None, theme: str = "auto", color: str = "auto", reference_image_path: Optional[str] = None):
    """Main processing pipeline — downloads, analyzes, generates, and composites."""
    yield f"⬇️ Downloading video (Theme: {theme})..."
    res = download_video(url, output_dir)
    if not res:
        yield "❌ Download failed."
        return

    saved_images = []
    reference_style = None
    vibe_attributes = None
    best_idx = 0
    path = None
    result_path = None

    try:
        path, info = res
        
        if custom_title is not None:
            title = str(custom_title).strip() if custom_title else ""
            yield f"📌 Using custom title: {title}" if title else "📌 Skipping title per request."
            yield "🔍 Extracting frames..."
            timestamps = get_thumbnail_timestamps(path)
            if not timestamps:
                yield "❌ Frame extraction failed."
                return
            saved_images = save_thumbnail_frames(path, timestamps, output_dir)
            best_idx = select_best_frame(saved_images, title or "Subject")
        else:
            yield "🔊 extracting audio for deep narrative analysis..."
            audio_path = extract_full_audio(path, output_dir)
            if audio_path and os.path.exists(audio_path):
                print(f"DEBUG: Audio extracted: {audio_path}, size: {os.path.getsize(audio_path)} bytes")
            else:
                print("DEBUG: No audio extracted for analysis.")

            yield "🧠 analyzing entire video (hook + timeline)..."
            # Get analysis frames
            analysis_timestamps = get_analysis_timestamps(path)
            analysis_images = save_thumbnail_frames(path, analysis_timestamps, os.path.join(output_dir, "analysis_temp"))
            
            print(f"DEBUG: Extracted {len(analysis_images)} analysis frames.")

            # Get potential thumbnail frames
            thumb_timestamps = get_thumbnail_timestamps(path)
            saved_images = save_thumbnail_frames(path, thumb_timestamps, output_dir)
            
            intel = full_video_intel(analysis_images, audio_path=audio_path)
            
            title = intel.get("title", "").strip()
            vibe_attributes = intel.get("vibe", "High energy")
            
            print(f"DEBUG: Final Title decision: '{title}'")

            if title:
                yield f"📌 Title: {title}"
            else:
                yield "👻 Random/Meme content detected: Skipping title."
            
            yield f"✨ Vibe: {vibe_attributes}"
            
            # Use Subject if no title
            best_idx = select_best_frame(saved_images, title or "Interesting Subject")
            
            # Cleanup analysis temp
            try:
                analysis_dir = os.path.dirname(analysis_images[0])
                shutil.rmtree(analysis_dir)
            except: pass
                
            # Cleanup audio temp
            if audio_path and os.path.exists(audio_path):
                try: os.remove(audio_path)
                except: pass

        # REFERENCE ANALYSIS
        if reference_image_path:
            yield "📸 Analyzing reference style..."
            reference_style = analyze_reference_image(reference_image_path)
            if reference_style:
                yield "✨ Reference style locked!"
            else:
                yield "⚠️ Reference analysis failed, using presets."
        
        yield "🎨 Rendering stylized background (AI)..."
        
        # Bounds-check best_idx against actual frames
        best_idx = max(0, min(best_idx, len(saved_images) - 1))
        
        # AUTHENTIC IDENTITY LOCK: Extract original subject from best frame
        yield "🧬 Extracting authentic face/subject..."
        extracted_subject = extract_subject(saved_images[best_idx])
        
        job_uid = str(uuid.uuid4())[:12]
        base_filename = os.path.splitext(os.path.basename(path))[0]
        final_thumb_path = os.path.join(output_dir, f"{base_filename}_{job_uid}_viral_thumbnail.jpg")
        
        theme_context = THEME_PROMPTS.get(theme) if theme != 'auto' else None
        
        result_path = create_ai_thumbnail(
            saved_images, title, final_thumb_path,
            vibe_attributes=vibe_attributes, theme_context=theme_context,
            color=color, reference_style=reference_style
        )
        
        if not result_path:
            yield "⚠️ AI generation failed, using fallback..."
            result_path = create_fallback_thumbnail(saved_images[best_idx], title, final_thumb_path)
        elif extracted_subject:
            yield "✨ Locking authentic facial identity..."
            result_path = overlay_subject(result_path, extracted_subject, final_thumb_path)
        
        # Save to permanent storage
        perm_dir = os.path.join(output_dir, "generated_thumbnails")
        os.makedirs(perm_dir, exist_ok=True)
        perm_thumb_filename = f"{int(time.time())}_{job_uid}.jpg"
        perm_thumb_path = os.path.join(perm_dir, perm_thumb_filename)
        shutil.copy(result_path, perm_thumb_path)

        # Cleanup before signaling done
        _cleanup_temp(path, saved_images, result_path)
        yield f"DONE:{title}:generated_thumbnails/{perm_thumb_filename}:{os.path.basename(path)}"

    except Exception as e:
        yield f"⚠️ Error: {str(e)}"
        _cleanup_temp(path, saved_images, result_path)


def _cleanup_temp(video_path, frame_paths, result_path):
    """Silent cleanup of temporary files."""
    try:
        if video_path and os.path.exists(video_path):
            os.remove(video_path)
        if frame_paths:
            thumb_dir = os.path.dirname(frame_paths[0])
            if os.path.exists(thumb_dir):
                shutil.rmtree(thumb_dir)
        if result_path and os.path.exists(result_path):
            os.remove(result_path)
    except Exception as e:
        print(f"Cleanup error: {e}")




def process_urls_batch(urls: List[str], output_dir: str, custom_title: Optional[str] = None, theme: str = "auto", color: str = "auto", reference_image_path: Optional[str] = None):
    """Process a specific list of Reel URLs."""
    yield f"✅ Starting batch processing for {len(urls)} reels..."
    
    results = []
    for i, url in enumerate(urls, 1):
        yield f"🔄 Processing reel {i}/{len(urls)}: {url}"
        generator = process_url(url, output_dir, custom_title, theme, color, reference_image_path=reference_image_path)
        for update in generator:
            if update.startswith("DONE:"):
                # Format: DONE:title:thumbnail_file:video_file
                parts = update.split(":", 3)
                results.append({
                    "title": parts[1],
                    "thumbnail": f"/downloads/{parts[2]}",
                    "video": f"/downloads/{parts[3]}"
                })
            else:
                yield f"   └ {update}"
                
    if results:
        yield f"BATCH_DONE:{json.dumps(results)}"
    else:
        yield "❌ Batch processing failed to generate any thumbnails."
