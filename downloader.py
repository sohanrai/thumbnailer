#!/usr/bin/env python3
"""
Instagram Reel Downloader
Downloads Instagram reels/posts using yt-dlp.

Usage:
    python downloader.py <url> [url2] [url3] ...
    python downloader.py  (uses default URL if set)
"""

import sys
import os
import subprocess
import time
import shutil
import uuid
from typing import Optional, Any, Tuple

# ─── Config ───────────────────────────────────────────────────────────────────

DEFAULT_URL = "https://www.instagram.com/p/DWi7g5xEhjn/"
OUTPUT_DIR = "downloads"

# Output filename template (yt-dlp format codes)
OUTPUT_TEMPLATE = "%(uploader)s_%(id)s.%(ext)s"

# ─── Helpers ──────────────────────────────────────────────────────────────────

def ensure_package(package_name: str, import_name: Optional[str] = None) -> bool:
    """Check if a package is installed; install it if not."""
    import_name = import_name or package_name
    try:
        import importlib
        importlib.import_module(import_name)
        return True
    except ImportError:
        print(f"📦 {package_name} not found. Installing...")
        result = subprocess.run(
            [sys.executable, "-m", "pip", "install", package_name],
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            print(f"❌ Failed to install {package_name}:\n{result.stderr}")
            return False
        print(f"✅ {package_name} installed successfully.\n")
        return True


def download(urls: list[str], output_dir: str) -> list[Tuple[Optional[str], dict]]:
    """Download one or more Instagram URLs and return file paths."""
    import yt_dlp

    os.makedirs(output_dir, exist_ok=True)
    downloaded_files = []

    ydl_opts = {
        "format": "bestvideo+bestaudio/best",
        "outtmpl": os.path.join(output_dir, OUTPUT_TEMPLATE),
        "merge_output_format": "mp4",
        "progress": True,
        "quiet": True,  # Keep it clean
        "no_warnings": False,
        "retries": 3,
        "http_headers": {
            "User-Agent": (
                "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/120.0.0.0 Safari/537.36"
            ),
        },
    }

    print(f"📁 Saving to: {os.path.abspath(output_dir)}\n")

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        for url in urls:
            print(f"⬇️  Downloading: {url}...")
            try:
                info = ydl.extract_info(url, download=True)
                downloaded_files.append((info.get('filepath') or info.get('requested_downloads', [{}])[0].get('filepath'), info))
                
                print(f"✅ Success: {url}\n")
            except Exception as e:
                print(f"❌ Failed: {url}\n   Reason: {e}\n")

    return downloaded_files


def get_thumbnail_timestamps(video_path: str, num_thumbnails: int = 5) -> list[float]:
    """
    Analyzes the video and returns a list of recommended timestamps for thumbnails.
    Uses Variance of Laplacian to find sharp/high-quality frames.
    """
    import cv2
    import numpy as np

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return []

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = frame_count / fps

    # Sample frames evenly across the video
    # We sample more than we need to pick the best quality ones
    sample_count = 30
    timestamps = np.linspace(0, duration * 0.9, sample_count)
    
    scores = []
    for ts in timestamps:
        cap.set(cv2.CAP_PROP_POS_MSEC, ts * 1000)
        ret, frame = cap.read()
        if not ret:
            continue
        
        # Calculate sharpness using Variance of Laplacian
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        variance = cv2.Laplacian(gray, cv2.CV_64F).var()
        scores.append((ts, variance))

    cap.release()

    # Sort by sharpness score (descending) and pick the top N
    scores.sort(key=lambda x: x[1], reverse=True)
    
    # Optional: Filter out timestamps that are too close to each other
    best_timestamps = []
    min_gap = duration / (num_thumbnails * 2) 
    
    for ts, score in scores:
        if len(best_timestamps) >= num_thumbnails:
            break
        if all(abs(ts - existing_ts) > min_gap for existing_ts in best_timestamps):
            best_timestamps.append(ts)
    
    return sorted(best_timestamps)


def save_thumbnail_frames(video_path: str, timestamps: list[float], output_dir: str) -> list[str]:
    """
    Extracts frames at the given timestamps and saves them as images.
    Returns a list of saved file paths.
    """
    import cv2
    import os

    video_filename = os.path.basename(video_path)
    base_name = os.path.splitext(video_filename)[0]
    
    # Create a specific directory for these thumbnails
    thumb_dir = os.path.join(output_dir, f"{base_name}_thumbnails")
    os.makedirs(thumb_dir, exist_ok=True)
    
    saved_paths = []
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return []

    for idx, ts in enumerate(timestamps, 1):
        cap.set(cv2.CAP_PROP_POS_MSEC, ts * 1000)
        ret, frame = cap.read()
        if ret:
            # Save as JPEG with high quality
            out_filename = f"thumb_{idx}_{ts:.2f}s.jpg"
            out_path = os.path.join(thumb_dir, out_filename)
            cv2.imwrite(out_path, frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            saved_paths.append(out_path)
    
    cap.release()
    return saved_paths


def generate_ai_thumbnail(image_paths: list[str], title: str, output_path: str, api_key: Optional[str] = None):
    """
    STRICT IDENTITY PRESERVATION VIRAL THUMBNAIL PIPELINE:
    Uses multiple video keyframes to create a premium, clickable Instagram Reel thumbnail.
    """
    if not api_key: return None
    
    try:
        from google import genai
        from google.genai import types
        from PIL import Image
        import base64
        import io
        
        client = genai.Client(api_key=api_key)
        
        # Load all provided images to give the AI context about the style and subject
        image_parts = []
        for path in image_paths[:5]: # Use up to 5 best frames
            image_parts.append(Image.open(path))
        
        prompt = (
            f"TASK: Use the provided video keyframes to create a highly clickable Instagram Reel thumbnail "
            "inspired by viral YouTube-style thumbnails. "
            "\n\nOutput:\n9:16 vertical format (1080 × 1920)"
            "\n\nDesign:\n- Keep faces realistic, sharp, and highly expressive."
            "\n- Make the subject the clear focal point."
            "\n- Enhance or replace the background to make it more dramatic, cinematic, or story-driven."
            "\n- Use bright, punchy colors with strong contrast."
            "\n- Add glow, lighting effects, motion blur, or particles for energy."
            "\n\nText:\n- Add the following title clearly: '{title}'."
            "\n- Use bold, flashy, non-generic fonts (unique and premium style)."
            "\n- Avoid simple rounded fonts."
            "\n- High contrast colors with shadows or strokes."
            "\n- DO NOT cover faces with text."
            "\n- CRITICAL: The text should not be placed anywhere in the below 30% or above 30% of the image (keep text in the center 40% area)."
            "\n\nComposition & Identity:\n"
            "\n- Use the elements from the photos provided. You can combine elements from multiple photos or focus on the best one."
            "\n- STRICT CONSTRAINT: Keep the faces EXACTLY SAME as the images from the video. DON'T add any modifications or 'beautifications' to the faces."
            "\n- Clean but dynamic layout."
            "\n- Use depth, layering, and visual cues (like high-quality highlights) to make it strike."
            "\n\nGoal:\nMake it look premium, visually striking, and instantly clickable."
        )

        print(f"   ⏳ Generating premium viral thumbnail for: '{title}'... (30s cooldown)")
        import time
        time.sleep(30)
        
        # Request generation using Nano Banana Pro (gemini-3-pro-image-preview)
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
        print(f"⚠️  Viral Thumbnail Pipeline failed: {e}")
        return None


def create_vertical_thumbnail(image_path: str, title: str, output_path: str):
    """
    Fallback: Creates a VIRAL, CINEMATIC 9:16 vertical thumbnail using PIL.
    """
    from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageEnhance
    import os
    import random

    target_width = 1080
    target_height = 1920
    
    try:
        base_img = Image.open(image_path).convert("RGBA")
    except Exception as e:
        print(f"⚠️  Could not open image for fallback thumbnail: {e}")
        return

    # Enhancement
    enhancer = ImageEnhance.Color(base_img)
    base_img = enhancer.enhance(1.4) 
    enhancer = ImageEnhance.Contrast(base_img)
    base_img = enhancer.enhance(1.3) 
    
    # Crop and Resize
    img_w, img_h = base_img.size
    aspect_ratio = target_width / target_height
    if img_w / img_h > aspect_ratio:
        new_w = int(img_h * aspect_ratio)
        offset = (img_w - new_w) // 2
        base_img = base_img.crop((offset, 0, offset + new_w, img_h))
    else:
        new_h = int(img_w / aspect_ratio)
        offset = (img_h - new_h) // 2
        base_img = base_img.crop((0, offset, img_w, offset + new_h))
    base_img = base_img.resize((target_width, target_height), Image.Resampling.LANCZOS)

    draw = ImageDraw.Draw(base_img)
    # Massive text with the full title
    try:
        font_paths = ["/System/Library/Fonts/Helvetica.ttc", "/Library/Fonts/Arial.ttf"]
        font = None
        for path in font_paths:
            if os.path.exists(path):
                font = ImageFont.truetype(path, 120) # Slightly smaller font to fit longer title
                break
        if not font: font = ImageFont.load_default()
    except: font = ImageFont.load_default()

    words = title.upper().split()
    lines = []
    current_line = []
    for word in words:
        current_line.append(word)
        if draw.textlength(" ".join(current_line), font=font) > target_width * 0.9:
            lines.append(" ".join(current_line[:-1]))
            current_line = [word]
    lines.append(" ".join(current_line))

    y_text = target_height - 150 - (len(lines) * 140)
    for line in lines:
        w = draw.textlength(line, font=font)
        x = (target_width - w) // 2
        for offset in range(1, 10, 2):
            draw.text((x + offset, y_text + offset), line, font=font, fill=(0, 0, 0, 150))
        draw.text((x, y_text), line, font=font, fill=(255, 255, 0, 255))
        y_text += 140

    base_img.convert("RGB").save(output_path, "JPEG", quality=95)
    return output_path


def select_best_thumbnail_frame(frame_paths: list[str], title: str, api_key: Optional[str] = None) -> int:
    """
    Uses the Vision AI to hunt for highly expressive faces and cinematic lighting.
    """
    if not api_key: return 0
    
    try:
        from google import genai
        import PIL.Image
        import time
        client = genai.Client(api_key=api_key)
        images = [PIL.Image.open(f) for f in frame_paths[:5]]
        
        prompt = (
            f"Video Title: '{title}'\n"
            "Analyze these 5 frames. Which index (0-4) is the best for a viral thumbnail? "
            "PRIORITY: Identify the frame with the BRIGHTEST lighting and the most SHARP, CLEAR face. "
            "If no clear face is visible, pick the most interesting action frame. "
            "Look for an expressive reaction (shock, focus, excitement). "
            "Return ONLY the index number."
        )
        
        retries = 2
        while retries >= 0:
            try:
                print("   ⏳ Selecting best frame... (waiting 10s to avoid rate limit)")
                time.sleep(10)
                response = client.models.generate_content(
                    model='gemini-3-flash-preview', 
                    contents=[prompt] + images,
                )
                result = response.text.strip()
                import re
                match = re.search(r'\d', result)
                if match:
                    return int(match.group())
                break
            except Exception as e:
                if "429" in str(e) and retries > 0:
                    print("   ⏳ Rate limited on frame selection. Waiting 5s...")
                    time.sleep(5)
                    retries -= 1
                    continue
                else:
                    raise e
    except Exception as e:
        print(f"⚠️  AI frame selection failed: {e}")
        
    return 0


def generate_short_hook(title: str, api_key: Optional[str] = None) -> str:
    """
    Shortens a title to 2-4 massive, punchy words for a viral thumbnail.
    """
    if not api_key: return "WATCH THIS"
    try:
        from google import genai
        import time
        print("   ⏳ Generating hook... (waiting 10s to avoid rate limit)")
        time.sleep(10)
        client = genai.Client(api_key=api_key)
        prompt = f"Condense this title into 2-4 punchy, high-energy words for an Instagram thumbnail: '{title}'. Return ONLY the text."
        response = client.models.generate_content(model='gemini-3-flash-preview', contents=[prompt])
        return response.text.strip()
    except:
        return " ".join(title.split()[:3])


def analyze_video_visuals(frame_paths: list[str], api_key: Optional[str] = None) -> Optional[str]:
    """
    Placeholder for a Vision-Language Model (VLM) call (e.g., Gemini-1.5-Flash).
    This function should take the extracted frames and return a description of 
    'what is actually happening in the video'.
    """
    if not api_key:
        return None
    
    # Example logic using google-genai
    try:
        from google import genai
        from google.genai import types
        import PIL.Image
        
        client = genai.Client(api_key=api_key)
        
        # Load images
        images = []
        for f in frame_paths[:3]:
            try:
                images.append(PIL.Image.open(f))
            except Exception as e:
                print(f"⚠️  Could not load frame {f}: {e}")
        
        if not images:
            return None

        prompt = (
            "Look at these video frames. Imagine you are the creator of this video. "
            "Write a short, viral hook for a title that explains what YOU built or did in this video. "
            "Use a first-person perspective if it fits (e.g., 'I built...'). "
            "Maximum 6-7 words."
        )
        
        # Strictly use gemini-3-flash-preview as requested
        model_name = 'gemini-3-flash-preview'
        retries = 2
        while retries >= 0:
            try:
                print(f"   ⏳ Analyzing visuals... (waiting 10s to avoid rate limit)")
                time.sleep(10)
                response = client.models.generate_content(
                    model=model_name,
                    contents=[prompt] + images,
                )
                if response and response.text:
                    return response.text.strip()
                break
            except Exception as e:
                # Handle 429 Resource Exhausted with a short wait and retry
                if "429" in str(e) and retries > 0:
                    print(f"⏳ Rate limited on {model_name}. Retrying in 5s...")
                    time.sleep(5)
                    retries -= 1
                    continue
                
                # Fatal or unresolved errors
                print(f"⚠️  Vision analysis ({model_name}) failed: {e}")
                return f"Error: {e}"
        
        return "Visual Analysis Required"
    except Exception as e:
        print(f"⚠️  Fatal Vision Error: {e}")
        return None


def generate_hooky_title(visual_analysis: Optional[str]) -> str:
    """
    Generates a short, viral title (max 10 words) based EXCLUSIVELY on the visual analysis.
    Does not use captions or metadata.
    """
    import re
    
    if not visual_analysis:
        return "Visual Analysis Required"
        
    source_text = visual_analysis
    
    # 1. Clean the AI response
    lines = [l.strip() for l in source_text.split('\n') if l.strip()]
    if not lines:
        return "Visual Analysis Fail"
    
    core_text = lines[0]
    # Remove excessive punctuation but keep ? and ! for hookiness
    core_text = re.sub(r'[^\w\s\?\!]', '', core_text).strip()
    
    # 2. Limit to 10 words
    words = core_text.split()
    if not words:
        return "Action Description Empty"
        
    # Limit to 10 words
    title_words = words[:10] if len(words) > 10 else words
    final_title = " ".join(title_words).title()
    
    # Simple logic to ensure it doesn't end with a weird word if truncated
    if len(words) > 10:
         final_title = final_title.strip() + "..."

    return final_title


# ─── Entry Point ──────────────────────────────────────────────────────────────

def main() -> None:
    urls = sys.argv[1:] if len(sys.argv) > 1 else [DEFAULT_URL]

    print("🎬 Instagram Reel Downloader & Thumbnail Suggester")
    print("=" * 60)

    if not ensure_package("yt-dlp", "yt_dlp"):
        sys.exit(1)
    
    if not ensure_package("opencv-python", "cv2"):
        print("⚠️  OpenCV missing; thumbnail selection and visual analysis will be disabled.")
        has_cv2 = False
    else:
        has_cv2 = True
        
    # Always enable AI with the provided API key
    print("🤖 Using hardcoded API key. Ensuring AI dependencies...")
    has_ai = ensure_package("google-genai", "google.genai") and \
             ensure_package("Pillow", "PIL")

    video_data = download(urls, OUTPUT_DIR)
    
    if video_data:
        print("-" * 60)
        for path, info in video_data:
            if not path: continue
            
            filename = os.path.basename(path)
            print(f"\n🎥 Video: {filename}")
            
            saved_images = []
            try:
                # 1. Analyze for thumbnail recommendations first to get frames for title
                visual_analysis = None
                if has_cv2:
                    print(f"🔍 Analyzing video content...")
                    timestamps = get_thumbnail_timestamps(path)
                    if timestamps:
                        # Save frames for both thumbnails and visual "understanding"
                        saved_images = save_thumbnail_frames(path, timestamps, OUTPUT_DIR)
                        
                        # API KEY (Hardcoded as requested)
                        API_KEY = "AIzaSyCwbrqC6ZyqyN8bGMBYnXoOEzqjbTHOcrk"
                        visual_analysis = analyze_video_visuals(saved_images, api_key=API_KEY)
                        
                        # 2. Suggest a title based on visual analysis (strictly)
                        title = generate_hooky_title(visual_analysis)
                        print(f"📌 Suggested Title: {title}")
                        if visual_analysis:
                            print(f"📝 AI Concept: {visual_analysis}")
                        print("=" * 30)

                        # List timestamps and saved images
                        for idx, ts in enumerate(timestamps, 1):
                            h = int(ts // 3600)
                            m = int((ts % 3600) // 60)
                            s = int(ts % 60)
                            ms = int((ts % 1) * 1000)
                            time_str = f"{m:02d}:{s:02d}.{ms:03d}" if h == 0 else f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"
                            print(f"   {idx}. {time_str} ({ts:.2f}s)")
                        
                        print(f"\n📸 Extracted frames at: {os.path.dirname(saved_images[0] if saved_images else '')}")
                        
                        # 3. Generate Final viral cinematic thumbnail
                        if saved_images:
                            print(f"\n🎨 Creating AI Viral Thumbnail (Exactly title text)...")
                            
                            # Use the EXACT title as the hook for text
                            hook_text = title 

                            # AI Selection of the most expressive frame
                            best_idx = select_best_thumbnail_frame(saved_images, title, api_key=API_KEY)
                            subject_frame = saved_images[best_idx]
                            print(f"   🎯 AI Subject: Frame #{best_idx+1}")
                            
                            base_filename = os.path.splitext(os.path.basename(path))[0]
                            job_uid = str(uuid.uuid4())[:8]
                            timestamp = int(time.time())
                            final_thumb_path = os.path.join(OUTPUT_DIR, f"{base_filename}_{timestamp}_{job_uid}_viral_thumbnail.jpg")
                            
                            # Try AI Generation first, fall back to PIL filter mode
                            # Pass ALL saved images to generate_ai_thumbnail for context
                            result_path = generate_ai_thumbnail(saved_images, hook_text, final_thumb_path, api_key=API_KEY)
                            if not result_path:
                                # Fallback to the AI subject frame if the complex pipeline fails
                                best_frame = saved_images[best_idx]
                                result_path = create_vertical_thumbnail(best_frame, hook_text, final_thumb_path)
                                
                            if result_path:
                                print(f"   ✨ Thumbnail Created: {os.path.relpath(result_path)}")
                    else:
                        print("   ❌ Could not extract timestamps/frames.")
                else:
                    # Fallback print if OpenCV is missing
                    print("📌 Suggested Title: Visual Analysis Required (OpenCV missing)")
                    print("=" * 30)
            
            except Exception as e:
                print(f"⚠️ Error during processing video {filename}: {e}")
            
            finally:
                # Robust Cleanup of temporary assets
                print(f"   🧹 Cleaning up temporary assets for session...")
                try:
                    if os.path.exists(path): 
                        os.remove(path)
                        print(f"   ✅ Deleted video: {os.path.basename(path)}")
                    if saved_images:
                        thumb_dir = os.path.dirname(saved_images[0])
                        if os.path.exists(thumb_dir):
                            shutil.rmtree(thumb_dir)
                            print(f"   ✅ Deleted frame directory: {os.path.basename(thumb_dir)}")
                except Exception as cleanup_err:
                    print(f"   ⚠️ Cleanup failed: {cleanup_err}")

    
    print("\n🏁 All processes complete.")


if __name__ == "__main__":
    main()
