# 🎬 Thumbnailer | Industrial Funk Edition

An AI-powered thumbnail generator specifically designed for Instagram Reels. It analyzes video narrative and audio context to create high-impact, viral-ready thumbnails using Gemini AI.

![Thumbnailer Preview](static/thlogo.png)

## ✨ Features

- **Deep Narrative Analysis**: Extracts 8 keyframes (including the hook) and analyzes the full audio track to understand the video's message.
- **AI-Driven Visuals**: Uses `gemini-3-pro-image-preview` (Nano Banana Pro) to generate cinematic backgrounds and typography.
- **Identity Lock**: Automatically extracts the original subject and overlays them back onto the AI background to preserve facial authenticity.
- **Dynamic Themes**: Choose from curated styles like MrBeast, Cinematic, Gaming, Minimalist, Drama, and Raw.
- **Smart Title Logic**: Automatically generates 3-5 word curiosity-gap titles or skips text for random/meme content.
- **Custom Reference Match**: Upload a reference thumbnail to match its design theme, layout, and colors.

## 🛠 Tech Stack

- **Backend**: FastAPI (Python)
- **AI Models**: Google Gemini (Pro Vision, 1.5 Flash, Image Preview)
- **Processing**: OpenCV, Pillow, MoviePy/FFmpeg
- **Identity Lock**: Rembg (U2Net)
- **Frontend**: Tailwind CSS, Vanilla JS

## 🚀 Quick Start

### 1. Prerequisites
- Python 3.10+
- FFmpeg installed on your system
- A Gemini API Key from [Google AI Studio](https://aistudio.google.com/)

### 2. Installation
```bash
git clone https://github.com/sohanrai/thumbnailer.git
cd thumbnailer
pip install -r requirements.txt
```

### 3. Energy Setup
Set your Gemini API key as an environment variable:
```bash
export GEMINI_API_KEY='your_api_key_here'
```

### 4. Run the Application
```bash
python3 app.py
```
Open [http://localhost:8000](http://localhost:8000) in your browser.

## 📁 Project Structure

- `app.py`: FastAPI server and job management.
- `processor.py`: Core AI pipeline (analysis, generation, identity lock).
- `downloader.py`: Instagram video extraction service.
- `static/`: High-end brutalist frontend.
- `theme-images/`: Reference assets for design themes.

## 📝 License
MIT License. Created by @zikiguy.
