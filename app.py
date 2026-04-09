import os
import json
import uuid
import threading
from typing import Optional
from fastapi import FastAPI, Request, HTTPException, UploadFile, File, Form
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from processor import process_url, OUTPUT_DIR

app = FastAPI(title="thumbnailer.co")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory storage for jobs
# job_id: { status: str, result: {title: str, thumbnail: str, video: str}, progress: list[str]}
jobs = {}

# Serve static files and generated content
os.makedirs(OUTPUT_DIR, exist_ok=True)
app.mount("/downloads", StaticFiles(directory=OUTPUT_DIR), name="downloads")
THEME_IMAGES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "theme-images")
os.makedirs(THEME_IMAGES_DIR, exist_ok=True)
app.mount("/theme-images", StaticFiles(directory=THEME_IMAGES_DIR), name="theme-images")

# Ensure static folder exists for frontend
STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
os.makedirs(STATIC_DIR, exist_ok=True)

@app.get("/", response_class=HTMLResponse)
async def read_index():
    index_path = os.path.join(STATIC_DIR, "index.html")
    if os.path.exists(index_path):
        with open(index_path, "r") as f:
            return f.read()
    return "<h1>Front-end is being built... Refresh in a second.</h1>"

@app.post("/api/generate")
async def generate_thumbnail(
    type: str = Form("reel"),
    url: Optional[str] = Form(None),
    urls_json: Optional[str] = Form(None),
    custom_title: Optional[str] = Form(None),
    theme: str = Form("auto"),
    color: str = Form("auto"),
    reference_image: Optional[UploadFile] = File(None)
):
    print(f"DEBUG: Processing request: type={type}, url={url}, theme={theme}")
    
    urls = None
    if urls_json:
        try:
            urls = json.loads(urls_json)
        except json.JSONDecodeError:
            pass

    if type == "reel" and not url:
        return JSONResponse({"error": "No Reel URL provided. Please enter a valid Reel link."}, status_code=400)
    if type == "multi" and not urls:
        return JSONResponse({"error": "No Reel URLs provided. Please enter at least one link."}, status_code=400)
    
    # Save reference image if provided
    reference_image_path = None
    if reference_image:
        ref_dir = os.path.join(OUTPUT_DIR, "references")
        os.makedirs(ref_dir, exist_ok=True)
        reference_image_path = os.path.join(ref_dir, f"{uuid.uuid4()}_{reference_image.filename}")
        with open(reference_image_path, "wb") as f:
            f.write(await reference_image.read())

    job_id = str(uuid.uuid4())
    jobs[job_id] = {"status": "processing", "progress": [], "result": None}
    
    # Run in a separate thread to avoid blocking the async event loop
    if type == "reel":
        thread = threading.Thread(target=run_processing, args=(job_id, url, custom_title, theme, color, reference_image_path), daemon=True)
    else:
        thread = threading.Thread(target=run_batch_urls_processing, args=(job_id, urls, custom_title, theme, color, reference_image_path), daemon=True)
    thread.start()
        
    return {"job_id": job_id}

@app.get("/api/job/{job_id}")
async def get_job_status(job_id: str):
    job = jobs.get(job_id)
    if not job:
        return JSONResponse({"error": "Job not found"}, status_code=404)
    return job

def run_processing(job_id: str, url: str, custom_title: Optional[str] = None, theme: str = "auto", color: str = "auto", reference_image_path: Optional[str] = None):
    """Run processing synchronously in background task."""
    try:
        generator = process_url(url, OUTPUT_DIR, custom_title, theme, color, reference_image_path=reference_image_path)
        for update in generator:
            if update.startswith("DONE:"):
                # Format: DONE:title:thumbnail_file:video_file
                parts = update.split(":", 3)
                title = parts[1]
                thumbnail = parts[2]
                video = parts[3]
                jobs[job_id]["result"] = {
                    "title": title,
                    "thumbnail": f"/downloads/{thumbnail}",
                    "video": f"/downloads/{video}"
                }
                jobs[job_id]["status"] = "completed"
            else:
                jobs[job_id]["progress"].append(update)
        
        if jobs[job_id]["status"] == "processing":
            jobs[job_id]["status"] = "failed"
    except Exception as e:
        import traceback
        error_msg = f"❌ Error: {str(e)}"
        print(f"ERROR in job {job_id}: {error_msg}")
        traceback.print_exc()
        jobs[job_id]["status"] = "failed"
        jobs[job_id]["progress"].append(error_msg)
    finally:
        # Cleanup reference image
        if reference_image_path and os.path.exists(reference_image_path):
            try: os.remove(reference_image_path)
            except: pass



def run_batch_urls_processing(job_id: str, urls: list, custom_title: Optional[str] = None, theme: str = "auto", color: str = "auto", reference_image_path: Optional[str] = None):
    """Run batch processing for a specific list of URLs."""
    from processor import process_urls_batch
    try:
        generator = process_urls_batch(urls, OUTPUT_DIR, custom_title, theme, color, reference_image_path=reference_image_path)
        for update in generator:
            if update.startswith("BATCH_DONE:"):
                # Format: BATCH_DONE:json_data
                json_data = update.split(":", 1)[1]
                results = json.loads(json_data)
                jobs[job_id]["result"] = results
                jobs[job_id]["status"] = "completed"
            else:
                jobs[job_id]["progress"].append(update)
                
        if jobs[job_id]["status"] == "processing":
            jobs[job_id]["status"] = "failed"
    except Exception as e:
        jobs[job_id]["status"] = "failed"
        jobs[job_id]["progress"].append(f"❌ Batch Error: {str(e)}")
    finally:
        # Cleanup reference image
        if reference_image_path and os.path.exists(reference_image_path):
            try: os.remove(reference_image_path)
            except: pass

# Add a route to serve the css/js if they are in static
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
