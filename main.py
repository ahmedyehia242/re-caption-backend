from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import JSONResponse
from faster_whisper import WhisperModel
import os
import json
import tempfile
import httpx
import traceback

app = FastAPI()

# Load model once at startup - using "small" to fit in Railway's memory limits (approx 512MB-1GB)
model = WhisperModel("small", device="cpu", compute_type="int8")

def format_time(seconds):
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int((seconds - int(seconds)) * 1000)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"

def split_srt_by_words(segments, max_words=5):
    srt_blocks = []
    idx = 1
    for seg in segments:
        if not hasattr(seg, 'words') or not seg.words:
            continue
        words = seg.words
        for i in range(0, len(words), max_words):
            chunk = words[i:i+max_words]
            start = chunk[0].start
            end = chunk[-1].end
            text = " ".join([w.word.strip() for w in chunk])
            srt_blocks.append({
                "idx": idx,
                "start": start,
                "end": end,
                "text": text.strip(),
                "startMs": int(start * 1000),
                "endMs": int(end * 1000)
            })
            idx += 1
    return srt_blocks

@app.post("/transcribe")
async def transcribe(file: UploadFile = File(...), words_per_caption: int = Form(5)):
    # Create a temporary file to save the uploaded audio/video
    suffix = os.path.splitext(file.filename)[1] if file.filename else ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name

    try:
        print(f"⏳ Transcribing: {file.filename}")
        segments, info = model.transcribe(
            tmp_path,
            word_timestamps=True,
            vad_filter=True,
            condition_on_previous_text=False
        )
        
        blocks = split_srt_by_words(list(segments), max_words=words_per_caption)
        
        if not blocks:
            return JSONResponse(status_code=400, content={"success": False, "error": "No speech detected"})

        # Prepare for OpenRouter Refinement
        # We send a simplified version to save tokens and improve AI focus
        ai_input = [{ "text": b["text"], "start": b["start"], "end": b["end"] } for b in blocks]
        
        OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
        if not OPENROUTER_API_KEY:
             return JSONResponse(content={"success": True, "captions": blocks, "warning": "OPENROUTER_API_KEY missing, skipping refinement"})

        print("🛠️ Refining with OpenRouter (Gemini)...")
        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {OPENROUTER_API_KEY}",
                    "Content-Type": "application/json"
                },
                json={
                    "model": "google/gemini-2.0-flash-lite-001",
                    "messages": [
                        {
                            "role": "system", 
                            "content": "You are a professional Arabic linguistic editor. Fix spelling, hamzas (أ، إ), and typos in the provided JSON transcription. KEEP THE EXACT SAME JSON STRUCTURE AND TIMESTAMPS. Return ONLY the JSON array."
                        },
                        {"role": "user", "content": f"Correct this Arabic transcription JSON perfectly: {json.dumps(ai_input, ensure_ascii=False)}"}
                    ],
                    "temperature": 0.1
                }
            )
            
            if response.status_code == 200:
                refined_data = response.json()
                content = refined_data['choices'][0]['message']['content'].strip()
                if content.startswith("```"):
                    content = content.replace("```json", "").replace("```", "").strip()
                
                try:
                    refined_json = json.loads(content)
                    # Sync refined text back to our blocks (to keep startMs/endMs)
                    for i, refined_block in enumerate(refined_json):
                        if i < len(blocks):
                            blocks[i]["text"] = refined_block["text"]
                    
                    return JSONResponse(content={"success": True, "captions": blocks, "source": "ai"})
                except Exception as parse_err:
                    print(f"Failed to parse AI output: {content}")
                    return JSONResponse(content={"success": True, "captions": blocks, "source": "whisper", "error": "AI parsing failed"})
            else:
                print(f"AI Error: {response.text}")
                return JSONResponse(content={"success": True, "captions": blocks, "source": "whisper", "error": f"AI service error: {response.status_code}"})

    except Exception as e:
        print(f"Error: {str(e)}")
        traceback.print_exc()
        return JSONResponse(status_code=500, content={"success": False, "error": str(e)})
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

@app.get("/health")
async def health():
    return {"status": "ok"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8080)
