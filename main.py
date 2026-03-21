from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import JSONResponse
from faster_whisper import WhisperModel
import os
import json
import tempfile
from openai import OpenAI
import httpx # Still useful for other needs
import traceback

app = FastAPI()

# Load model once at startup - using "medium" but heavily optimizing RAM usage to try fitting in Railway
# cpu_threads=2 limits parallel execution memory spikes
model = WhisperModel("medium", device="cpu", compute_type="int8", cpu_threads=2)

def format_time(seconds):
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int((seconds - int(seconds)) * 1000)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"

def split_srt_by_words(segments, max_words=1):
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
async def transcribe(file: UploadFile = File(...), words_per_caption: int = Form(1)):
    # Create a temporary file to save the uploaded audio/video
    suffix = os.path.splitext(file.filename)[1] if file.filename else ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name

    try:
        print(f"⏳ Transcribing: {file.filename}")
        # Extreme RAM optimization for 'medium': beam_size=1 reduces active memory heavily
        # initial_prompt: dramatically improves base Whisper Arabic word detection & pronunciation matching
        segments, info = model.transcribe(
            tmp_path,
            word_timestamps=True,
            vad_filter=True,
            condition_on_previous_text=False,
            beam_size=1,
            initial_prompt="هذا تسجيل صوتي بالمعنى الدقيق وباللغة العربية الفصحى أو العامية بوضوح."
        )
        
        # 1. First split into individual words for high precision
        word_tokens = split_srt_by_words(list(segments), max_words=1)
        
        if not word_tokens:
            return JSONResponse(status_code=400, content={"success": False, "error": "No speech detected"})

        # 2. Group into larger blocks JUST for AI context, but BREAK at long pauses
        # This ensures that if the AI merges/splits words, any interpolation doesn't drag across a silence.
        ai_context_blocks = []
        current_chunk = []
        for w in word_tokens:
            if not current_chunk:
                current_chunk.append(w)
            else:
                pause_duration = w["start"] - current_chunk[-1]["end"]
                # Break if chunk has >= 12 words OR there is a pause > 0.4 seconds
                if len(current_chunk) >= 12 or pause_duration > 0.4:
                    ai_context_blocks.append({
                        "text": " ".join([cw["text"] for cw in current_chunk]),
                        "start": current_chunk[0]["start"],
                        "end": current_chunk[-1]["end"],
                        "original_words": current_chunk
                    })
                    current_chunk = [w]
                else:
                    current_chunk.append(w)
                    
        if current_chunk:
            ai_context_blocks.append({
                "text": " ".join([cw["text"] for cw in current_chunk]),
                "start": current_chunk[0]["start"],
                "end": current_chunk[-1]["end"],
                "original_words": current_chunk
            })
        
        # Prepare a lightweight version of the blocks for the prompt (stripping out original_words to save AI tokens)
        blocks_for_prompt = [{"text": b["text"], "start": b["start"], "end": b["end"]} for b in ai_context_blocks]
        
        PUTER_TOKEN = os.getenv("PUTER_TOKEN")
        if not PUTER_TOKEN:
             return JSONResponse(content={"success": True, "captions": word_tokens, "warning": "PUTER_TOKEN missing, skipping refinement"})

        print(f"🛠️ Refining with Puter AI (gemini-3.1-pro-preview)...")
        try:
            client = OpenAI(
                base_url="https://api.puter.com/puterai/openai/v1/",
                api_key=PUTER_TOKEN,
            )
            
            prompt = f"""هذا ملف JSON يحتوي على تفريغ صوتي باللغة العربية مع التوقيت الزمني.
مهمتك هي:
1. تصحيح الأخطاء الإملائية واللغوية.
2. إضافة أو تعديل الكلمات الناقصة لتكون الجمل صحيحة ومطابقة لما قيل في الصوت.
3. الأهم: **يجب** الحفاظ على قيم 'start' و 'end' الزمنية كما هي تماماً دون تغيير لتتطابق مع الملف الأصلي.

أرجع فقط مصفوفة الـ JSON الصالحة للاستخدام البرمجي بدون أي نصوص إضافية:
{json.dumps(blocks_for_prompt, ensure_ascii=False)}"""
            
            response = client.chat.completions.create(
                model="gemini-3.1-pro-preview",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1
            )
            
            content = response.choices[0].message.content.strip()
            if content.startswith("```"):
                content = content.replace("```json", "").replace("```", "").strip()
            
            refined_blocks = json.loads(content)
            final_word_tokens = []
            
            # 3. Distribute refined words back into individual word tokens with precise timing
            for i, refined_block in enumerate(refined_blocks):
                if i < len(ai_context_blocks):
                    refined_words = refined_block["text"].split()
                    original_words = ai_context_blocks[i]["original_words"]
                    
                    if len(refined_words) == len(original_words):
                        # Fast path: 1-to-1 mapping, keep EXACT Whisper timings
                        for j, word in enumerate(refined_words):
                            orig = original_words[j]
                            final_word_tokens.append({
                                "text": word,
                                "start": orig["start"],
                                "end": orig["end"],
                                "startMs": orig["startMs"],
                                "endMs": orig["endMs"]
                            })
                    else:
                        # Fallback for mismatched lengths: Character-proportional distribution
                        # Assigns more time to longer words, making highlighting feel 100% natural
                        orig_start = ai_context_blocks[i]["start"]
                        orig_end = ai_context_blocks[i]["end"]
                        total_duration = max(0.1, orig_end - orig_start)
                        total_chars = sum(len(w) for w in refined_words)
                        
                        current_time = orig_start
                        for w in refined_words:
                            dur = (len(w) / max(1, total_chars)) * total_duration
                            final_word_tokens.append({
                                "text": w,
                                "start": current_time,
                                "end": current_time + dur,
                                "startMs": int(current_time * 1000),
                                "endMs": int((current_time + dur) * 1000)
                            })
                            current_time += dur
            
            return JSONResponse(content={"success": True, "captions": final_word_tokens, "source": "ai"})
        except Exception as ai_err:
            print(f"AI Error: {str(ai_err)}")
            return JSONResponse(content={"success": True, "captions": word_tokens, "source": "whisper", "error": f"AI service error: {str(ai_err)}"})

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
