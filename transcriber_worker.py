"""
Runs in a separate process. Uses a continuous sd.InputStream (callback-based).
Optimized for lower latency: skips silent chunks, smaller chunk size.
Writes to stdout: STATUS:, ENGLISH:, SEGMENT:, ERROR:, LEVEL:, LOG:
"""
import os
import sys
import json
import time
import re
import threading
import queue
import traceback


def log(line):
    print(line, flush=True)


def log_terminal(msg):
    log("LOG:" + msg)


CHUNK_SEC = 2.0          # reduced from 3s → 2s for faster response
SAMPLE_RATE = 16000
SILENCE_THRESHOLD = 0.01  # skip Whisper entirely if chunk is silent
MAX_SENTENCE_WAIT = 8.0   # flush sentence buffer after this many seconds even without punctuation


def translate_to_arabic(text):
    try:
        from deep_translator import GoogleTranslator
        return GoogleTranslator(source="en", target="ar").translate(text) or ""
    except Exception as e:
        return f"[Translation error: {e}]"


def translation_thread_fn(tq):
    while True:
        text = tq.get()
        if text is None:
            break
        arabic = translate_to_arabic(text)
        log("SEGMENT:" + json.dumps({"en": text, "ar": arabic}))


def main():
    try:
        log("STATUS:Loading Whisper model (medium.en)...")
        import numpy as np
        import sounddevice as sd
        from faster_whisper import WhisperModel

        model_whisper = WhisperModel("medium.en", device="cpu", compute_type="int8")
        log("STATUS:Loading punctuation model...")
        from deepmultilingualpunctuation import PunctuationModel
        punct_model = PunctuationModel()
        log("STATUS:Ready (translation via deep-translator).")

        translation_queue = queue.Queue()
        t = threading.Thread(target=translation_thread_fn, args=(translation_queue,), daemon=True)
        t.start()

        device_index = os.environ.get("AUDIO_INPUT_DEVICE")
        if device_index is not None and device_index != "":
            try:
                device_index = int(device_index)
                dev = sd.query_devices(device_index)
                log(f"STATUS:Listening... (mic: {dev.get('name','?')[:50]})")
            except Exception:
                device_index = None
        if device_index is None:
            try:
                dev = sd.query_devices(kind="input")
                log(f"STATUS:Listening... (mic: {dev['name'][:50]})")
            except Exception:
                log("STATUS:Listening...")

        audio_buffer = []
        buffer_lock = threading.Lock()

        def audio_callback(indata, frames, time_info, status):
            chunk = indata[:, 0].copy()
            with buffer_lock:
                audio_buffer.append(chunk)
            rms = float(np.sqrt(np.mean(chunk ** 2)))
            level = min(1.0, rms * 12)
            log(f"LEVEL:{level:.3f}")

        chunk_samples = int(CHUNK_SEC * SAMPLE_RATE)
        sentence_buffer = []
        sentence_buffer_start = None
        last_prompt = None

        with sd.InputStream(
            device=device_index,
            channels=1,
            samplerate=SAMPLE_RATE,
            dtype=np.float32,
            blocksize=int(0.3 * SAMPLE_RATE),
            callback=audio_callback,
        ):
            while True:
                time.sleep(0.05)

                with buffer_lock:
                    if not audio_buffer:
                        continue
                    total = np.concatenate(audio_buffer)
                    if len(total) < chunk_samples:
                        continue
                    audio_to_process = total[:chunk_samples].copy()
                    remainder = total[chunk_samples:]
                    audio_buffer.clear()
                    if len(remainder) > 0:
                        audio_buffer.append(remainder)

                rms = float(np.sqrt(np.mean(audio_to_process ** 2)))
                if rms < SILENCE_THRESHOLD:
                    log("STATUS:Listening... (silence skipped)")
                    continue

                duration_sec = len(audio_to_process) / SAMPLE_RATE
                log_terminal(f"[Whisper] Sending {duration_sec:.2f}s of audio...")

                segments, _ = model_whisper.transcribe(
                    audio_to_process,
                    language="en",
                    condition_on_previous_text=True,
                    vad_filter=True,
                    vad_parameters={
                        "min_silence_duration_ms": 800,
                        "threshold": 0.15,
                        "speech_pad_ms": 150,
                    },
                    initial_prompt=last_prompt,
                    no_speech_threshold=0.3,
                )

                segment_list = list(segments)
                texts = [(s.text or "").strip() for s in segment_list]
                texts = [t for t in texts if t]
                log_terminal(f"[Whisper] Result: {len(segment_list)} segments. Texts: {texts!r}")

                for seg in segment_list:
                    text = (seg.text or "").strip()
                    if not text:
                        continue
                    if text.endswith(".") and not text.endswith(".."):
                        text = text[:-1].rstrip()
                    # Restore punctuation including commas
                    try:
                        text = punct_model.restore_punctuation(text)
                    except Exception:
                        pass
                    last_prompt = text
                    if not sentence_buffer:
                        sentence_buffer_start = time.time()
                    sentence_buffer.append(text)
                    combined = " ".join(sentence_buffer)
                    time_waiting = time.time() - (sentence_buffer_start or time.time())
                    is_sentence_end = bool(re.search(r"[?!]\s*$", combined))
                    is_timeout = time_waiting >= MAX_SENTENCE_WAIT
                    if not (is_sentence_end or is_timeout):
                        continue
                    log("ENGLISH:" + combined)
                    translation_queue.put(combined)
                    sentence_buffer = []
                    sentence_buffer_start = None

                if not texts:
                    log("STATUS:Listening... (no speech detected)")
                else:
                    log("STATUS:Listening...")

    except Exception as e:
        log("ERROR:" + traceback.format_exc())
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
