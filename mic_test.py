"""
Mic diagnostic — run this in your venv:
    python mic_test.py

It will:
1. List all input devices with their properties
2. Record 5 seconds from the selected mic and show the audio level
3. Tell you if Whisper's VAD would likely filter it out
"""
import sys
import numpy as np

try:
    import sounddevice as sd
except ImportError:
    print("ERROR: sounddevice not installed. Run: pip install sounddevice")
    sys.exit(1)

print("=" * 60)
print("ALL INPUT DEVICES:")
print("=" * 60)
devices = sd.query_devices()
for i, dev in enumerate(devices):
    if dev.get("max_input_channels", 0) > 0:
        default_sr = dev.get("default_samplerate", "?")
        channels = dev.get("max_input_channels", 0)
        marker = " <-- DEFAULT" if i == sd.default.device[0] else ""
        print(f"  [{i}] {dev['name']}")
        print(f"       channels={channels}, default_samplerate={default_sr}{marker}")

print()
print("=" * 60)

# Let user pick device
try:
    default_idx = sd.default.device[0]
    print(f"Default input device index: {default_idx}")
except Exception:
    default_idx = None

choice = input(f"\nEnter device index to test (or press Enter for default [{default_idx}]): ").strip()
if choice == "":
    device_index = default_idx
else:
    try:
        device_index = int(choice)
    except ValueError:
        print("Invalid input, using default.")
        device_index = default_idx

print(f"\nRecording 5 seconds from device [{device_index}]...")
print(">>> SPEAK NOW <<<")
print()

sample_rate = 16000
duration = 5
try:
    audio = sd.rec(
        int(duration * sample_rate),
        samplerate=sample_rate,
        channels=1,
        dtype=np.float32,
        device=device_index,
        blocking=True,
    )
except Exception as e:
    print(f"ERROR recording: {e}")
    sys.exit(1)

flat = audio.flatten()

# Stats
rms = float(np.sqrt(np.mean(flat ** 2)))
peak = float(np.max(np.abs(flat)))
level_scaled = min(1.0, rms * 12)  # same as app uses

print(f"RMS level:       {rms:.6f}")
print(f"Peak level:      {peak:.6f}")
print(f"App level bar:   {level_scaled*100:.1f}%")
print()

if rms < 0.001:
    print("❌ VERY LOW / SILENCE — mic is probably not capturing anything.")
    print("   → Try a different device index above, or check Windows mic privacy settings.")
elif rms < 0.01:
    print("⚠️  LOW LEVEL — audio is captured but quiet. Whisper VAD may filter it out.")
    print("   → Try increasing mic volume in Windows Sound settings.")
    print("   → Or try a different device index.")
else:
    print("✅ GOOD LEVEL — audio looks fine for Whisper.")

print()

# Check VAD threshold
# Whisper uses silero-vad internally; rough proxy: if rms < 0.02 with threshold=0.2 it often gets filtered
if rms < 0.015:
    print("⚠️  Whisper VAD threshold=0.2 will likely FILTER OUT this audio as silence.")
    print("   Recommendation: lower vad threshold in transcriber_worker.py")
    print("   Change: \"threshold\": 0.2  →  \"threshold\": 0.05")
else:
    print("✅ Whisper VAD threshold should be fine.")

print()
print("=" * 60)
print("RECOMMENDATION:")
if rms < 0.001:
    print("  Use a different microphone device (see list above).")
    print("  Your headset or USB mic will work much better than Intel Smart Sound.")
elif rms < 0.015:
    print("  Lower the VAD threshold in transcriber_worker.py:")
    print("  \"threshold\": 0.2  →  \"threshold\": 0.05")
    print("  Also try boosting mic volume in Windows Sound settings.")
else:
    print("  Audio level is fine — the issue may be in VAD or Whisper settings.")
print("=" * 60)
