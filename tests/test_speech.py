"""Phase 2 test script — transcribe all three test clips.

Prints detected language, confidence, and raw transcript for each clip.
Run from project root:  python tests/test_speech.py
"""

import sys
import io
from pathlib import Path

# Force UTF-8 on Windows console so Devanagari/Gujarati prints correctly
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

# Add project root to path so imports work
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

import config
from src.speech import transcribe_audio


def main() -> None:
    config.load_config()

    test_clips_dir = project_root / "test_clips"

    # Use actual filenames on disk (double extension .m4a.mp4)
    clips = sorted(test_clips_dir.glob("*"))

    if not clips:
        print(f"ERROR: No audio files found in {test_clips_dir}")
        sys.exit(1)

    print("=" * 70)
    print("NutriVoice AI -- Phase 2: Speech Transcription Test")
    print("=" * 70)

    for clip_path in clips:
        print(f"\n{'-' * 70}")
        print(f"File:       {clip_path.name}")
        print(f"Size:       {clip_path.stat().st_size:,} bytes")
        print(f"{'-' * 70}")

        try:
            result = transcribe_audio(clip_path)

            print(f"Language:   {result.language}")
            print(f"Confidence: {result.language_confidence:.4f}")
            print(f"Duration:   {result.audio_duration_s:.2f}s")
            print(f"Transcript: {result.raw_text}")

        except Exception as e:
            print(f"ERROR:      {e}")

    print(f"\n{'=' * 70}")
    print("Done.")


if __name__ == "__main__":
    main()
