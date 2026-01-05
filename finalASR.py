import argparse
import json
import sys
import time
from typing import List, Dict, Any, Optional

import numpy as np
from faster_whisper import WhisperModel
import sounddevice as sd


def load_asr(
    model_size: str,
    device: str,
    compute_type: str,
    cpu_threads: int,
    num_workers: int,
) -> WhisperModel:
    """
    Load a faster-whisper model with performance tuning.

    - cpu_threads: how many CPU threads to use (when device='cpu')
    - num_workers: internal worker threads for batching/offline use
    """
    return WhisperModel(
        model_size,
        device=device,             # "cpu" | "cuda" | "auto"
        compute_type=compute_type, # e.g. "int8", "int8_float16", "float16"
        cpu_threads=cpu_threads,
        num_workers=num_workers,
    )


def emit_json_line(payload: Dict[str, Any]):
    line = json.dumps(payload, ensure_ascii=False)
    sys.stdout.write(line + "\n")
    sys.stdout.flush()


def transcribe_file(
    model: WhisperModel,
    audio_path: str,
    language: Optional[str],
    vad: bool,
    temperature: float = 0.0,
    batch_size: int = 8,
):
    """
    Offline file transcription.
    """
    segments, _info = model.transcribe(
        audio_path,
        language=language,
        word_timestamps=True,
        vad_filter=vad,
        no_speech_threshold=0.6,
        log_prob_threshold=-1.0,
        compression_ratio_threshold=2.4,
        temperature=temperature,
        condition_on_previous_text=True,  # fine for offline transcripts
    )

    for seg in segments:
        if not seg.words:
            continue
        for w in seg.words:
            if w.start is None or w.end is None:
                continue
            word_text = (w.word or "").strip()
            if not word_text:
                continue
            emit_json_line({
                "type": "word",
                "word": word_text,
                "start": round(float(w.start), 3),
                "end": round(float(w.end), 3),
                "source": "file"
            })


def transcribe_stream_mic(
    model: WhisperModel,
    language: Optional[str],
    vad: bool,
    device: Optional[int],
    sample_rate: int = 16000,
    chunk_sec: float = 1.0,
    context_sec: float = 20.0,
    decode_interval: float = 1.0,
    temperature: float = 0.0,
):
    """
    Mic streaming:
    - Maintain a rolling buffer of length `context_sec`
    - On each decode, transcribe the full buffer snapshot
    """
    max_samples = int(context_sec * sample_rate)
    buffer = np.zeros(max_samples, dtype=np.float32)
    write_pos = 0
    filled = 0

    last_decode_time = 0.0
    total_audio_sec = 0.0
    last_emitted_end_words = 0.0

    def callback(indata, frames, time_info, status):
        nonlocal buffer, write_pos, filled, total_audio_sec
        if status:
            # Could log status here if needed
            pass

        mono = indata.mean(axis=1) if indata.ndim > 1 else indata
        mono = mono.astype(np.float32)
        n = len(mono)
        new_sec = n / sample_rate
        total_audio_sec += new_sec

        if n >= max_samples:
            # keep only the last max_samples
            buffer[:] = mono[-max_samples:]
            write_pos = 0
            filled = max_samples
        else:
            end = write_pos + n
            if end <= max_samples:
                buffer[write_pos:end] = mono
            else:
                part1 = max_samples - write_pos
                buffer[write_pos:] = mono[:part1]
                buffer[: n - part1] = mono[part1:]
            write_pos = (write_pos + n) % max_samples
            filled = min(max_samples, filled + n)

    stream = sd.InputStream(
        samplerate=sample_rate,
        channels=1,
        dtype="float32",
        callback=callback,
        device=device,
        blocksize=int(sample_rate * chunk_sec),
    )

    with stream:
        emit_json_line({"status": "listening", "sample_rate": sample_rate})
        try:
            while True:
                now = time.time()
                if (now - last_decode_time) < decode_interval:
                    time.sleep(0.01)
                    continue
                last_decode_time = now

                # Require at least a bit of audio before decoding
                if filled < int(sample_rate * 0.5):
                    continue

                # Reconstruct contiguous audio in chronological order
                if filled < max_samples:
                    audio_np = buffer[:filled].copy()
                else:
                    audio_np = np.empty(max_samples, dtype=np.float32)
                    part1 = max_samples - write_pos
                    audio_np[:part1] = buffer[write_pos:]
                    audio_np[part1:] = buffer[:write_pos]

                buffer_len_sec = len(audio_np) / sample_rate
                buffer_end_global_t = total_audio_sec
                buffer_start_global_t = buffer_end_global_t - buffer_len_sec

                segments, _info = model.transcribe(
                    audio=audio_np,
                    language=language,
                    word_timestamps=True,
                    vad_filter=vad,
                    no_speech_threshold=0.6,
                    log_prob_threshold=-1.0,
                    compression_ratio_threshold=2.4,
                    temperature=temperature,
                    condition_on_previous_text=False
                )

                for seg in segments:
                    if not seg.words:
                        continue
                    for w in seg.words:
                        if w.start is None or w.end is None:
                            continue
                        word_text = (w.word or "").strip()
                        if not word_text:
                            continue

                        local_start = float(w.start)
                        local_end = float(w.end)
                        w_start_global = buffer_start_global_t + local_start
                        w_end_global = buffer_start_global_t + local_end

                        if w_end_global > last_emitted_end_words:
                            emit_json_line({
                                "type": "word",
                                "word": word_text,
                                "start": round(w_start_global, 3),
                                "end": round(w_end_global, 3),
                                "source": "mic"
                            })
                            if w_end_global > last_emitted_end_words:
                                last_emitted_end_words = w_end_global

        except KeyboardInterrupt:
            emit_json_line({"status": "stopped"})


def main():
    parser = argparse.ArgumentParser(
        description="Whisper ASR that emits WORD-LEVEL NDJSON with stable global timestamps."
    )
    parser.add_argument("--mode", choices=["file", "mic"], required=True)
    parser.add_argument("--audio", type=str, help="Path to audio file (for --mode file).")
    parser.add_argument("--model-size", type=str, default="large-v3")
    parser.add_argument("--language", type=str, default=None)
    parser.add_argument("--device", type=str, default="cpu", help="cpu | cuda | auto")
    parser.add_argument(
        "--compute-type",
        type=str,
        default="int8",
        help="CPU: int8/int8_float16; CUDA: float16/int8_float16",
    )
    parser.add_argument("--vad", action="store_true", help="Enable internal VAD filter.")

    # Mic settings
    parser.add_argument("--mic-device", type=int, default=None, help="sounddevice input index")
    parser.add_argument("--context-sec", type=float, default=20.0, help="Rolling context seconds (mic mode)")
    parser.add_argument("--chunk-sec", type=float, default=1.0, help="Mic chunk size seconds")
    parser.add_argument("--decode-interval", type=float, default=1.0, help="Seconds between decodes (mic mode)")

    # Performance tuning
    parser.add_argument("--cpu-threads", type=int, default=4,
                        help="Number of CPU threads for faster-whisper.")
    parser.add_argument("--num-workers", type=int, default=1,
                        help="Number of worker threads inside faster-whisper.")
    parser.add_argument("--temperature", type=float, default=0.0,
                        help="Sampling temperature (0.0 = deterministic).")
    parser.add_argument("--file-batch-size", type=int, default=8,
                        help="Batch size for offline file transcription.")
    args = parser.parse_args()

    model = load_asr(
        args.model_size,
        args.device,
        args.compute_type,
        cpu_threads=args.cpu_threads,
        num_workers=args.num_workers,
    )

    if args.mode == "file":
        if not args.audio:
            print("ERROR: --audio is required for --mode file", file=sys.stderr)
            sys.exit(1)
        transcribe_file(
            model=model,
            audio_path=args.audio,
            language=args.language,
            vad=args.vad,
            temperature=args.temperature,
            batch_size=args.file_batch_size,
        )
    else:
        transcribe_stream_mic(
            model=model,
            language=args.language,
            vad=args.vad,
            device=args.mic_device,
            context_sec=args.context_sec,
            chunk_sec=args.chunk_sec,
            decode_interval=args.decode_interval,
            temperature=args.temperature,
        )


if __name__ == "__main__":
    main()
