import argparse
import json
import sys
import time
import warnings
from typing import Dict, Any, Optional, Union

import numpy as np
import torch
import sounddevice as sd
import librosa

# Suppress warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# Try to import faster-whisper for real-time, fall back to transformers for file mode
try:
    from faster_whisper import WhisperModel
    FASTER_WHISPER_AVAILABLE = True
except ImportError:
    FASTER_WHISPER_AVAILABLE = False
    WhisperModel = None

from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline


def load_asr_transformers(
    model_id: str = "openai/whisper-large-v3-turbo",
    device: str = "auto",
    torch_dtype: Optional[torch.dtype] = None,
    use_flash_attention: bool = False,
    chunk_length_s: int = 30,
    batch_size: int = 16,
):
    """
    Load the Whisper large-v3-turbo model using HuggingFace Transformers pipeline.
    Best for file transcription with high accuracy.
    """
    if device == "auto":
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    
    if torch_dtype is None:
        torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32

    print(f"Loading Whisper model (Transformers): {model_id}", file=sys.stderr)
    print(f"Device: {device.upper()}", file=sys.stderr)

    model_kwargs = {
        "torch_dtype": torch_dtype,
        "low_cpu_mem_usage": True,
        "use_safetensors": True,
    }
    if use_flash_attention:
        model_kwargs["attn_implementation"] = "flash_attention_2"

    model = AutoModelForSpeechSeq2Seq.from_pretrained(model_id, **model_kwargs)
    model.to(device)

    processor = AutoProcessor.from_pretrained(model_id)

    pipe = pipeline(
        "automatic-speech-recognition",
        model=model,
        tokenizer=processor.tokenizer,
        feature_extractor=processor.feature_extractor,
        torch_dtype=torch_dtype,
        device=device,
        chunk_length_s=chunk_length_s,
        batch_size=batch_size,
    )

    return pipe


def load_asr_faster_whisper(
    model_size: str = "large-v3-turbo",
    device: str = "auto",
    compute_type: str = "auto",
    cpu_threads: int = 4,
    num_workers: int = 1,
):
    """
    Load faster-whisper model optimized for real-time transcription.
    Much faster than transformers, especially on CPU.
    """
    if not FASTER_WHISPER_AVAILABLE:
        raise ImportError(
            "faster-whisper is not installed. Install it with: pip install faster-whisper"
        )
    
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    
    if compute_type == "auto":
        if device == "cuda":
            compute_type = "float16"
        else:
            compute_type = "int8"  # Much faster on CPU
    
    print(f"Loading Whisper model (faster-whisper): {model_size}", file=sys.stderr)
    print(f"Device: {device.upper()}, Compute: {compute_type}", file=sys.stderr)

    model = WhisperModel(
        model_size,
        device=device,
        compute_type=compute_type,
        cpu_threads=cpu_threads,
        num_workers=num_workers,
    )
    return model


def emit_json_line(payload: Dict[str, Any]):
    print(json.dumps(payload, ensure_ascii=False))
    sys.stdout.flush()


def transcribe_file(
    pipe,
    audio_path: str,
    language: Optional[str] = None,
    task: str = "transcribe",
    return_timestamps: str = "word",
    beam_size: int = 1,
    temperature: float = 0.0,
):
    """
    Offline file transcription using Whisper large-v3-turbo.

    Emits word-level NDJSON with accurate timestamps.
    """
    # Load audio using librosa to handle various formats (m4a, mp3, wav, etc.)
    audio_array, sr = librosa.load(audio_path, sr=16000, mono=True)
    
    # Prepare audio input for pipeline
    audio_input = {
        "array": audio_array,
        "sampling_rate": sr,
    }
    
    generate_kwargs = {
        "num_beams": beam_size,
        "temperature": temperature if temperature > 0 else None,
        "task": task,
    }
    
    if language:
        generate_kwargs["language"] = language
    
    # Remove None values
    generate_kwargs = {k: v for k, v in generate_kwargs.items() if v is not None}

    # Run transcription with word-level timestamps
    result = pipe(
        audio_input,
        return_timestamps=return_timestamps,
        generate_kwargs=generate_kwargs,
    )

    # Emit results
    if return_timestamps and "chunks" in result:
        for chunk in result["chunks"]:
            text = chunk.get("text", "").strip()
            timestamps = chunk.get("timestamp", (None, None))
            
            if not text:
                continue
            
            start_t, end_t = timestamps
            if start_t is None:
                start_t = 0.0
            if end_t is None:
                end_t = start_t + 0.1  # fallback
            
            emit_json_line({
                "type": "word",
                "word": text,
                "start": round(float(start_t), 3),
                "end": round(float(end_t), 3),
                "source": "file"
            })
    else:
        # No timestamps, emit full text
        emit_json_line({
            "type": "transcription",
            "text": result.get("text", ""),
            "source": "file"
        })


def transcribe_stream_mic_fast(
    model,  # faster-whisper model
    language: Optional[str] = None,
    task: str = "transcribe",
    mic_device: Optional[int] = None,
    sample_rate: int = 16000,
    chunk_sec: float = 0.5,
    context_sec: float = 5.0,
    decode_interval: float = 0.5,
    beam_size: int = 1,
    vad_filter: bool = True,
):
    """
    FAST mic streaming with faster-whisper:
    - Uses smaller context window for lower latency
    - VAD filtering to skip silence
    - Greedy decoding for speed
    """
    max_samples = int(context_sec * sample_rate)
    buffer = np.zeros(0, dtype=np.float32)

    last_decode_time = 0.0
    total_audio_sec = 0.0
    last_emitted_end = 0.0

    def callback(indata, frames, time_info, status):
        nonlocal buffer, total_audio_sec

        mono = indata.mean(axis=1) if indata.ndim > 1 else indata.flatten()
        mono = mono.astype(np.float32)
        new_sec = len(mono) / sample_rate
        total_audio_sec += new_sec

        buffer = np.concatenate([buffer, mono])
        if buffer.size > max_samples:
            buffer = buffer[-max_samples:]

    stream = sd.InputStream(
        samplerate=sample_rate,
        channels=1,
        dtype="float32",
        callback=callback,
        device=mic_device,
        blocksize=int(sample_rate * chunk_sec),
    )

    with stream:
        emit_json_line({"status": "listening", "sample_rate": sample_rate, "engine": "faster-whisper"})
        try:
            while True:
                now = time.time()
                if (now - last_decode_time) < decode_interval:
                    time.sleep(0.01)
                    continue
                last_decode_time = now

                if buffer.size < int(sample_rate * 0.3):
                    continue

                audio_np = buffer.copy()
                buffer_len_sec = len(audio_np) / sample_rate
                buffer_end_global_t = total_audio_sec
                buffer_start_global_t = buffer_end_global_t - buffer_len_sec

                # faster-whisper transcription
                segments, _ = model.transcribe(
                    audio_np,
                    language=language,
                    task=task,
                    beam_size=beam_size,
                    word_timestamps=True,
                    vad_filter=vad_filter,
                    vad_parameters=dict(
                        min_silence_duration_ms=300,
                        speech_pad_ms=200,
                    ),
                    condition_on_previous_text=False,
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

                        w_start_global = buffer_start_global_t + float(w.start)
                        w_end_global = buffer_start_global_t + float(w.end)

                        if w_end_global > last_emitted_end:
                            emit_json_line({
                                "type": "word",
                                "word": word_text,
                                "start": round(w_start_global, 3),
                                "end": round(w_end_global, 3),
                                "source": "mic"
                            })
                            last_emitted_end = w_end_global

        except KeyboardInterrupt:
            emit_json_line({"status": "stopped"})


def transcribe_stream_mic_transformers(
    pipe,
    language: Optional[str] = None,
    task: str = "transcribe",
    mic_device: Optional[int] = None,
    sample_rate: int = 16000,
    chunk_sec: float = 1.0,
    context_sec: float = 30.0,
    decode_interval: float = 1.0,
    beam_size: int = 1,
    temperature: float = 0.0,
):
    """
    Mic streaming with HuggingFace Transformers (slower but works without faster-whisper).
    """
    max_samples = int(context_sec * sample_rate)
    buffer = np.zeros(0, dtype=np.float32)

    last_decode_time = 0.0
    total_audio_sec = 0.0
    last_emitted_end_words = 0.0

    def callback(indata, frames, time_info, status):
        nonlocal buffer, total_audio_sec

        mono = indata.mean(axis=1) if indata.ndim > 1 else indata.flatten()
        mono = mono.astype(np.float32)
        new_sec = len(mono) / sample_rate
        total_audio_sec += new_sec

        buffer = np.concatenate([buffer, mono])
        if buffer.size > max_samples:
            buffer = buffer[-max_samples:]

    stream = sd.InputStream(
        samplerate=sample_rate,
        channels=1,
        dtype="float32",
        callback=callback,
        device=mic_device,
        blocksize=int(sample_rate * chunk_sec),
    )

    generate_kwargs = {
        "num_beams": beam_size,
        "temperature": temperature if temperature > 0 else None,
        "task": task,
    }
    if language:
        generate_kwargs["language"] = language
    generate_kwargs = {k: v for k, v in generate_kwargs.items() if v is not None}

    with stream:
        emit_json_line({"status": "listening", "sample_rate": sample_rate, "engine": "transformers"})
        try:
            while True:
                now = time.time()
                if (now - last_decode_time) < decode_interval:
                    time.sleep(0.01)
                    continue
                last_decode_time = now

                if buffer.size < int(sample_rate * 0.5):
                    continue

                audio_np = buffer.copy()
                buffer_len_sec = len(audio_np) / sample_rate
                buffer_end_global_t = total_audio_sec
                buffer_start_global_t = buffer_end_global_t - buffer_len_sec

                audio_input = {
                    "array": audio_np,
                    "sampling_rate": sample_rate,
                }

                result = pipe(
                    audio_input,
                    return_timestamps="word",
                    generate_kwargs=generate_kwargs,
                )

                if "chunks" in result:
                    for chunk in result["chunks"]:
                        word_text = chunk.get("text", "").strip()
                        timestamps = chunk.get("timestamp", (None, None))
                        
                        if not word_text:
                            continue
                        
                        local_start, local_end = timestamps
                        if local_start is None:
                            continue
                        if local_end is None:
                            local_end = local_start + 0.1
                        
                        w_start_global = buffer_start_global_t + float(local_start)
                        w_end_global = buffer_start_global_t + float(local_end)

                        if w_end_global > last_emitted_end_words:
                            emit_json_line({
                                "type": "word",
                                "word": word_text,
                                "start": round(w_start_global, 3),
                                "end": round(w_end_global, 3),
                                "source": "mic"
                            })
                            last_emitted_end_words = w_end_global

        except KeyboardInterrupt:
            emit_json_line({"status": "stopped"})


def main():
    parser = argparse.ArgumentParser(
        description="Whisper ASR that emits WORD-LEVEL NDJSON. Uses faster-whisper for real-time mic mode."
    )
    parser.add_argument("--mode", choices=["file", "mic"], required=True)
    parser.add_argument("--audio", type=str, help="Path to audio file (for --mode file).")
    parser.add_argument(
        "--model-size",
        type=str,
        default="large-v3-turbo",
        help="Model size for faster-whisper: tiny, base, small, medium, large-v2, large-v3, large-v3-turbo",
    )
    parser.add_argument(
        "--model-id",
        type=str,
        default="openai/whisper-large-v3-turbo",
        help="HuggingFace model identifier (for file mode with transformers)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device: auto | cpu | cuda",
    )
    parser.add_argument(
        "--compute-type",
        type=str,
        default="auto",
        help="Compute type for faster-whisper: auto, int8, float16, float32",
    )
    parser.add_argument(
        "--language",
        type=str,
        default=None,
        help="Language code (e.g., 'en', 'fr'). Auto-detected if not specified.",
    )
    parser.add_argument(
        "--task",
        type=str,
        choices=["transcribe", "translate"],
        default="transcribe",
        help="Task: transcribe (same language) or translate (to English)",
    )
    parser.add_argument(
        "--use-transformers",
        action="store_true",
        help="Use HuggingFace Transformers instead of faster-whisper (slower but more compatible)",
    )
    parser.add_argument(
        "--flash-attention",
        action="store_true",
        help="Use Flash Attention 2 (requires flash-attn package and CUDA)",
    )
    parser.add_argument(
        "--return-timestamps",
        type=str,
        choices=["word", "sentence", "true", "false"],
        default="word",
        help="Timestamp granularity for file mode",
    )
    parser.add_argument(
        "--vad",
        action="store_true",
        default=True,
        help="Enable VAD filter for mic mode (default: enabled)",
    )
    parser.add_argument(
        "--no-vad",
        action="store_true",
        help="Disable VAD filter",
    )

    # Mic settings
    parser.add_argument(
        "--mic-device",
        type=int,
        default=None,
        help="sounddevice input index",
    )
    parser.add_argument(
        "--context-sec",
        type=float,
        default=5.0,
        help="Rolling context seconds (mic mode). Smaller = faster but less accurate.",
    )
    parser.add_argument(
        "--chunk-sec",
        type=float,
        default=0.5,
        help="Mic chunk size seconds",
    )
    parser.add_argument(
        "--decode-interval",
        type=float,
        default=0.5,
        help="Seconds between decodes (mic mode). Smaller = more responsive.",
    )

    # Performance tuning
    parser.add_argument(
        "--beam-size",
        type=int,
        default=1,
        help="Decoding beam size (1 = greedy/faster).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature (0.0 = deterministic).",
    )
    parser.add_argument(
        "--cpu-threads",
        type=int,
        default=4,
        help="CPU threads for faster-whisper.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Batch size for chunked long-form transcription (transformers).",
    )

    args = parser.parse_args()

    # Parse return_timestamps
    return_timestamps: Union[str, bool] = args.return_timestamps
    if return_timestamps == "true":
        return_timestamps = True
    elif return_timestamps == "false":
        return_timestamps = False

    use_vad = args.vad and not args.no_vad

    if args.mode == "file":
        # Use transformers for file mode (better quality)
        pipe = load_asr_transformers(
            model_id=args.model_id,
            device=args.device,
            use_flash_attention=args.flash_attention,
            batch_size=args.batch_size,
        )
        
        if not args.audio:
            print("ERROR: --audio is required for --mode file", file=sys.stderr)
            sys.exit(1)
        
        transcribe_file(
            pipe=pipe,
            audio_path=args.audio,
            language=args.language,
            task=args.task,
            return_timestamps=return_timestamps if isinstance(return_timestamps, str) else "word",
            beam_size=args.beam_size,
            temperature=args.temperature,
        )
    else:
        # Use faster-whisper for real-time mic mode (much faster)
        if FASTER_WHISPER_AVAILABLE and not args.use_transformers:
            model = load_asr_faster_whisper(
                model_size=args.model_size,
                device=args.device,
                compute_type=args.compute_type,
                cpu_threads=args.cpu_threads,
            )
            
            transcribe_stream_mic_fast(
                model=model,
                language=args.language,
                task=args.task,
                mic_device=args.mic_device,
                context_sec=args.context_sec,
                chunk_sec=args.chunk_sec,
                decode_interval=args.decode_interval,
                beam_size=args.beam_size,
                vad_filter=use_vad,
            )
        else:
            if not FASTER_WHISPER_AVAILABLE:
                print("WARNING: faster-whisper not installed, using transformers (slower)", file=sys.stderr)
                print("Install with: pip install faster-whisper", file=sys.stderr)
            
            pipe = load_asr_transformers(
                model_id=args.model_id,
                device=args.device,
                use_flash_attention=args.flash_attention,
                batch_size=args.batch_size,
            )
            
            transcribe_stream_mic_transformers(
                pipe=pipe,
                language=args.language,
                task=args.task,
                mic_device=args.mic_device,
                context_sec=min(args.context_sec, 30.0),
                chunk_sec=args.chunk_sec,
                decode_interval=args.decode_interval,
                beam_size=args.beam_size,
                temperature=args.temperature,
            )


if __name__ == "__main__":
    main()