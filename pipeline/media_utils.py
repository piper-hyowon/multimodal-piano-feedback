"""오디오 추출, 프레임 추출, 스펙트로그램 렌더링, MIDI 음표 추출 유틸리티."""

import os
import shutil
import subprocess
import wave

import cv2
import numpy as np


def extract_audio_from_video(video_path: str, output_audio_path: str) -> str:
    ffmpeg_path = shutil.which("ffmpeg")
    if ffmpeg_path is None:
        raise RuntimeError("ffmpeg가 필요합니다: brew install ffmpeg")
    os.makedirs(os.path.dirname(os.path.abspath(output_audio_path)), exist_ok=True)
    subprocess.run(
        [ffmpeg_path, "-y", "-i", video_path, "-vn", "-acodec", "pcm_s16le",
         "-ar", "16000", "-ac", "1", output_audio_path],
        check=True, capture_output=True, text=True,
    )
    return output_audio_path


def extract_frames(video_path: str, output_dir: str, max_frames: int = 10) -> list[str]:
    """영상 전체 길이에 걸쳐 균등하게 max_frames장을 뽑는다."""
    os.makedirs(output_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        raise RuntimeError(f"프레임을 읽을 수 없습니다: {video_path}")

    picks = sorted(set(round(i * (total - 1) / max(max_frames - 1, 1)) for i in range(max_frames)))
    saved_paths = []
    idx = 0
    pick_set = set(picks)
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if idx in pick_set:
            out_path = os.path.join(output_dir, f"frame_{len(saved_paths):03d}.jpg")
            cv2.imwrite(out_path, frame)
            saved_paths.append(out_path)
        idx += 1
    cap.release()
    return saved_paths


def render_spectrogram_image(audio_path: str, output_image_path: str) -> str:
    # frames_only/midi_extracted 조건에서는 무거운 matplotlib을 로드하지 않는다.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with wave.open(audio_path, "rb") as wav_file:
        sample_rate = wav_file.getframerate()
        raw_audio = wav_file.readframes(wav_file.getnframes())
    samples = np.frombuffer(raw_audio, dtype="<i2").astype(np.float32) / 32768.0

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.specgram(samples, Fs=sample_rate, NFFT=1024, noverlap=512, cmap="magma")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz)")
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(output_image_path)), exist_ok=True)
    fig.savefig(output_image_path, dpi=120)
    plt.close(fig)
    return output_image_path


def extract_midi_summary(audio_path: str, max_notes: int = 200) -> str:
    """
    basic-pitch로 오디오에서 음표(피치·시작시간·길이)를 추출해 텍스트로 요약한다.
    전체 MIDI를 다 넘기면 토큰이 커지므로, 대표적인 요약 통계 + 앞부분 일부 음표를 텍스트로 만든다.
    """
    from basic_pitch.inference import predict
    from basic_pitch import ICASSP_2022_MODEL_PATH

    _, _, note_events = predict(audio_path, ICASSP_2022_MODEL_PATH)
    # note_events: list of (start_time, end_time, pitch_midi_number, amplitude, pitch_bend)
    total_notes = len(note_events)
    if total_notes == 0:
        return "음표가 감지되지 않았습니다 (무음이거나 추출 실패)."

    durations = [e[1] - e[0] for e in note_events]
    pitches = [e[2] for e in note_events]

    lines = [
        f"총 감지된 음표 수: {total_notes}",
        f"평균 음 길이: {sum(durations)/total_notes:.3f}초",
        f"음역대: MIDI 노트 {min(pitches)}~{max(pitches)}",
        "",
        "앞부분 음표 목록 (시작시간, 길이, MIDI 피치번호):",
    ]
    for start, end, pitch, *_ in note_events[:max_notes]:
        lines.append(f"  {start:.2f}s, 길이 {end-start:.2f}s, 피치 {pitch}")

    return "\n".join(lines)
