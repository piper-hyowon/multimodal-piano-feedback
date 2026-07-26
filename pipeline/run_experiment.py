import argparse
import json
import os
import time
from datetime import datetime
from pathlib import Path

import yaml
from dotenv import load_dotenv
from google import genai

from media_utils import (
    extract_audio_from_video,
    extract_frames,
    render_spectrogram_image,
    extract_midi_summary,
)

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
PROMPT_PATH = PROJECT_ROOT / "prompts" / "coaching.md"
EXPERIMENTS_PATH = PROJECT_ROOT / "experiments.yaml"
PRACTICE_HISTORY_DIR = PROJECT_ROOT / "data" / "practice_diary"

# ⚠️ gemini-2.5-flash는 신규 사용자에게 더 이상 제공되지 않음(404).
# 정식(GA) 라벨이 붙은 안정 모델을 고정해서 사용 — 실험 중간에 preview/latest로
# 알아서 바뀌면 조건 간 비교가 무의미해지므로 버전 고정이 중요함.
# 다른 모델로 바꿔야 한다면 https://aistudio.google.com 에서 현재 GA 목록을 확인할 것.
MODEL_NAME = "gemini-3.5-flash"

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "findings": {
            "type": "array",
            "description": (
                "발견한 문제/제안들의 목록. 확신도가 낮다는 이유로 생략하지 말 것. "
                "가능하면 서로 다른 여러 가능성을 최소 2개 이상 제시할 것."
            ),
            "items": {
                "type": "object",
                "properties": {
                    "diagnosis": {"type": "string"},
                    "category": {
                        "type": "string",
                        "enum": ["technique", "rhythm_pitch", "interpretation", "other"],
                    },
                    "confidence": {"type": "string", "enum": ["상", "중", "하"]},
                    "confidence_reason": {"type": "string"},
                    "ai_native_insight": {
                        "type": "boolean",
                        "description": "사람 선생님이 귀/눈으로 포착하기 어려운, AI라서 가능한 정량적 지적인가",
                    },
                    "interpretation_basis": {
                        "type": "string",
                        "description": (
                            "category가 interpretation일 때만 채움: "
                            "'general_convention'(일반적 관례 참고) 또는 "
                            "'observed_in_performance'(이 연주에서 실제로 관찰됨)"
                        ),
                    },
                },
                "required": ["diagnosis", "category", "confidence", "confidence_reason", "ai_native_insight"],
            },
        },
        "overall_needed_info": {"type": "string"},
    },
    "required": ["findings", "overall_needed_info"],
}


def load_conditions() -> dict:
    with open(EXPERIMENTS_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)["conditions"]


def infer_song_name(video_path: str | None) -> str:
    if not video_path:
        return "unspecified"
    return Path(video_path).expanduser().resolve().parent.name


def load_practice_history(song: str) -> str:
    path = PRACTICE_HISTORY_DIR / f"{song}.md"
    return path.read_text(encoding="utf-8") if path.is_file() else "(연습 기록 없음)"


def upload_and_wait(path: str, poll_interval: float = 2.0, timeout: float = 180.0):
    """
    파일을 업로드하고, 서버 처리(트랜스코딩)가 끝나 ACTIVE 상태가 될 때까지 대기한다.
    영상 파일은 처리에 시간이 걸리므로, 업로드 직후 바로 사용하면
    'not in an ACTIVE state' 에러가 난다 (이미지는 보통 즉시 ACTIVE라 문제 없음).
    """
    uploaded = client.files.upload(file=path)
    waited = 0.0
    while uploaded.state.name == "PROCESSING":
        if waited >= timeout:
            raise TimeoutError(f"파일 처리 대기 시간 초과: {path}")
        time.sleep(poll_interval)
        waited += poll_interval
        uploaded = client.files.get(name=uploaded.name)

    if uploaded.state.name != "ACTIVE":
        raise RuntimeError(f"파일이 ACTIVE 상태가 아닙니다 ({uploaded.state.name}): {path}")

    return uploaded


def build_contents(condition_name: str, cond: dict, video_path: str | None,
                    reference_path: str | None, context: str) -> tuple[list, dict]:
    """조건(input_mode 등)에 따라 실제로 Gemini에 보낼 contents 리스트를 구성한다."""
    if cond.get("require_context") and not context:
        raise ValueError(f"조건 '{condition_name}'은 --context가 필요합니다.")

    song = infer_song_name(video_path)
    meta = {"condition": condition_name, "song": song, "config": cond}
    contents: list = [PROMPT_PATH.read_text(encoding="utf-8")]

    mode = cond.get("input_mode", "none")

    if mode == "none":
        contents.append("미디어 없이 사용자 설명만 제공됩니다. 관찰 기반 판단은 할 수 없습니다.")

    elif mode == "native_video":
        if not video_path:
            raise ValueError(f"조건 '{condition_name}'은 --video가 필요합니다.")
        uploaded = upload_and_wait(video_path)
        contents.append(uploaded)
        contents.append("위 영상은 원본 그대로(raw) 업로드된 것입니다. 오디오와 영상을 모두 직접 듣고 보고 판단하세요.")
        meta["input_type"] = "native_raw_video"

    elif mode == "frames":
        if not video_path:
            raise ValueError(f"조건 '{condition_name}'은 --video가 필요합니다.")
        frame_dir = PROCESSED_DIR / song / "frames"
        frame_paths = extract_frames(video_path, str(frame_dir), max_frames=10)
        for fp in frame_paths:
            contents.append(upload_and_wait(fp))
        contents.append(f"위 {len(frame_paths)}장은 영상 전체에서 균등 추출한 시간순 프레임입니다.")
        meta["frame_count"] = len(frame_paths)

        if cond.get("add_midi"):
            audio_path = extract_audio_from_video(video_path, str(PROCESSED_DIR / song / "audio.wav"))
            midi_summary = extract_midi_summary(audio_path)
            contents.append("오디오에서 추출한 음표(피치·타이밍) 데이터:\n" + midi_summary)
            meta["audio_input_type"] = "midi_extracted"
        elif cond.get("add_spectrogram"):
            audio_path = extract_audio_from_video(video_path, str(PROCESSED_DIR / song / "audio.wav"))
            spec_path = render_spectrogram_image(audio_path, str(PROCESSED_DIR / song / "spectrogram.png"))
            contents.append(upload_and_wait(spec_path))
            contents.append("위 이미지는 오디오 스펙트로그램입니다 (시간별 음높이·강도 시각화).")
            meta["audio_input_type"] = "spectrogram"
        else:
            contents.append("이 조건에서는 오디오 정보가 전혀 없습니다. 음정·리듬·다이내믹은 판단하지 말고 needed_info에 명시하세요.")
            meta["audio_input_type"] = "none"

    if cond.get("use_practice_history"):
        contents.append("과거 연습 기록:\n" + load_practice_history(song))

    if cond.get("use_reference"):
        if not reference_path:
            raise ValueError(f"조건 '{condition_name}'은 --reference가 필요합니다.")
        contents.append("다음은 비교를 위한 참고(모범) 연주 영상입니다:")
        contents.append(upload_and_wait(reference_path))
        contents.append("본인 연주와 참고 연주를 비교해서 차이점을 분석하세요.")

    if context:
        contents.append(f"사용자가 제공한 추가 정보: {context}")

    return contents, meta


def run(condition_name: str, video_path: str | None, reference_path: str | None, context: str) -> dict:
    conditions = load_conditions()
    if condition_name not in conditions:
        raise ValueError(f"experiments.yaml에 없는 조건: {condition_name}")

    contents, meta = build_contents(condition_name, conditions[condition_name], video_path, reference_path, context)

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=contents,
        config={
            "response_mime_type": "application/json",
            "response_schema": RESPONSE_SCHEMA,
            "temperature": 0,
        },
    )

    result = json.loads(response.text)
    meta["timestamp"] = datetime.now().isoformat()
    meta["provider"] = "gemini_api"
    meta["model"] = MODEL_NAME

    # 효율성(7장 평가 기준 9번) 채점을 위해 토큰 사용량 기록
    usage = getattr(response, "usage_metadata", None)
    if usage:
        meta["usage"] = {
            "prompt_token_count": getattr(usage, "prompt_token_count", None),
            "candidates_token_count": getattr(usage, "candidates_token_count", None),
            "total_token_count": getattr(usage, "total_token_count", None),
        }

    result["_meta"] = meta

    results_dir = PROJECT_ROOT / "results"
    results_dir.mkdir(exist_ok=True)
    take = Path(video_path).stem if video_path else "no_media"
    out_path = results_dir / f"{condition_name}_{meta['song']}_{take}_{datetime.now():%Y%m%d_%H%M%S}.json"
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"저장 완료: {out_path}")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", default=None)
    parser.add_argument("--condition", required=True)
    parser.add_argument("--reference", default=None)
    parser.add_argument("--context", default="")
    args = parser.parse_args()
    run(args.condition, args.video, args.reference, args.context)
