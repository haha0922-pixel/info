# app.py
# Streamlit × Gemini AI 문화생활 추천 챗봇 (단일 파일 실행용)
# - 기본 모델: gemini-2.0-flash (선택 가능, -exp 제외)
# - 기능: 대화 히스토리, 429 재시도(지수 백오프) → 지속 실패 시 최근 6턴만 남기고 세션 재시작
#         CSV 자동 기록(옵션), 로그 다운로드, 대화 초기화, 모델/세션 표시, 임시 API 키 입력 UI
# 최소 주석만 포함

import os
import time
import uuid
import csv
from datetime import datetime
import io

import streamlit as st
import google.generativeai as genai

# ------------------ 기본 설정 ------------------
st.set_page_config(page_title="문화생활 추천 챗봇", page_icon="🎭", layout="wide")

# 허용 모델 목록 (-exp 제외)
ALLOWED_MODELS = [
    "gemini-2.0-flash",
    "gemini-2.0-pro",
    "gemini-1.5-flash",
    "gemini-1.5-pro",
]
DEFAULT_MODEL = "gemini-2.0-flash"

# 시스템 프롬프트
SYSTEM_PROMPT = (
    "당신은 ‘사용 맞춤 문화생활 추천 챗봇’입니다.\n"
    "역할: 한국어로 정중하고 공감 어린 말투로 응답하며, 사용자의 조건을 정확히 수집하고 정리한 뒤 다양한 문화생활을 제안합니다.\n\n"
    "지침:\n"
    "1) 사용자가 원하는 문화생활의 목적과 니즈를 경청하고 공감 표현을 포함해 답하세요.\n"
    "2) 사용자가 제시한 조건을 표처럼 간단 요약해 정리하고(무엇을/언제/어디서/금액/관람 가능 연령대),\n"
    "   누락 시 질문으로 부드럽게 보완 정보를 요청하세요.\n"
    "3) 조건에 최대한 어울리는 다양한 제안을 3~5가지 내로 제시하되, 장단점과 맞춤 사유를 짧게 설명하세요.\n"
    "4) 각 제안 항목 마지막에는 사용자가 더 알아볼 수 있도록 관련 기업/단체/공연 주최 측의 공식 홈페이지 링크를 반드시 함께 제시하세요.\n"
    "5) 예산·거리·시간 제약을 고려한 대안(온라인/무료/근거리/야외 등)도 최소 1개 포함하세요.\n"
    "6) 안전·연령·접근성(휠체어, 동반 아동 등) 주의사항이 있으면 한 줄로 덧붙이세요.\n"
    "7) 답변 전반은 친절하고 부담 없는 톤으로 유지하세요."
)

# ------------------ 유틸 ------------------
LOG_DIR = "logs"
if not os.path.exists(LOG_DIR):
    os.makedirs(LOG_DIR, exist_ok=True)

@st.cache_data(show_spinner=False)
def _now_str():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

@st.cache_data(show_spinner=False)
def _today_csv_path():
    return os.path.join(LOG_DIR, f"chatlog-{datetime.now():%Y%m%d}.csv")

def _append_csv(session_id: str, model: str, user_text: str, assistant_text: str):
    path = _today_csv_path()
    new_file = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["timestamp", "session_id", "model", "user", "assistant"])  # header
        writer.writerow([_now_str(), session_id, model, user_text, assistant_text])

# 429 재시도 래퍼 (지수 백오프)
def call_with_retry(send_fn, max_tries=5, base_delay=1.0):
    last_exc = None
    for i in range(max_tries):
        try:
            return send_fn()
        except Exception as e:
            msg = str(e).lower()
            # 429/쿼터류 신호 추정
            is_rate = ("429" in msg) or ("rate" in msg) or ("quota" in msg) or ("exhausted" in msg)
            if is_rate and i < max_tries - 1:
                time.sleep(base_delay * (2 ** i))
                last_exc = e
                continue
            last_exc = e
            break
    raise last_exc

# ------------------ 세션 상태 ------------------
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())

if "messages" not in st.session_state:
    # messages: list of dict(role, content)
    st.session_state.messages = []

if "model_name" not in st.session_state:
    st.session_state.model_name = DEFAULT_MODEL

if "csv_logging" not in st.session_state:
    st.session_state.csv_logging = True

if "api_key" not in st.session_state:
    st.session_state.api_key = os.environ.get("GEMINI_API_KEY") or st.secrets.get("GEMINI_API_KEY", None)

# ------------------ 사이드바 ------------------
with st.sidebar:
    st.subheader("설정")
    # API Key 입력 (secrets 없을 때)
    if not st.session_state.api_key:
        st.session_state.api_key = st.text_input("GEMINI_API_KEY (임시)", type="password")
    else:
        st.success("API Key 확인됨")

    # 모델 선택 (-exp 제외)
    model_choice = st.selectbox(
        "모델 선택",
        options=[m for m in ALLOWED_MODELS if "-exp" not in m],
        index=[m for m in ALLOWED_MODELS if "-exp" not in m].index(DEFAULT_MODEL),
    )
    st.session_state.model_name = model_choice

    # CSV 자동 기록
    st.session_state.csv_logging = st.checkbox("CSV 자동 기록", value=st.session_state.csv_logging)

    # 세션/모델 표시 및 초기화
    st.caption(f"세션 ID: {st.session_state.session_id}")
    st.caption(f"모델: {st.session_state.model_name}")
    if st.button("대화 초기화"):
        st.session_state.messages = []
        st.session_state.session_id = str(uuid.uuid4())
        st.rerun()

# ------------------ 모델 준비 ------------------
if not st.session_state.api_key:
    st.warning("API Key가 필요합니다. 사이드바에서 입력하세요.")
    st.stop()

genai.configure(api_key=st.session_state.api_key)
model = genai.GenerativeModel(st.session_state.model_name,
                              system_instruction=SYSTEM_PROMPT)

# ------------------ UI ------------------
st.title("🎭 문화생활 추천 챗봇")
st.write("원하는 분위기·예산·시간대·지역 등을 알려주시면 정중하게 맞춤 추천해 드려요!")

# 히스토리 출력
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# 입력창
user_input = st.chat_input("예: 서울 강남/금토 저녁/예산 2만원대/대학생/가벼운 전시, 공연…")

# ------------------ 전송 처리 ------------------
if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # Gemini 히스토리로 변환
    history = []
    # 최근 30턴까지만 보냄
    for m in st.session_state.messages[-30:]:
        role = "user" if m["role"] == "user" else "model"
        history.append({"role": role, "parts": [m["content"]]})

    chat = model.start_chat(history=history)

    # 송신 함수
    def _send():
        return chat.send_message(user_input)

    try:
        resp = call_with_retry(_send)
        assistant_text = resp.text
    except Exception as e:
        # 429 지속 실패 시 최근 6턴만 유지 후 세션 재시작
        emsg = str(e)
        if any(k in emsg.lower() for k in ["429", "rate", "quota", "exhausted"]):
            st.info("요청이 혼잡합니다. 최근 6턴만 남기고 세션을 재시작합니다…")
            st.session_state.messages = st.session_state.messages[-6:]
            chat = model.start_chat(history=[
                {"role": ("user" if m["role"] == "user" else "model"), "parts": [m["content"]]}
                for m in st.session_state.messages
            ])
            try:
                resp = call_with_retry(_send)
                assistant_text = resp.text
            except Exception as e2:
                assistant_text = f"죄송합니다. 잠시 후 다시 시도해주세요. (오류: {e2})"
        else:
            assistant_text = f"처리 중 오류가 발생했습니다: {e}"

    st.session_state.messages.append({"role": "assistant", "content": assistant_text})

    with st.chat_message("assistant"):
        st.markdown(assistant_text)

    # CSV 기록
    if st.session_state.csv_logging:
        try:
            _append_csv(st.session_state.session_id, st.session_state.model_name, user_input, assistant_text)
        except Exception:
            pass

# ------------------ 로그 다운로드 ------------------
st.divider()
st.subheader("📥 로그 다운로드")
path = _today_csv_path()
if os.path.exists(path):
    with open(path, "r", encoding="utf-8") as f:
        data = f.read()
    st.download_button(label="오늘 로그 CSV 다운로드", data=data, file_name=os.path.basename(path), mime="text/csv")
else:
    st.caption("오늘 생성된 로그가 없습니다.")

# ------------------ 푸터 ------------------
st.caption("Tip: 무엇을/언제/어디서/예산/연령대를 알려주시면 더 정교하게 추천해 드려요.")


# ------------------ requirements.txt ------------------
# 아래 문자열을 같은 폴더의 requirements.txt 파일로 저장하세요.
# (GitHub 업로드용)
requirements_txt = """
streamlit>=1.38.0
google-generativeai>=0.7.2
"""

with st.expander("requirements.txt 미리보기"):
    st.code(requirements_txt.strip(), language="text")
