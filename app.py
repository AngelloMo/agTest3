import streamlit as st
import json
import time
from utils.ollama_client import (
    chat_with_gemma, 
    encode_image_to_base64, 
    convert_pdf_to_image,
    get_pdf_page_count,
    pil_image_to_base64,
    parse_thinking_response,
    check_ollama_connection,
    MODEL_NAME
)
from utils.prompt_templates import (
    IMAGE_ANALYZER_PROMPT,
    SOLUTION_GENERATOR_PROMPT,
    LESSON_PLAN_PROMPT,
    QUESTION_GENERATOR_PROMPT,
    COUNSELOR_PROMPT
)

# 페이지 설정
st.set_page_config(
    page_title="🎓 Gemma 4 AI 교육 도우미",
    page_icon="🎓",
    layout="wide"
)

# 커스텀 CSS (프리미엄 느낌)
st.markdown("""
<style>
    .main { background-color: #f8f9fa; }
    .stButton>button { width: 100%; border-radius: 10px; height: 3em; background-color: #4A90E2; color: white; }
    .stExpander { background-color: #ffffff; border-radius: 10px; border: 1px solid #e0e0e0; }
    .status-online { color: #28a745; font-weight: bold; }
    .status-offline { color: #dc3545; font-weight: bold; }
</style>
""", unsafe_allow_html=True)

# 세션 상태 초기화
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "last_response" not in st.session_state:
    st.session_state.last_response = ""

# 사이드바 구성
with st.sidebar:
    st.title("🎓 Gemma 4 교육 도우미")
    st.markdown("---")
    
    # 도구 선택 메뉴 (Selectbox를 사용하여 라디오 버튼의 인덱스 오류 방지)
    menu_options = {
        "analyzer": "📸 이미지 분석기",
        "solver": "🧠 단계별 풀이",
        "lesson": "📄 교안 생성기",
        "generator": "📝 문항 생성기",
        "counselor": "💬 교육 상담"
    }
    
    selected_key = st.sidebar.selectbox(
        "🛠️ 도구 선택",
        options=list(menu_options.keys()),
        format_func=lambda x: menu_options[x],
        key="main_menu_stable"
    )
    menu = menu_options[selected_key]
    
    st.markdown("---")
    st.subheader("⚙️ 시스템 상태")
    is_connected = check_ollama_connection()
    if is_connected:
        st.markdown(f"사용 모델: **{MODEL_NAME}**")
        st.markdown(f"Ollama 상태: <span class='status-online'>🟢 연결됨</span>", unsafe_allow_html=True)
    else:
        st.markdown(f"Ollama 상태: <span class='status-offline'>🔴 연결 안됨</span>", unsafe_allow_html=True)
        st.warning("터미널에서 'ollama serve'를 실행해주세요.")
    
    if st.button("🔄 대화 초기화"):
        st.session_state.chat_history = []
        st.rerun()

# 공통 함수: 스트리밍 응답 표시
def display_streaming_response(response, is_thinking=False):
    full_text = ""
    placeholder = st.empty()
    
    for line in response.iter_lines():
        if line:
            chunk = json.loads(line)
            if "message" in chunk and "content" in chunk["message"]:
                content = chunk["message"]["content"]
                full_text += content
                placeholder.markdown(full_text + "▌")
    
    placeholder.markdown(full_text)
    return full_text

# --- 기능 1: 이미지 기반 문제 분석기 ---
if menu == "📸 이미지 분석기":
    st.header("📸 이미지 기반 문제 분석기 (이미지 및 PDF 지원)")
    st.info("시험지, 교과서, 학생 답안 이미지 또는 PDF 파일을 분석합니다.")
    
    uploaded_file = st.file_uploader("이미지 또는 PDF 업로드", type=["png", "jpg", "jpeg", "pdf"], key="img_analyzer_upload")
    
    col1, col2 = st.columns([1, 1])
    
    img_b64 = None
    
    with col1:
        if uploaded_file:
            if uploaded_file.name.lower().endswith(".pdf"):
                # PDF 파일 처리
                try:
                    page_count = get_pdf_page_count(uploaded_file)
                    selected_page = 0
                    if page_count > 1:
                        selected_page = st.slider("📄 분석할 페이지 선택", 1, page_count, 1, key="pdf_page_slider") - 1
                    
                    with st.spinner("📄 PDF 페이지를 변환하는 중..."):
                        img_obj = convert_pdf_to_image(uploaded_file, selected_page)
                        st.image(img_obj, caption=f"PDF {selected_page + 1}페이지", use_container_width=True)
                        img_b64 = pil_image_to_base64(img_obj)
                except Exception as e:
                    st.error(f"PDF 변환 오류: {e}")
            else:
                # 일반 이미지 파일 처리
                st.image(uploaded_file, caption="업로드된 이미지", use_container_width=True)
                img_b64 = encode_image_to_base64(uploaded_file)
    
    with col2:
        # 분석 유형 (Selectbox로 교체하여 안정성 확보)
        analysis_options = {
            "text": "문제 텍스트 추출",
            "grading": "답안 채점 보조",
            "difficulty": "난이도 분석"
        }
        selected_analysis = st.selectbox(
            "분석 유형 선택", 
            options=list(analysis_options.keys()),
            format_func=lambda x: analysis_options[x],
            key=f"{selected_key}_analysis_type"
        )
        analysis_type = analysis_options[selected_analysis]
        
        user_input = st.text_area("추가 요청 사항 (필요시)", placeholder="예: 구체적인 채점 기준을 적어주세요.", key=f"{selected_key}_input")
        
        if st.button("🚀 분석 시작", key=f"{selected_key}_solve_btn"):
            if img_b64:
                prompt = f"분석 유형: {analysis_type}\n요청 사항: {user_input if user_input else '기본 분석 수행'}"
                
                with st.chat_message("assistant"):
                    try:
                        with st.status("🚀 Gemma 4가 이미지를 분석하고 있습니다...", expanded=True):
                            response = chat_with_gemma([{"role": "user", "content": prompt}], IMAGE_ANALYZER_PROMPT, images=[img_b64])
                            display_streaming_response(response)
                    except Exception as e:
                        st.error(f"분석 중 오류가 발생했습니다: {e}")
            else:
                st.warning("이미지 또는 PDF 파일을 먼저 업로드해주세요.")

# --- 기능 2: 단계별 풀이 생성기 ---
elif menu == "🧠 단계별 풀이":
    st.header("🧠 단계별 풀이 생성기 (Thinking Mode)")
    st.info("문제를 입력하면 Gemma 4의 추론 과정을 거쳐 상세 풀이를 제공합니다.")
    
    problem_input = st.text_area("문제 입력", placeholder="수학 또는 과학 문제를 입력하세요.", key="solution_text_input")
    uploaded_problem_img = st.file_uploader("문제 이미지 또는 PDF 업로드 (선택)", type=["png", "jpg", "jpeg", "pdf"], key="solution_img_upload")
    
    if st.button("📝 풀이 생성", key=f"{selected_key}_gen_btn"):
        if problem_input or uploaded_problem_img:
            images = None
            if uploaded_problem_img:
                try:
                    uploaded_problem_img.seek(0) # UI 레벨에서도 안전하게 초기화
                    if uploaded_problem_img.name.lower().endswith(".pdf"):
                        img_obj = convert_pdf_to_image(uploaded_problem_img, 0) # 첫 페이지 기준
                        images = [pil_image_to_base64(img_obj)]
                    else:
                        images = [encode_image_to_base64(uploaded_problem_img)]
                except Exception as e:
                    st.error(f"파일 처리 중 오류가 발생했습니다: {e}")
            
            with st.status("🧠 AI가 문제를 분석하고 해결책을 고민하는 중...", expanded=True) as status:
                try:
                    # Thinking 모드 응답은 한 번에 받아서 파싱하는 것이 안전함 (스트리밍 시 파싱 복잡)
                    response = chat_with_gemma([{"role": "user", "content": problem_input}], SOLUTION_GENERATOR_PROMPT, images=images, stream=False)
                    full_content = response.json()["message"]["content"]
                    thinking, final = parse_thinking_response(full_content)
                    
                    if thinking:
                        st.markdown("### 🔍 내부 추론 과정")
                        st.code(thinking)
                    status.update(label="✅ 분석 완료!", state="complete", expanded=False)
                    
                    st.markdown("### 📒 단계별 상세 풀이")
                    st.markdown(final)
                except Exception as e:
                    st.error(f"오류: {e}")
        else:
            st.warning("문제 텍스트를 입력하거나 이미지를 업로드해주세요.")

# --- 기능 3: 교안/학습자료 생성기 ---
elif menu == "📄 교안 생성기":
    st.header("📄 교안/학습자료 생성기")
    st.info("수업 정보를 입력하여 체계적인 지도안을 생성합니다.")
    
    with st.form("lesson_plan_form"):
        col1, col2 = st.columns(2)
        with col1:
            subject = st.selectbox("과목", ["국어", "수학", "영어", "사회", "과학", "기타"])
            grade = st.selectbox("학년", ["초등 1~3", "초등 4~6", "중학교 1~3", "고등학교 1~3"])
        with col2:
            unit = st.text_input("단원명")
            duration = st.number_input("수업 시간 (분)", value=45, step=5)
        
        goal = st.text_area("학습 목표", key=f"{selected_key}_goal")
        
        # 생성 유형 (Selectbox로 교체)
        plan_options = {
            "guide": "수업 지도안",
            "activity": "학습 활동지",
            "evaluation": "평가 계획서"
        }
        selected_plan = st.selectbox(
            "생성 유형", 
            options=list(plan_options.keys()),
            format_func=lambda x: plan_options[x],
            key=f"{selected_key}_plan_type"
        )
        plan_type = plan_options[selected_plan]
        
        submit = st.form_submit_button("📄 자료 생성")
        
        if submit:
            if unit and goal:
                prompt = f"과목: {subject}\n학년: {grade}\n단원명: {unit}\n수업시간: {duration}분\n학습목표: {goal}\n유형: {plan_type}"
                with st.chat_message("assistant"):
                    try:
                        response = chat_with_gemma([{"role": "user", "content": prompt}], LESSON_PLAN_PROMPT)
                        st.session_state.last_response = display_streaming_response(response)
                        st.download_button("📥 다운로드 (Markdown)", st.session_state.last_response, file_name=f"{unit}_{plan_type}.md")
                    except Exception as e:
                        st.error(f"오류: {e}")
            else:
                st.warning("단원명과 학습 목표를 입력해주세요.")

# --- 기능 4: 평가문항 자동 생성기 ---
elif menu == "📝 문항 생성기":
    st.header("📝 평가문항 자동 생성기")
    st.info("학습 내용을 바탕으로 퀄리티 높은 평가 문항을 출제합니다.")
    
    # 입력 방식 (Selectbox로 교체)
    input_options = {
        "text": "텍스트 직접 입력",
        "file": "학습 자료 이미지/PDF 업로드"
    }
    selected_input = st.selectbox(
        "입력 방식", 
        options=list(input_options.keys()),
        format_func=lambda x: input_options[x],
        key=f"{selected_key}_input_type"
    )
    input_type = input_options[selected_input]
    
    learning_content = ""
    q_images = None
    
    if input_type == "text":
        learning_content = st.text_area("학습 내용 또는 지문 입력", key=f"{selected_key}_text_input")
    else:
        q_file = st.file_uploader("지문/자료 이미지 또는 PDF 업로드", type=["png", "jpg", "jpeg", "pdf"], key=f"{selected_key}_file_upload")
        if q_file:
            q_file.seek(0)
            if q_file.name.lower().endswith(".pdf"):
                try:
                    page_count = get_pdf_page_count(q_file)
                    selected_page = 0
                    if page_count > 1:
                        selected_page = st.slider("📄 지문으로 사용할 페이지 선택", 1, page_count, 1, key=f"{selected_key}_pdf_slider") - 1
                    
                    with st.spinner("📄 PDF 페이지를 변환하는 중..."):
                        img_obj = convert_pdf_to_image(q_file, selected_page)
                        st.image(img_obj, width=400, caption=f"PDF {selected_page + 1}페이지")
                        q_images = [pil_image_to_base64(img_obj)]
                except Exception as e:
                    st.error(f"PDF 변환 중 오류가 발생했습니다: {e}")
            else:
                q_images = [encode_image_to_base64(q_file)]
                st.image(q_file, width=400)

    q_types = st.multiselect("문항 유형 (중복 가능)", ["선택형(4지선다)", "단답형", "서술형", "참/거짓", "빈칸 채우기"], default=["선택형(4지선다)", "서술형"])
    q_count = st.slider("문항 수", 1, 10, 3)
    difficulty = st.select_slider("난이도", options=["하", "중", "상"], value="중")
    
    if st.button("📝 문항 출제"):
        if learning_content or q_images:
            prompt = f"유형: {', '.join(q_types)}\n문항 수: {q_count}\n난이도: {difficulty}\n학습 내용: {learning_content}"
            with st.status("📝 교과 역량을 고려하여 문항을 출제하는 중...", expanded=True) as status:
                try:
                    response = chat_with_gemma([{"role": "user", "content": prompt}], QUESTION_GENERATOR_PROMPT, images=q_images, stream=False)
                    full_content = response.json()["message"]["content"]
                    thinking, final = parse_thinking_response(full_content)
                    
                    if thinking:
                        st.markdown("### 🎯 출제 의도 및 사고 과정")
                        st.code(thinking)
                    status.update(label="✅ 문항 생성 완료!", state="complete", expanded=False)
                    
                    st.markdown("### 📝 생성된 평가 문항")
                    st.markdown(final)
                except Exception as e:
                    st.error(f"오류: {e}")
        else:
            st.warning("학습 내용을 입력하거나 이미지를 업로드해주세요.")

# --- 기능 5: 교육 상담 ---
elif menu == "💬 교육 상담":
    st.header("💬 교육 전문가 상담 챗봇")
    st.info("교수법, 생활지도, 학급 경영 등 고민을 나누어보세요.")
    
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    
    if user_chat := st.chat_input("상담하고 싶은 내용을 입력하세요..."):
        st.session_state.chat_history.append({"role": "user", "content": user_chat})
        with st.chat_message("user"):
            st.markdown(user_chat)
            
        with st.chat_message("assistant"):
            try:
                response = chat_with_gemma(st.session_state.chat_history, COUNSELOR_PROMPT)
                full_response = display_streaming_response(response)
                st.session_state.chat_history.append({"role": "assistant", "content": full_response})
            except Exception as e:
                st.error(f"오류: {e}")
