import requests
import base64
import json
import re
from typing import List, Dict, Tuple, Optional, Union
import fitz # PyMuPDF
from PIL import Image
import io

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL_NAME = "gemma4:e4b"

def encode_image_to_base64(uploaded_file) -> str:
    """Streamlit UploadedFile을 base64 문자열로 변환"""
    return base64.b64encode(uploaded_file.getvalue()).decode("utf-8")

def convert_pdf_to_image(uploaded_file, page_num: int = 0) -> Image.Image:
    """PDF 파일의 특정 페이지를 PIL Image로 변환"""
    if uploaded_file is None:
        raise ValueError("파일이 업로드되지 않았습니다.")
        
    uploaded_file.seek(0)
    pdf_data = uploaded_file.read()
    
    if not pdf_data:
        raise ValueError("PDF 파일 데이터가 비어 있습니다.")
        
    try:
        doc = fitz.open(stream=pdf_data, filetype="pdf")
        page = doc.load_page(page_num)
        pix = page.get_pixmap()
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        doc.close()
        return img
    except Exception as e:
        raise Exception(f"PDF를 이미지로 변환하는 중 오류가 발생했습니다: {str(e)}")

def get_pdf_page_count(uploaded_file) -> int:
    """PDF 파일의 총 페이지 수 반환"""
    if uploaded_file is None:
        return 0
        
    uploaded_file.seek(0)
    pdf_data = uploaded_file.read()
    
    if not pdf_data:
        return 0
        
    try:
        doc = fitz.open(stream=pdf_data, filetype="pdf")
        count = doc.page_count
        doc.close()
        return count
    except:
        return 0

def pil_image_to_base64(img: Image.Image) -> str:
    """PIL Image 객체를 base64 문자열로 변환"""
    buffered = io.BytesIO()
    img.save(buffered, format="PNG")
    return base64.b64encode(buffered.getvalue()).decode("utf-8")

def parse_thinking_response(text: str) -> Tuple[str, str]:
    """
    Thinking 모드 응답에서 사고 과정과 최종 답변을 분리합니다.
    Gemma 4 형식: <|channel>thought\n[내부 추론]<channel|>[최종 답변]
    """
    pattern = r'<\|channel>thought\n(.*?)<channel\|>'
    match = re.search(pattern, text, re.DOTALL)
    
    if match:
        thinking = match.group(1).strip()
        final = text[match.end():].strip()
        return thinking, final
    
    return "", text

def chat_with_gemma(
    messages: List[Dict],
    system_prompt: str,
    images: Optional[List[str]] = None,
    stream: bool = True,
    options: Optional[Dict] = None
):
    """
    Ollama API를 통해 Gemma 4와 대화합니다.
    """
    # 기본 옵션 설정
    default_options = {"temperature": 1.0, "top_p": 0.95, "top_k": 64}
    if options:
        default_options.update(options)

    # 전체 메시지 구성 (시스템 프롬프트 포함)
    full_messages = [{"role": "system", "content": system_prompt}]
    
    # 히스토리 추가 및 이미지 처리
    for i, msg in enumerate(messages):
        m = {"role": msg["role"], "content": msg["content"]}
        # 마지막 사용자 메시지에 이미지가 있으면 추가
        if msg["role"] == "user" and images and i == len(messages) - 1:
            m["images"] = images
        full_messages.append(m)
    
    payload = {
        "model": MODEL_NAME,
        "messages": full_messages,
        "stream": stream,
        "options": default_options
    }
    
    try:
        response = requests.post(OLLAMA_URL, json=payload, stream=stream, timeout=60)
        response.raise_for_status()
        return response
    except Exception as e:
        raise Exception(f"Ollama API 호출 중 오류 발생: {str(e)}")

def check_ollama_connection() -> bool:
    """Ollama 서버 연결 상태 확인"""
    try:
        response = requests.get("http://localhost:11434/api/tags", timeout=5)
        return response.status_code == 200
    except:
        return False
