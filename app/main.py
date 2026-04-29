from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from app.service.llm_service import ChatbotService
import uvicorn

app = FastAPI(title="HustStay AI Chatbot")

# Khởi tạo một instance chatbot duy nhất để tiết kiệm tài nguyên
chatbot = ChatbotService()

# Dictionary lưu lịch sử hội thoại theo session_id
# Format: { "session_id": [{"human": "...", "ai": "..."}, ...] }
session_histories: dict = {}

class ChatRequest(BaseModel):
    message: str
    session_id: str = "default_user"

class ChatResponse(BaseModel):
    reply: str
    session_id: str

@app.post("/api/v1/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    try:
        # Lấy lịch sử hội thoại của session này (tạo mới nếu chưa có)
        history = session_histories.setdefault(request.session_id, [])

        # Gọi chatbot (chỉ tốn 1 LLM API call)
        reply = chatbot.chat(
            user_message=request.message,
            chat_history=history
        )

        # Lưu lại lịch sử
        history.append({"human": request.message, "ai": reply})

        # Giới hạn lịch sử tối đa 10 lượt để tránh prompt quá dài
        if len(history) > 10:
            history.pop(0)

        return ChatResponse(reply=reply, session_id=request.session_id)

    except Exception as e:
        error_msg = str(e)
        print(f"--- LOG ERROR ---: {error_msg}")
        if "429" in error_msg or "RESOURCE_EXHAUSTED" in error_msg:
            raise HTTPException(
                status_code=429,
                detail="Hệ thống đang bận, vui lòng thử lại sau vài giây."
            )
        raise HTTPException(status_code=500, detail=f"Bot error: {error_msg}")

@app.delete("/api/v1/chat/{session_id}")
async def clear_history(session_id: str):
    """Xóa lịch sử hội thoại của một session"""
    session_histories.pop(session_id, None)
    return {"message": f"Đã xóa lịch sử của session '{session_id}'"}

@app.get("/health")
async def health():
    return {"status": "ok"}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)