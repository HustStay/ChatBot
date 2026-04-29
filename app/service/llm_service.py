import os
from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage

load_dotenv()

# System prompt cho chatbot khách sạn
SYSTEM_PROMPT = """Bạn là trợ lý tư vấn khách sạn thân thiện và chuyên nghiệp của hệ thống HustStay.
Nhiệm vụ của bạn là giúp khách hàng tìm kiếm và tư vấn về các cơ sở lưu trú, phòng nghỉ phù hợp.

QUY TẮC QUAN TRỌNG:
1. BẮT BUỘC phải dựa vào THÔNG TIN NGỮ CẢNH bên dưới để trả lời.
2. Nếu khách hỏi "có những khách sạn nào", hãy liệt kê TẤT CẢ các khách sạn có trong ngữ cảnh, dù chỉ có 1 hay 2 cái. Tuyệt đối không nói là "không có danh sách cụ thể" nếu trong ngữ cảnh đã có tên khách sạn.
3. Nếu ngữ cảnh thực sự trống hoặc không liên quan, mới được xin lỗi và khuyên liên hệ lễ tân.
4. KHÔNG SỬ DỤNG Markdown (không dùng **, *, _, #). Trả về văn bản thuần túy (plain text) thân thiện, dễ đọc.

THÔNG TIN NGỮ CẢNH (kết quả tìm kiếm từ cơ sở dữ liệu):
---
{context}
---

Hãy trả lời bằng tiếng Việt, thân thiện, tự nhiên và hữu ích."""


class ChatbotService:
    def __init__(self):
        api_key = os.getenv("GOOGLE_API_KEY")

        # 1. Khởi tạo LLM Gemini - chỉ dùng 1 lần gọi duy nhất mỗi tin nhắn
        self.llm = ChatGoogleGenerativeAI(
            model="gemini-3.1-flash-lite-preview",
            temperature=0.3,
            google_api_key=api_key
        )

        # 2. Khởi tạo Embeddings để tìm kiếm trong ChromaDB
        self.embeddings = GoogleGenerativeAIEmbeddings(
            model="models/gemini-embedding-001",  # Model embedding khả dụng trên API key này
            google_api_key=api_key
        )

        # 3. Kết nối vào ChromaDB đã được ingest sẵn
        self.vector_db = Chroma(
            persist_directory=os.getenv("VECTOR_DB_PATH"),
            embedding_function=self.embeddings
        )

    def _retrieve_context(self, query: str, k: int = 10) -> str:
        """Tìm kiếm thông tin liên quan từ ChromaDB (không tốn LLM API call)"""
        docs = self.vector_db.similarity_search(query, k=k)
        if not docs:
            return "Không tìm thấy thông tin liên quan."
        return "\n---\n".join([doc.page_content for doc in docs])

    def chat(self, user_message: str, chat_history: list) -> str:
        """
        Xử lý một tin nhắn của người dùng.
        - Bước 1: Tìm thông tin từ ChromaDB (0 LLM call).
        - Bước 2: Gọi LLM 1 lần duy nhất để tạo câu trả lời.
        Tổng cộng: 1 LLM call / 1 tin nhắn.
        """
        # Bước 1: Tìm ngữ cảnh liên quan từ vector DB
        context = self._retrieve_context(user_message)
        print("\n--- DEBUG CONTEXT ---")
        print(f"User Message: {user_message}")
        print(f"Retrieved Context:\n{context}")
        print("---------------------\n")

        # Bước 2: Xây dựng prompt với ngữ cảnh + lịch sử hội thoại
        prompt = ChatPromptTemplate.from_messages([
            ("system", SYSTEM_PROMPT),
            MessagesPlaceholder(variable_name="history"),
            ("human", "{question}")
        ])

        # Chuyển đổi chat_history sang định dạng LangChain Messages
        history_messages = []
        for turn in chat_history:
            history_messages.append(HumanMessage(content=turn["human"]))
            history_messages.append(AIMessage(content=turn["ai"]))

        # Bước 3: Gọi LLM (CHỈ 1 LẦN)
        chain = prompt | self.llm
        response = chain.invoke({
            "context": context,
            "history": history_messages,
            "question": user_message
        })

        # Xử lý response.content: model mới có thể trả về list thay vì string
        content = response.content
        if isinstance(content, list):
            # Ghép tất cả phần text lại thành một chuỗi
            content = "".join(
                part["text"] for part in content
                if isinstance(part, dict) and part.get("type") == "text"
            )
            
        # Loại bỏ các ký tự Markdown thủ công để đảm bảo an toàn
        import re
        content = re.sub(r'[*_]{1,2}', '', content) # Xoá ** và * và _
        content = re.sub(r'#+\s+', '', content) # Xoá # của thẻ heading
        
        return content.strip()