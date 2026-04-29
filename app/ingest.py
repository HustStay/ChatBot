import os
import shutil
from sqlalchemy import create_engine, text
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from dotenv import load_dotenv

load_dotenv()

def ingest_data():
    hotel_engine = create_engine(os.getenv("HOTEL_DB_URL"))
    room_engine = create_engine(os.getenv("ROOM_DB_URL"))
    documents = []

    # Xóa DB cũ để tránh duplicate khi chạy lại
    db_path = os.getenv("VECTOR_DB_PATH")
    if os.path.exists(db_path):
        shutil.rmtree(db_path)
        print(f"Đã xóa DB cũ tại {db_path}")

    # --- Lấy dữ liệu từ Hotel Service ---
    print("Đang quét dữ liệu từ Hotel Service...")
    hotel_name_map = {}  # {hotel_id: hotel_name} để dùng khi ingest phòng
    with hotel_engine.connect() as conn:
        # Lấy thông tin cơ bản của từng khách sạn
        query = text("SELECT id, home_name, description, street, district, city, country FROM homes")
        hotels = conn.execute(query)

        # Lấy danh sách tiện ích cho TẤT CẢ khách sạn (1 query duy nhất)
        amenity_query = text("""
            SELECT ha.home_id, a.name, a.category
            FROM home_amenities ha
            JOIN amenities a ON ha.amenity_id = a.id
            ORDER BY ha.home_id, a.category, a.name
        """)
        amenity_rows = conn.execute(amenity_query).fetchall()

        # Gom tiện ích theo home_id
        amenities_map = {}  # {home_id: [(name, category), ...]}
        for row in amenity_rows:
            home_id = str(row.home_id)
            amenities_map.setdefault(home_id, []).append((row.name, row.category))

        for h in hotels:
            hotel_name_map[str(h.id)] = h.home_name
            full_address = f"{h.street}, {h.district}, {h.city}, {h.country}"

            # Xây dựng chuỗi tiện ích
            amenities_list = amenities_map.get(str(h.id), [])
            if amenities_list:
                # Nhóm theo category để dễ đọc
                by_category = {}
                for name, category in amenities_list:
                    by_category.setdefault(category, []).append(name)
                amenity_parts = []
                for cat, names in by_category.items():
                    amenity_parts.append(f"{cat}: {', '.join(names)}")
                amenities_str = "; ".join(amenity_parts)
                amenity_content = f" Tiện ích: {amenities_str}."
            else:
                amenity_content = ""

            content = (
                f"Cơ sở lưu trú: {h.home_name}. "
                f"Địa chỉ: {full_address}. "
                f"Mô tả chi tiết: {h.description}."
                f"{amenity_content}"
            )
            documents.append(Document(page_content=content, metadata={"id": str(h.id), "source": "hotel_db"}))
            print(f"  → [{h.home_name}] {len(amenities_list)} tiện ích")

    # --- Lấy dữ liệu từ Room Service ---
    print("Đang quét dữ liệu từ Room Service...")
    with room_engine.connect() as conn:
        # Lấy thông tin phòng cơ bản
        room_query = text("""
            SELECT id, hotel_id, room_number, room_type, price_per_night, capacity, description
            FROM rooms
            WHERE is_active = true
        """)
        rooms = conn.execute(room_query).fetchall()

        # Lấy tiện ích của TẤT CẢ phòng (1 query duy nhất)
        room_amenity_query = text("""
            SELECT ra.room_id, ra.amenity_name, ra.description
            FROM room_amenities ra
            WHERE ra.is_active = true
            ORDER BY ra.room_id, ra.amenity_name
        """)
        room_amenity_rows = conn.execute(room_amenity_query).fetchall()

        # Gom tiện ích theo room_id
        room_amenities_map = {}  # {room_id: [(amenity_name, description), ...]}
        for row in room_amenity_rows:
            room_id = str(row.room_id)
            room_amenities_map.setdefault(room_id, []).append((row.amenity_name, row.description))

        for r in rooms:
            # Lấy tên khách sạn từ map để nhúng vào nội dung phòng
            hotel_name = hotel_name_map.get(str(r.hotel_id), f"Khách sạn ID {r.hotel_id}")

            # Xây dựng chuỗi tiện ích phòng
            room_amenities_list = room_amenities_map.get(str(r.id), [])
            if room_amenities_list:
                amenity_names = [name for name, desc in room_amenities_list]
                room_amenity_str = f" Tiện ích phòng: {', '.join(amenity_names)}."
            else:
                room_amenity_str = ""

            content = (
                f"Khách sạn: {hotel_name}. "
                f"Số phòng: {r.room_number}. "
                f"Loại phòng: {r.room_type}. "
                f"Giá mỗi đêm: {r.price_per_night} VND. "
                f"Sức chứa: {r.capacity} người. "
                f"Mô tả phòng: {r.description}."
                f"{room_amenity_str}"
            )
            documents.append(Document(
                page_content=content,
                metadata={"room_id": str(r.id), "hotel_id": str(r.hotel_id), "source": "room_db"}
            ))
            print(f"  → [{hotel_name}] Phòng {r.room_number} ({r.room_type}) - {len(room_amenities_list)} tiện ích")

    # --- Tạo Embedding bằng GEMINI và lưu vào ChromaDB ---
    if documents:
        print(f"Đang tạo vector bằng Gemini cho {len(documents)} bản ghi...")
        
        # Cấu hình dùng Gemini Embedding
        embeddings = GoogleGenerativeAIEmbeddings(
            model="models/gemini-embedding-001",
            google_api_key=os.getenv("GOOGLE_API_KEY")
        )
        
        vector_db = Chroma.from_documents(
            documents=documents,
            embedding=embeddings,
            persist_directory=os.getenv("VECTOR_DB_PATH")
        )
        print(f"Thành công! Dữ liệu đã lưu tại {os.getenv('VECTOR_DB_PATH')}")
    else:
        print("Không tìm thấy dữ liệu!")

if __name__ == "__main__":
    ingest_data()