import os
import statistics
import sys
from PIL import Image, ImageOps

# Khắc phục lỗi in tiếng Việt trên Console Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding='utf-8')

try:
    from rembg import remove
except ImportError:
    print("❌ Thư viện rembg chưa được cài đặt.")
    print("Vui lòng mở Terminal và chạy lệnh: pip install rembg")
    sys.exit(1)

def get_optimal_target_size(root_dir, valid_extensions):
    widths = []
    heights = []
    
    for dirpath, dirnames, filenames in os.walk(root_dir):
        # Bỏ qua các thư mục output để không quét đệ quy vô tận
        dirnames[:] = [d for d in dirnames if d not in ["image_resize", "image_xoa_nen", ".venv", "venv"]]
            
        for f in filenames:
            if os.path.splitext(f)[1].lower() in valid_extensions:
                try:
                    with Image.open(os.path.join(dirpath, f)) as img:
                        widths.append(img.width)
                        heights.append(img.height)
                except:
                    pass
                    
    if not widths:
        return None
        
    # Quyết định kích thước: Sử dụng Trung vị (Median) của toàn bộ các ảnh
    # Trung vị giúp loại bỏ các ảnh quá to hoặc quá nhỏ làm hỏng kích thước chung.
    target_w = int(statistics.median(widths))
    target_h = int(statistics.median(heights))
    
    return (target_w, target_h)

def process_images_pipeline(root_dir):
    valid_extensions = {".png", ".jpeg", ".jpg", ".bmp", ".gif", ".webp"}
    
    print("🔍 Đang đọc toàn bộ ảnh để tính toán kích thước chung phù hợp nhất...")
    target_size = get_optimal_target_size(root_dir, valid_extensions)
    
    if not target_size:
        print("❌ Không tìm thấy ảnh nào!")
        return
        
    tw, th = target_size
    print(f"🎯 Đã quyết định xong kích thước cho toàn bộ ảnh: {tw}x{th} px (Dựa vào số đông)")
    
    resize_dir = os.path.join(root_dir, "image_resize")
    bg_rm_dir = os.path.join(root_dir, "image_xoa_nen")
    
    for dirpath, dirnames, filenames in os.walk(root_dir):
        dirnames[:] = [d for d in dirnames if d not in ["image_resize", "image_xoa_nen", ".venv", "venv"]]
            
        for f in filenames:
            ext = os.path.splitext(f)[1].lower()
            if ext in valid_extensions:
                file_path = os.path.join(dirpath, f)
                
                # Giữ nguyên cấu trúc thư mục con (ví dụ: folder bò sữa, trâu nước...)
                rel_path = os.path.relpath(dirpath, root_dir)
                out_resize_path = os.path.join(resize_dir, rel_path)
                out_bg_rm_path = os.path.join(bg_rm_dir, rel_path)
                
                os.makedirs(out_resize_path, exist_ok=True)
                os.makedirs(out_bg_rm_path, exist_ok=True)
                
                try:
                    with Image.open(file_path) as img:
                        img = img.convert("RGB")
                        w, h = img.size
                        
                        # --- BƯỚC 1: RESIZE ---
                        # Nếu ảnh có bất kỳ cạnh nào lớn hơn target -> Cắt bớt phần rìa một cách thông minh (Crop Center)
                        if w > tw or h > th:
                            img_resized = ImageOps.fit(img, target_size, centering=(0.5, 0.5))
                        else:
                            # Nếu ảnh nhỏ hơn hoàn toàn -> Kéo giãn (Stretch)
                            img_resized = img.resize(target_size, Image.Resampling.LANCZOS)
                        
                        # Lưu ảnh Resize vào thư mục `image_resize`
                        base_name = os.path.splitext(f)[0]
                        resize_file_path = os.path.join(out_resize_path, base_name + ".jpg")
                        img_resized.save(resize_file_path, "JPEG", quality=95)
                        
                        # --- BƯỚC 2: XÓA NỀN ---
                        # Gọi thư viện AI rembg để xóa nền từ bức ảnh đã resize chuẩn khung
                        img_no_bg = remove(img_resized)
                        
                        # Lưu ảnh xóa nền vào thư mục `image_xoa_nen`. Lưu ý bắt buộc đuôi .PNG để có nền trong suốt
                        bg_rm_file_path = os.path.join(out_bg_rm_path, base_name + ".png")
                        img_no_bg.save(bg_rm_file_path, "PNG")
                        
                        print(f"  ✅ [Xong]: {f}")
                        
                except Exception as e:
                    print(f"  ❌ [Lỗi - {f}]: {e}")
                    
    print(f"\n🎉 HOÀN TẤT!")
    print(f"📂 Các ảnh được resize lưu tại: {resize_dir}")
    print(f"📂 Các ảnh AI xóa nền lưu tại: {bg_rm_dir}")

if __name__ == "__main__":
    target_dir = os.path.dirname(os.path.abspath(__file__))
    process_images_pipeline(target_dir)
