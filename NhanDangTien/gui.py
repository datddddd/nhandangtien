import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk
import cv2
from modules.feature_matching import load_dataset, recognize_currency

dataset = load_dataset("dataset/")

def open_image():
    filepath = filedialog.askopenfilename()
    if not filepath:
        return
    img = cv2.imread(filepath)
# Gán 3 giá trị trả về cho 3 biến: label, score, và một biến 'debug_info'
    # ...
    label, score, _, kp1, matches, kp2, img_gray_test = recognize_currency(img, dataset)
    
    # --- LOGIC VẼ KHỚP ĐẶC TRƯNG ---
    # Lấy ảnh mẫu tốt nhất từ dataset
    if label != "Không xác định":
        img_model_best = dataset[label]["img"]
    else:
        # Nếu không xác định, không vẽ khớp, chỉ dùng ảnh gốc
        img_model_best = None 

    if matches and img_model_best is not None:
        # Sử dụng cv2.drawMatches để vẽ khớp.
        # flag=2 (DRAW_RICH_KEYPOINTS) để vẽ thêm thông tin.
        img_with_matches = cv2.drawMatches(
            img_model_best, kp1, img_gray_test, kp2, matches, None, 
            flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
        )
        
        # Ghi đè ảnh hiển thị bằng ảnh đã vẽ khớp (img_with_matches)
        img_display = img_with_matches
    else:
        # Nếu không có khớp, chỉ hiển thị ảnh màu ban đầu
        img_display = img 
    
    # Ghi chú lên ảnh khớp/ảnh gốc
    cv2.putText(img_display, f"{label} dong (Score: {score})", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
    
    # Cập nhật hiển thị giao diện
    img_rgb = cv2.cvtColor(img_display, cv2.COLOR_BGR2RGB)
    # ...
    # Xóa dòng putText cũ vì đã thêm vào ở logic vẽ khớp
    # Dòng này giữ nguyên từ logic vẽ khớp ở bước B:
    # cv2.putText(img_display, f"{label} dong (Score: {score})", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
    
    # Chỉ cần chuyển đổi img_display sang RGB để hiển thị
    img_rgb = cv2.cvtColor(img_display, cv2.COLOR_BGR2RGB)
    imgtk = ImageTk.PhotoImage(Image.fromarray(img_rgb))
    lbl_img.config(image=imgtk)
    lbl_img.image = imgtk
    lbl_result.config(text=f"Kết quả: {label} đồng")

root = tk.Tk()
root.title("Nhận dạng tờ tiền Việt Nam")
btn = tk.Button(root, text="Chọn ảnh", command=open_image)
btn.pack()
lbl_img = tk.Label(root)
lbl_img.pack()
lbl_result = tk.Label(root, text="Kết quả: ")
lbl_result.pack()
root.mainloop()
