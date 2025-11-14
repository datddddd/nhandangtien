import cv2

def preprocess_image(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray, edges = preprocess_image(img)  # Nhưng thực tế bạn chỉ cần gray cho ORB, edges có thể dùng cho gì khác nếu cần.
    blur = cv2.GaussianBlur(gray, (5,5), 0)
    edges = cv2.Canny(blur, 50, 150)
    return gray, edges
