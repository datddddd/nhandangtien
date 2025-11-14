import cv2
from modules.feature_matching import load_dataset, recognize_currency
from modules.preprocessing import preprocess_image

dataset = load_dataset("dataset/")
img = cv2.imread("test/test1.jpg")

gray, edges = preprocess_image(img)
label, score = recognize_currency(img, dataset)

print(f"Tờ tiền được nhận dạng là: {label} đồng (score={score})")

cv2.putText(img, f"{label} dong", (30, 50),
            cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
cv2.imshow("Ket qua", img)
cv2.imshow("Canh phat hien", edges)
cv2.waitKey(0)
cv2.destroyAllWindows()
