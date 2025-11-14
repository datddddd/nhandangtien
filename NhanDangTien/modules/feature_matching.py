import cv2
import os

# ORB
orb = cv2.ORB_create(nfeatures=1000)

def load_dataset(dataset_path):
    """
    Load ảnh mẫu: trả về dict: label -> {"des": descriptors, "kp": keypoints, "img": img}
    """
    dataset = {}
    for filename in os.listdir(dataset_path):
        if filename.lower().endswith((".jpg", ".png", ".jpeg")):
            label = os.path.splitext(filename)[0]
            img_path = os.path.join(dataset_path, filename)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                print(f"❌ Lỗi: Không thể tải ảnh mẫu: {filename}. Bỏ qua.")
                continue
            # chuẩn hoá kích thước mẫu (giữ tỉ lệ) - tùy chọn nhưng giúp ổn định
            # bạn có thể điều chỉnh target_width theo mong muốn
            target_width = 800
            h, w = img.shape[:2]
            if w != target_width:
                scale = target_width / float(w)
                img = cv2.resize(img, (target_width, int(h * scale)))

            kp, des = orb.detectAndCompute(img, None)
            dataset[label] = {"des": des, "kp": kp, "img": img}
            # debug
            # print(f"Loaded {label}: kp={len(kp) if kp is not None else 0}")
    return dataset
def recognize_currency(img, dataset, debug=False):
    """
    Nhận dạng: sử dụng knnMatch + Lowe ratio test.
    Trả về (best_label, best_good_match_count, debug_info, best_kp1, best_matches, kp2, gray)
    """
    # chuẩn hoá ảnh test: gray + resize theo width tương tự mẫu (giữ tỉ lệ)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    target_width = 800
    h, w = gray.shape[:2]
    if w != target_width:
        scale = target_width / float(w)
        gray = cv2.resize(gray, (target_width, int(h * scale)))

    kp2, des2 = orb.detectAndCompute(gray, None)
    if des2 is None or len(des2) == 0:
        return "Không xác định", 0, {}, None, None, None, gray
    # BFMatcher với Hamming cho ORB
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

    best_label = "Không xác định"
    best_score = 0
    debug_info = {}

    # Khởi tạo best_kp1 và best_matches để tránh lỗi nếu không cập nhật
    best_kp1 = None
    best_matches = None

    for label, data in dataset.items():
        des1 = data.get("des", None)
        if des1 is None or len(des1) == 0:
            continue

        # knn match (k=2) để dùng Lowe ratio test
        try:
            matches = bf.knnMatch(des1, des2, k=2)
        except Exception as e:
            # có thể xảy ra khi descriptors không hợp lệ
            if debug:
                print(f"Error matching {label}: {e}")
            continue

        # Lowe's ratio test
        good = []
        ratio_thresh = 0.75  # bạn có thể điều chỉnh (0.7..0.8)
        for m_n in matches:
            if len(m_n) != 2:
                continue
            m, n = m_n
            if m.distance < ratio_thresh * n.distance:
                good.append(m)

        # Chuẩn hoá score: số good matches chia cho min(len(des1), len(des2))
        denom = min(len(des1), len(des2))
        if denom == 0:
            norm_score = 0
        else:
            norm_score = len(good) / denom

        debug_info[label] = {"good": len(good), "raw": len(matches), "norm": norm_score}

        # chọn best theo norm_score, tie-breaker bằng số good matches
        # bạn có thể ưu tiên raw hoặc norm tuỳ muốn
        if norm_score > best_score or (norm_score == best_score and len(good) > debug_info.get(best_label, {}).get("good", 0)):
            best_score = norm_score
            best_label = label
            best_good = len(good)
            best_kp1 = data.get("kp", None)
            best_matches = good

    # Ngưỡng nhận diện tối thiểu (để tránh trả nhãn khi không đủ bằng chứng)
    MIN_NORM_SCORE = 0.06   # thử bắt đầu 0.06 -> 0.1, điều chỉnh khi test
    MIN_GOOD_MATCHES = 8    # ít nhất 8 good matches

    best_good = debug_info.get(best_label, {}).get("good", 0)
    if best_score < MIN_NORM_SCORE or best_good < MIN_GOOD_MATCHES:
        if debug:
            print(f"Không đủ bằng chứng: best_label={best_label}, norm={best_score:.4f}, good={best_good}")
        return "Không xác định", 0, debug_info, None, None, None, gray  # <-- Đã sửa để trả về 7 giá trị

    if debug:
        print(f"Chọn: {best_label} (norm={best_score:.4f}, good={best_good})")
    return best_label, best_good, debug_info, best_kp1, best_matches, kp2, gray
#def recognize_currency(img, dataset, debug=False):
    """
    Nhận dạng: sử dụng knnMatch + Lowe ratio test.
    Trả về (best_label, best_good_match_count, debug_info)
    """
    # chuẩn hoá ảnh test: gray + resize theo width tương tự mẫu (giữ tỉ lệ)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    target_width = 800
    h, w = gray.shape[:2]
    if w != target_width:
        scale = target_width / float(w)
        gray = cv2.resize(gray, (target_width, int(h * scale)))

    kp2, des2 = orb.detectAndCompute(gray, None)
    if des2 is None or len(des2) == 0:
        return "Không xác định", 0, {}, None, None, None, gray
    # BFMatcher với Hamming cho ORB
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

    best_label = "Không xác định"
    best_score = 0
    debug_info = {}

    for label, data in dataset.items():
        des1 = data.get("des", None)
        if des1 is None or len(des1) == 0:
            continue

        # knn match (k=2) để dùng Lowe ratio test
        try:
            matches = bf.knnMatch(des1, des2, k=2)
        except Exception as e:
            # có thể xảy ra khi descriptors không hợp lệ
            if debug:
                print(f"Error matching {label}: {e}")
            continue

        # Lowe's ratio test
        good = []
        ratio_thresh = 0.75  # bạn có thể điều chỉnh (0.7..0.8)
        for m_n in matches:
            if len(m_n) != 2:
                continue
            m, n = m_n
            if m.distance < ratio_thresh * n.distance:
                good.append(m)

        # Chuẩn hoá score: số good matches chia cho min(len(des1), len(des2))
        denom = min(len(des1), len(des2))
        if denom == 0:
            norm_score = 0
        else:
            norm_score = len(good) / denom

        debug_info[label] = {"good": len(good), "raw": len(matches), "norm": norm_score}

        # chọn best theo norm_score, tie-breaker bằng số good matches
        # bạn có thể ưu tiên raw hoặc norm tuỳ muốn
        if norm_score > best_score or (norm_score == best_score and len(good) > debug_info.get(best_label, {}).get("good", 0)):
            best_score = norm_score
            best_label = label
            best_good = len(good)
            # >>> THÊM 2 DÒNG NÀY <<<
            best_kp1 = data.get("kp", None)
            best_matches = good

    # Ngưỡng nhận diện tối thiểu (để tránh trả nhãn khi không đủ bằng chứng)
    MIN_NORM_SCORE = 0.06   # thử bắt đầu 0.06 -> 0.1, điều chỉnh khi test
    MIN_GOOD_MATCHES = 8    # ít nhất 8 good matches

    # ... (phần còn lại của hàm giữ nguyên)

    best_good = debug_info.get(best_label, {}).get("good", 0)
    if best_score < MIN_NORM_SCORE or best_good < MIN_GOOD_MATCHES:
        if debug:
            print(f"Không đủ bằng chứng: best_label={best_label}, norm={best_score:.4f}, good={best_good}")
        return "Không xác định", 0, debug_info, None, None, None, gray  # <-- Cập nhật để trả về 7 giá trị

# ... (phần còn lại của hàm giữ nguyên)

    if debug:
        print(f"Chọn: {best_label} (norm={best_score:.4f}, good={best_good})")
    return best_label, best_good, debug_info, best_kp1, best_matches, kp2, gray