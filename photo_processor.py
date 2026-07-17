"""
Green Card (AQSh doimiy yashash) foto talablariga moslab
JPEG rasmni avtomatik tekshiruvchi va tayyorlovchi modul.

Talablar (USCIS/travel.state.gov):
- Rangli, fokusda (loyqa emas)
- Bosh o'lchami: umumiy balandlikning 50%-69% (iyakdan boshning tepasigacha)
- Oq/och rangli fon
- To'g'ridan-to'g'ri kameraga qarab, neytral ifoda, ikkala ko'z ochiq
- Ko'zoynaksiz, bosh kiyimsiz (diniy istisnodan tashqari), quloqchinsiz
"""

import cv2
import numpy as np
from PIL import Image
import io
import os

# Chiqish o'lchami: 2x2 dyuym, 600x600 piksel (300 DPI)
OUTPUT_SIZE = 600
# Bosh balandligi maqsadli diapazon (rasmning % i sifatida)
HEAD_MIN_RATIO = 0.50
HEAD_MAX_RATIO = 0.69
HEAD_TARGET_RATIO = 0.60  # o'rtacha, xavfsiz qiymat

# OpenCV bilan birga keladigan tayyor Haar Cascade modellari (internetsiz ishlaydi)
_CASCADE_DIR = cv2.data.haarcascades
_face_cascade = cv2.CascadeClassifier(os.path.join(_CASCADE_DIR, "haarcascade_frontalface_alt2.xml"))
_eye_cascade = cv2.CascadeClassifier(os.path.join(_CASCADE_DIR, "haarcascade_eye.xml"))

# Haar "alt2" model odatda qoshlarning tepasidan iyakkacha bo'lgan hududni belgilaydi.
# Sochni (bosh tepasini) va to'liq iyakni qamrab olish uchun taxminiy koeffitsientlar:
HEAD_TOP_EXTRA_RATIO = 0.22    # aniqlangan quti tepasidan yuqoriga (soch uchun)
CHIN_EXTRA_RATIO = 0.08        # aniqlangan quti pastidan pastga (to'liq iyak uchun)


class PhotoCheckResult:
    def __init__(self):
        self.face_found = False
        self.is_blurry = None
        self.blur_score = None
        self.background_ok = None
        self.background_note = ""
        self.head_ratio = None
        self.head_ratio_ok = None
        self.eyes_open = None
        self.warnings = []
        self.errors = []


def _laplacian_variance(gray_img):
    """Fokus/aniqlik darajasini o'lchaydi. Past qiymat = loyqa rasm."""
    return cv2.Laplacian(gray_img, cv2.CV_64F).var()


def _check_background(image_bgr, face_box):
    """Rasmning burchaklari va yuz atrofidagi fonni tekshiradi.
    Oq/och rang bo'lishi kerak (parcha to'q, xilma-xil bo'lmasligi kerak)."""
    h, w = image_bgr.shape[:2]
    x, y, fw, fh = face_box

    samples = []
    margin = 15
    corners = [
        image_bgr[0:60, 0:60],
        image_bgr[0:60, w - 60:w],
        image_bgr[h - 60:h, 0:60],
        image_bgr[h - 60:h, w - 60:w],
    ]
    for c in corners:
        if c.size > 0:
            samples.append(c.reshape(-1, 3))

    if not samples:
        return False, "Fonni tahlil qilib bo'lmadi"

    all_pixels = np.vstack(samples).astype(np.float32)
    mean_color = all_pixels.mean(axis=0)  # BGR
    std_color = all_pixels.std(axis=0)

    brightness = mean_color.mean()
    color_uniformity = std_color.mean()

    is_bright = brightness > 180  # och/oq rang uchun chegarasi
    is_uniform = color_uniformity < 35  # fon bir xil rangda bo'lishi kerak

    if is_bright and is_uniform:
        return True, "Fon oq/och rangda va bir xil ko'rinadi"
    elif not is_bright:
        return False, f"Fon juda qorong'i yoki rangli ko'rinadi (yorqinlik: {brightness:.0f}/255)"
    else:
        return False, "Fon bir xil emas — soyalar yoki naqshlar bor bo'lishi mumkin"


def analyze_and_process(input_path, output_path):
    """
    Rasmni tahlil qiladi, Green Card standartiga moslab qayta ishlaydi
    va natijani saqlaydi. PhotoCheckResult qaytaradi.
    """
    result = PhotoCheckResult()

    image_bgr = cv2.imread(input_path)
    if image_bgr is None:
        result.errors.append("Rasmni ochib bo'lmadi. Fayl formatini tekshiring (JPEG bo'lishi kerak).")
        return result

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    h, w = image_bgr.shape[:2]

    # --- 1. Fokus (blur) tekshiruvi ---
    blur_score = _laplacian_variance(gray)
    result.blur_score = round(blur_score, 1)
    result.is_blurry = blur_score < 80  # tajribaviy chegara
    if result.is_blurry:
        result.warnings.append(
            f"Rasm loyqa bo'lishi mumkin (fokus balli: {blur_score:.0f}). "
            "Iloji bo'lsa, aniqroq rasm bilan urinib ko'ring."
        )

    # --- 2. Yuzni aniqlash (OpenCV Haar Cascade) ---
    faces = _face_cascade.detectMultiScale(
        gray, scaleFactor=1.08, minNeighbors=6, minSize=(int(w * 0.15), int(h * 0.15))
    )

    if len(faces) == 0:
        result.errors.append(
            "Rasmda yuz aniqlanmadi. Iltimos, yuz to'liq, aniq va to'g'ridan-to'g'ri "
            "kameraga qarab turgan rasm yuklang."
        )
        return result

    if len(faces) > 1:
        result.warnings.append(
            f"Rasmda {len(faces)} ta yuz aniqlandi. Faqat bitta odam bo'lishi kerak — "
            "eng kattasi tanlandi."
        )

    # Eng katta (ehtimol asosiy) yuzni tanlaymiz
    fx, fy, fw_box, fh_box = max(faces, key=lambda f: f[2] * f[3])
    result.face_found = True

    # Ko'zlarni tekshirish (ochiq/ko'rinadimi degan taxminiy signal)
    face_roi_gray = gray[fy:fy + fh_box, fx:fx + fw_box]
    eyes = _eye_cascade.detectMultiScale(face_roi_gray, scaleFactor=1.1, minNeighbors=6)
    result.eyes_open = len(eyes) >= 2
    if not result.eyes_open:
        result.warnings.append(
            "Ikkala ko'z aniq aniqlanmadi — ko'zoynak, soch yoki burchak sabab bo'lishi mumkin. "
            "Ikkala ko'z ochiq va to'liq ko'rinishini tekshiring."
        )

    # Haar quti taxminan qoshlardan iyakkacha bo'lgan hududni qamraydi.
    # Soch (bosh tepasi) va to'liq iyakni qo'shish uchun kengaytiramiz:
    estimated_head_top = np.array([fx + fw_box / 2, fy - fh_box * HEAD_TOP_EXTRA_RATIO])
    chin = np.array([fx + fw_box / 2, fy + fh_box + fh_box * CHIN_EXTRA_RATIO])

    head_height_px = chin[1] - estimated_head_top[1]
    face_center_x = fx + fw_box / 2

    # --- 3. Fon tekshiruvi ---
    face_box = (0, 0, w, h)  # soddalashtirilgan, umumiy tahlil uchun
    bg_ok, bg_note = _check_background(image_bgr, face_box)
    result.background_ok = bg_ok
    result.background_note = bg_note
    if not bg_ok:
        result.warnings.append(f"Fon: {bg_note}")

    # --- 4. Qayta o'lchamlash / kesish ---
    # Maqsad: chiqish rasmida bosh balandligi = OUTPUT_SIZE * HEAD_TARGET_RATIO
    target_head_px = OUTPUT_SIZE * HEAD_TARGET_RATIO
    scale = target_head_px / head_height_px

    new_w, new_h = int(w * scale), int(h * scale)
    resized = cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)

    # Yangi koordinatalar
    chin_scaled = chin * scale
    head_top_scaled = estimated_head_top * scale
    face_center_x_scaled = face_center_x * scale

    # AQSh talabiga ko'ra, iyak rasmning pastidan taxminan 8-10% masofada bo'lishi tavsiya etiladi
    chin_from_bottom_ratio = 0.10
    desired_chin_y = OUTPUT_SIZE * (1 - chin_from_bottom_ratio)

    crop_top = int(chin_scaled[1] - desired_chin_y)
    crop_left = int(face_center_x_scaled - OUTPUT_SIZE / 2)

    # Canvasni tayyorlash (agar rasm chegaradan tashqariga chiqsa, oq fon bilan to'ldiriladi)
    canvas = np.full((OUTPUT_SIZE, OUTPUT_SIZE, 3), 255, dtype=np.uint8)

    src_x1 = max(0, crop_left)
    src_y1 = max(0, crop_top)
    src_x2 = min(new_w, crop_left + OUTPUT_SIZE)
    src_y2 = min(new_h, crop_top + OUTPUT_SIZE)

    dst_x1 = src_x1 - crop_left
    dst_y1 = src_y1 - crop_top
    dst_x2 = dst_x1 + (src_x2 - src_x1)
    dst_y2 = dst_y1 + (src_y2 - src_y1)

    if src_x2 > src_x1 and src_y2 > src_y1:
        canvas[dst_y1:dst_y2, dst_x1:dst_x2] = resized[src_y1:src_y2, src_x1:src_x2]

    # --- 5. Yakuniy bosh nisbatini hisoblash ---
    final_head_ratio = target_head_px / OUTPUT_SIZE
    result.head_ratio = round(final_head_ratio * 100, 1)
    result.head_ratio_ok = HEAD_MIN_RATIO <= final_head_ratio <= HEAD_MAX_RATIO

    # --- 6. Saqlash ---
    rgb_canvas = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb_canvas)
    pil_img.save(output_path, "JPEG", quality=95, dpi=(300, 300))

    # --- 7. Qo'shimcha eslatmalar (avtomatik aniqlanmaydigan narsalar) ---
    result.warnings.append(
        "Diqqat: dastur ko'zoynak, bosh kiyim, quloqchin va yuz ifodasini avtomatik "
        "aniqlay olmaydi. Iltimos, ushbu talablarni qo'lda tekshiring."
    )

    return result
