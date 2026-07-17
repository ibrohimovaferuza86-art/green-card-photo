"""
Green Card (AQSh doimiy yashash) foto talablariga moslab
JPEG rasmni avtomatik tekshiruvchi va tayyorlovchi modul.

MediaPipe FaceMesh (478 nuqtali yuz xaritasi) yordamida aniq
iyak va peshona pozitsiyasini aniqlaydi - bu Haar Cascade'ga
qaraganda ancha aniqroq natija beradi.
"""

import cv2
import numpy as np
import mediapipe as mp
from PIL import Image

mp_face_mesh = mp.solutions.face_mesh

# Chiqish o'lchami: 2x2 dyuym, 600x600 piksel (300 DPI)
OUTPUT_SIZE = 600
# Bosh balandligi maqsadli diapazon (rasmning % i sifatida)
HEAD_MIN_RATIO = 0.50
HEAD_MAX_RATIO = 0.69
HEAD_TARGET_RATIO = 0.60  # o'rtacha, xavfsiz qiymat

# MediaPipe FaceMesh landmark indekslari (478 nuqtali model)
CHIN_IDX = 152           # iyakning eng pastki nuqtasi (aniq)
FOREHEAD_IDX = 10        # peshonaning yuqori chegarasi (soch chizig'iga yaqin taxminan)
LEFT_EYE_IDX = 33
RIGHT_EYE_IDX = 263
LEFT_EYE_TOP_IDX = 159
LEFT_EYE_BOTTOM_IDX = 145
RIGHT_EYE_TOP_IDX = 386
RIGHT_EYE_BOTTOM_IDX = 374

# Peshona nuqtasi (10) haqiqiy soch chizig'idan pastroqda joylashadi,
# shuning uchun to'liq bosh balandligini olish uchun qo'shimcha qo'shamiz.
# Bu koeffitsient turli yuz proporsiyalarida sinovdan o'tgan o'rtacha qiymat.
HAIR_EXTRA_RATIO = 0.20  # forehead-chin masofasining necha foizi soch uchun qo'shiladi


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


def _check_background(image_bgr):
    """Rasmning burchaklarini tekshiradi - oq/och rang bo'lishi kerak."""
    h, w = image_bgr.shape[:2]

    samples = []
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
    mean_color = all_pixels.mean(axis=0)
    std_color = all_pixels.std(axis=0)

    brightness = mean_color.mean()
    color_uniformity = std_color.mean()

    is_bright = brightness > 180
    is_uniform = color_uniformity < 35

    if is_bright and is_uniform:
        return True, "Fon oq/och rangda va bir xil ko'rinadi"
    elif not is_bright:
        return False, f"Fon juda qorong'i yoki rangli ko'rinadi (yorqinlik: {brightness:.0f}/255)"
    else:
        return False, "Fon bir xil emas вЂ” soyalar yoki naqshlar bor bo'lishi mumkin"


def _eye_aspect_ratio(landmarks, w, h, top_idx, bottom_idx, left_idx, right_idx):
    """Ko'zning ochiq/yopiqligini taxminiy baholaydi."""
    def px(idx):
        lm = landmarks[idx]
        return np.array([lm.x * w, lm.y * h])
    vertical = np.linalg.norm(px(top_idx) - px(bottom_idx))
    horizontal = np.linalg.norm(px(left_idx) - px(right_idx))
    if horizontal == 0:
        return 0
    return vertical / horizontal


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
    result.is_blurry = blur_score < 80
    if result.is_blurry:
        result.warnings.append(
            f"Rasm loyqa bo'lishi mumkin (fokus balli: {blur_score:.0f}). "
            "Iloji bo'lsa, aniqroq rasm bilan urinib ko'ring."
        )

    # --- 2. Yuzni aniqlash (MediaPipe FaceMesh - 478 nuqtali aniq model) ---
    with mp_face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
    ) as face_mesh:
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        mp_result = face_mesh.process(rgb)

        if not mp_result.multi_face_landmarks:
            result.errors.append(
                "Rasmda yuz aniqlanmadi. Iltimos, yuz to'liq, aniq va to'g'ridan-to'g'ri "
                "kameraga qarab turgan rasm yuklang."
            )
            return result

        result.face_found = True
        landmarks = mp_result.multi_face_landmarks[0].landmark

        def to_px(idx):
            lm = landmarks[idx]
            return np.array([lm.x * w, lm.y * h])

        chin = to_px(CHIN_IDX)
        forehead = to_px(FOREHEAD_IDX)
        left_eye = to_px(LEFT_EYE_IDX)
        right_eye = to_px(RIGHT_EYE_IDX)

        # Aniq peshona-iyak masofasi + soch uchun qo'shimcha (haqiqiy bosh tepasi)
        forehead_chin_dist = np.linalg.norm(chin - forehead)
        head_top_y = forehead[1] - forehead_chin_dist * HAIR_EXTRA_RATIO
        estimated_head_top = np.array([forehead[0], head_top_y])

        head_height_px = chin[1] - estimated_head_top[1]
        face_center_x = (left_eye[0] + right_eye[0]) / 2

        # Ko'zlar ochiqligini tekshirish (aniq nuqtalar bilan)
        left_ear = _eye_aspect_ratio(landmarks, w, h, LEFT_EYE_TOP_IDX, LEFT_EYE_BOTTOM_IDX, LEFT_EYE_IDX, 133)
        right_ear = _eye_aspect_ratio(landmarks, w, h, RIGHT_EYE_TOP_IDX, RIGHT_EYE_BOTTOM_IDX, 362, RIGHT_EYE_IDX)
        result.eyes_open = (left_ear > 0.15) and (right_ear > 0.15)
        if not result.eyes_open:
            result.warnings.append(
                "Ko'zlar yopiq yoki qisilgan bo'lishi mumkin. Ikkala ko'z ochiq ekanligini tekshiring."
            )

    # --- 3. Fon tekshiruvi ---
    bg_ok, bg_note = _check_background(image_bgr)
    result.background_ok = bg_ok
    result.background_note = bg_note
    if not bg_ok:
        result.warnings.append(f"Fon: {bg_note}")

    # --- 4. Qayta o'lchamlash / kesish ---
    target_head_px = OUTPUT_SIZE * HEAD_TARGET_RATIO
    scale = target_head_px / head_height_px

    new_w, new_h = int(w * scale), int(h * scale)
    resized = cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)

    chin_scaled = chin * scale
    face_center_x_scaled = face_center_x * scale

    # AQSh talabiga ko'ra, iyak rasmning pastidan taxminan 10% masofada bo'lishi tavsiya etiladi
    chin_from_bottom_ratio = 0.10
    desired_chin_y = OUTPUT_SIZE * (1 - chin_from_bottom_ratio)

    crop_top = int(chin_scaled[1] - desired_chin_y)
    crop_left = int(face_center_x_scaled - OUTPUT_SIZE / 2)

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

    result.warnings.append(
        "Diqqat: dastur ko'zoynak, bosh kiyim va quloqchinni avtomatik aniqlay olmaydi. "
        "Iltimos, ushbu talablarni qo'lda tekshiring."
    )

    return result

