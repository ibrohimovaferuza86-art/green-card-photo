"""
Green Card Foto Tayyorlovchi
==============================
AQSh Green Card (I-485/DS-260) foto talablariga moslab
rasmni avtomatik tekshiradigan va tayyorlaydigan dastur.

Ishga tushirish: python main.py
EXE qilish: pyinstaller --onefile --windowed --name GreenCardFoto main.py
"""

import os
import sys
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk

from photo_processor import analyze_and_process, OUTPUT_SIZE


class GreenCardPhotoApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Green Card Foto Tayyorlovchi")
        self.root.geometry("900x650")
        self.root.resizable(False, False)
        self.root.configure(bg="#f5f5f7")

        self.input_path = None
        self.output_path = None
        self.processed = False

        self._build_ui()

    def _build_ui(self):
        # Sarlavha
        header = tk.Frame(self.root, bg="#1a1a2e", height=70)
        header.pack(fill="x")
        header.pack_propagate(False)
        tk.Label(
            header, text="🇺🇸 Green Card Foto Tayyorlovchi",
            font=("Segoe UI", 18, "bold"), bg="#1a1a2e", fg="white"
        ).pack(pady=18)

        # Asosiy konteyner: chap (rasm), o'ng (natijalar)
        main_frame = tk.Frame(self.root, bg="#f5f5f7")
        main_frame.pack(fill="both", expand=True, padx=20, pady=15)

        # --- Chap panel: rasm ko'rsatish ---
        left_frame = tk.Frame(main_frame, bg="white", relief="solid", bd=1)
        left_frame.pack(side="left", fill="both", expand=True, padx=(0, 10))

        self.image_label = tk.Label(
            left_frame, text="Rasm yuklanmagan\n\n📷",
            bg="white", fg="#999", font=("Segoe UI", 13),
            width=40, height=20
        )
        self.image_label.pack(expand=True)

        # --- O'ng panel: boshqaruv va natijalar ---
        right_frame = tk.Frame(main_frame, bg="#f5f5f7", width=320)
        right_frame.pack(side="right", fill="y")
        right_frame.pack_propagate(False)

        tk.Button(
            right_frame, text="📁 JPEG rasm tanlash", font=("Segoe UI", 11, "bold"),
            bg="#0066cc", fg="white", relief="flat", cursor="hand2",
            command=self.select_image, height=2
        ).pack(fill="x", pady=(0, 10))

        self.process_btn = tk.Button(
            right_frame, text="⚙ Tekshirish va tayyorlash", font=("Segoe UI", 11, "bold"),
            bg="#28a745", fg="white", relief="flat", cursor="hand2",
            command=self.process_image, height=2, state="disabled"
        )
        self.process_btn.pack(fill="x", pady=(0, 10))

        self.save_btn = tk.Button(
            right_frame, text="💾 Natijani saqlash", font=("Segoe UI", 11, "bold"),
            bg="#6c757d", fg="white", relief="flat", cursor="hand2",
            command=self.save_result, height=2, state="disabled"
        )
        self.save_btn.pack(fill="x", pady=(0, 15))

        tk.Label(
            right_frame, text="Natijalar:", font=("Segoe UI", 12, "bold"),
            bg="#f5f5f7", anchor="w"
        ).pack(fill="x")

        self.result_text = tk.Text(
            right_frame, font=("Segoe UI", 10), wrap="word",
            bg="white", relief="solid", bd=1, height=20, padx=8, pady=8
        )
        self.result_text.pack(fill="both", expand=True)
        self.result_text.insert("1.0", "Rasm tanlab, 'Tekshirish va tayyorlash' tugmasini bosing.")
        self.result_text.config(state="disabled")

    def select_image(self):
        path = filedialog.askopenfilename(
            title="JPEG rasm tanlang",
            filetypes=[("JPEG rasmlar", "*.jpg *.jpeg *.JPG *.JPEG")]
        )
        if not path:
            return
        self.input_path = path
        self._show_preview(path)
        self.process_btn.config(state="normal")
        self.save_btn.config(state="disabled")
        self.processed = False

    def _show_preview(self, path, is_result=False):
        img = Image.open(path)
        img.thumbnail((380, 480))
        photo = ImageTk.PhotoImage(img)
        self.image_label.config(image=photo, text="")
        self.image_label.image = photo  # reference saqlash

    def _set_result_text(self, text):
        self.result_text.config(state="normal")
        self.result_text.delete("1.0", "end")
        self.result_text.insert("1.0", text)
        self.result_text.config(state="disabled")

    def process_image(self):
        if not self.input_path:
            return

        self._set_result_text("Tahlil qilinmoqda, kuting...")
        self.root.update()

        tmp_output = os.path.join(
            os.path.dirname(self.input_path), "_greencard_photo_tmp.jpg"
        )

        result = analyze_and_process(self.input_path, tmp_output)

        if result.errors:
            self._set_result_text("❌ XATOLIK:\n\n" + "\n".join(result.errors))
            messagebox.showerror("Xatolik", "\n".join(result.errors))
            return

        self.output_path = tmp_output
        self.processed = True
        self._show_preview(tmp_output)

        # Natijalarni matn shaklida tuzish
        lines = []
        lines.append("✅ Rasm qayta ishlandi\n")
        lines.append(f"Chiqish o'lchami: {OUTPUT_SIZE}x{OUTPUT_SIZE} px (2x2 dyuym, 300 DPI)\n")

        lines.append("— TEKSHIRUV NATIJALARI —\n")

        head_status = "✅ Yaxshi" if result.head_ratio_ok else "⚠ Tekshiring"
        lines.append(f"Bosh o'lchami: {result.head_ratio}%  ({head_status})")
        lines.append("   (talab: 50%-69% oralig'ida)\n")

        blur_status = "⚠ Loyqa bo'lishi mumkin" if result.is_blurry else "✅ Fokusda"
        lines.append(f"Aniqlik (fokus): {blur_status}\n")

        bg_status = "✅ Yaxshi" if result.background_ok else "⚠ Tekshiring"
        lines.append(f"Fon: {bg_status}")
        lines.append(f"   {result.background_note}\n")

        if result.warnings:
            lines.append("— OGOHLANTIRISHLAR —")
            for w in result.warnings:
                lines.append(f"• {w}")
            lines.append("")

        lines.append("— QO'LDA TEKSHIRING —")
        lines.append("• Ko'zoynak taqilmaganligini")
        lines.append("• Bosh kiyim/shlyapa yo'qligini")
        lines.append("• Quloqchin/simsiz qurilma yo'qligini")
        lines.append("• Yuz ifodasi neytral, ikkala ko'z ochiqligini")
        lines.append("• Rasm so'nggi 6 oy ichida olinganligini")

        self._set_result_text("\n".join(lines))
        self.save_btn.config(state="normal")

    def save_result(self):
        if not self.processed or not self.output_path:
            return

        save_path = filedialog.asksaveasfilename(
            title="Saqlash",
            defaultextension=".jpg",
            filetypes=[("JPEG rasm", "*.jpg")],
            initialfile="greencard_photo.jpg"
        )
        if not save_path:
            return

        img = Image.open(self.output_path)
        img.save(save_path, "JPEG", quality=95, dpi=(300, 300))
        messagebox.showinfo("Saqlandi", f"Rasm muvaffaqiyatli saqlandi:\n{save_path}")


def resource_path(relative_path):
    """PyInstaller bilan ishlaganda fayl yo'lini to'g'ri topish uchun."""
    try:
        base_path = sys._MEIPASS
    except AttributeError:
        base_path = os.path.abspath(".")
    return os.path.join(base_path, relative_path)


if __name__ == "__main__":
    root = tk.Tk()
    app = GreenCardPhotoApp(root)
    root.mainloop()
