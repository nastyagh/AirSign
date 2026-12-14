import textwrap
from datetime import datetime
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# ==========================================
# НАСТРОЙКИ ДИЗАЙНА (ПРАВИТЬ ЗДЕСЬ)
# ==========================================
UI_THEME = {
    "accent": (0, 230, 160),         # Основной неоново-мятный акцент (RGB)
    "accent_dim": (0, 110, 80),      # Приглушенный акцент
    "bg_dark": (18, 20, 24, 210),    # Полупрозрачный темный фон плашек (RGBA)
    "bubble_out": (28, 115, 92, 235),# Цвет пузыря исходящего сообщения (RGBA)
    "bubble_gen": (45, 50, 60, 220), # Цвет пузыря во время генерации (RGBA)
    "text_main": (255, 255, 255),    # Основной белый текст
    "text_muted": (170, 180, 190),   # Серый вспомогательный текст
    "font_path": "arial.ttf",        # Шрифт (можно заменить на segoeui.ttf)
    "font_msg_size": 19,
    "font_ui_size": 15,
    "font_hud_size": 18,
}

MODE_LABELS = {
    1: "1: Обычный",
    2: "2: Мороз",
    3: "3: За рулем",
    4: "4: Руки заняты"
}

class AirSignUI:
    def __init__(self):
        try:
            self.font_msg = ImageFont.truetype(UI_THEME["font_path"], UI_THEME["font_msg_size"])
            self.font_ui = ImageFont.truetype(UI_THEME["font_path"], UI_THEME["font_ui_size"])
            self.font_hud = ImageFont.truetype(UI_THEME["font_path"], UI_THEME["font_hud_size"])
        except IOError:
            self.font_msg = ImageFont.load_default()
            self.font_ui = ImageFont.load_default()
            self.font_hud = ImageFont.load_default()

        # Зоны клика мышкой для переключения режимов [(x1, y1, x2, y2, mode_id), ...]
        self.mode_buttons = []

    def handle_click(self, x, y):
        """Возвращает ID режима (1-4), если кликнули по кнопке сверху, иначе None."""
        for x1, y1, x2, y2, mode_id in self.mode_buttons:
            if x1 <= x <= x2 and y1 <= y <= y2:
                return mode_id
        return None

    def render(self, frame, ctx_id, history, status_text, hold_progress=0.0, hold_label="", is_generating=False):
        h, w, _ = frame.shape
        base_rgba = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).convert("RGBA")
        overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)

        # 1. Верхняя панель с пилюлями режимов
        draw.rectangle([(0, 0), (w, 76)], fill=UI_THEME["bg_dark"])
        draw.text((14, 8), f"AirSign P2P  •  {status_text}", font=self.font_ui, fill=UI_THEME["accent"])

        self.mode_buttons.clear()
        btn_y1, btn_y2 = 34, 64
        gap = 6
        btn_w = (w - 28 - gap * 3) // 4

        for i in range(1, 5):
            bx1 = 14 + (i - 1) * (btn_w + gap)
            bx2 = bx1 + btn_w
            self.mode_buttons.append((bx1, btn_y1, bx2, btn_y2, i))

            is_active = (i == ctx_id)
            fill_col = UI_THEME["accent"] if is_active else (40, 44, 52, 220)
            txt_col = (15, 20, 25) if is_active else UI_THEME["text_muted"]

            draw.rounded_rectangle([(bx1, btn_y1), (bx2, btn_y2)], radius=8, fill=fill_col)
            label = MODE_LABELS[i]
            bbox = draw.textbbox((0, 0), label, font=self.font_ui)
            tw = bbox[2] - bbox[0]
            draw.text((bx1 + (btn_w - tw) // 2, btn_y1 + 6), label, font=self.font_ui, fill=txt_col)

        # 2. Круговой индикатор удержания (HUD) в верхней части кадра
        if hold_progress > 0.0:
            cx, cy = w // 2, 145
            radius = 38
            # Подложка кольца
            draw.ellipse([(cx - radius - 8, cy - radius - 8), (cx + radius + 8, cy + radius + 8)],
                         fill=(18, 20, 24, 180))
            draw.arc([(cx - radius, cy - radius), (cx + radius, cy + radius)],
                     start=0, end=360, fill=(70, 75, 85, 200), width=6)
            # Активная дуга прогресса
            end_angle = -90 + int(360 * hold_progress)
            draw.arc([(cx - radius, cy - radius), (cx + radius, cy + radius)],
                     start=-90, end=end_angle, fill=UI_THEME["accent"], width=6)

            pct_text = f"{int(hold_progress * 100)}%"
            pbbox = draw.textbbox((0, 0), pct_text, font=self.font_hud)
            pw = pbbox[2] - pbbox[0]
            draw.text((cx - pw // 2, cy - 11), pct_text, font=self.font_hud, fill=UI_THEME["text_main"])

            if hold_label:
                lbbox = draw.textbbox((0, 0), hold_label, font=self.font_ui)
                lw = lbbox[2] - lbbox[0]
                draw.rounded_rectangle([(cx - lw // 2 - 10, cy + radius + 12),
                                        (cx + lw // 2 + 10, cy + radius + 36)],
                                       radius=8, fill=UI_THEME["bg_dark"])
                draw.text((cx - lw // 2, cy + radius + 15), hold_label, font=self.font_ui, fill=UI_THEME["accent"])

        # 3. Нижняя зона чата (пузыри исходящих сообщений)
        visible_msgs = history[-2:]  # Показываем 2 последних сообщения
        cur_y = h - 16

        if is_generating:
            visible_msgs = visible_msgs + [("Печатаю сообщение...", datetime.now().strftime("%H:%M"), True)]

        for msg_text, msg_time, pending in reversed(visible_msgs):
            wrapped = textwrap.wrap(msg_text, width=32)[:3]
            line_h = 24
            bubble_h = 24 + len(wrapped) * line_h
            bubble_w = w - 48
            bx1 = w - 16 - bubble_w
            by1 = cur_y - bubble_h
            bx2 = w - 16
            by2 = cur_y

            b_color = UI_THEME["bubble_gen"] if pending else UI_THEME["bubble_out"]
            draw.rounded_rectangle([(bx1, by1), (bx2, by2)], radius=14, fill=b_color)

            for idx, line in enumerate(wrapped):
                draw.text((bx1 + 14, by1 + 10 + idx * line_h), line, font=self.font_msg, fill=UI_THEME["text_main"])

            # Время и галочки доставки в правом нижнем углу пузыря
            meta = "..." if pending else f"{msg_time} ✓✓"
            mbbox = draw.textbbox((0, 0), meta, font=self.font_ui)
            mw = mbbox[2] - mbbox[0]
            draw.text((bx2 - mw - 12, by2 - 20), meta, font=self.font_ui, fill=UI_THEME["text_muted"])

            cur_y = by1 - 10

        combined = Image.alpha_composite(base_rgba, overlay).convert("RGB")
        return cv2.cvtColor(np.array(combined), cv2.COLOR_RGB2BGR)
