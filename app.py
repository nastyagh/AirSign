import re
import time
import threading
from datetime import datetime
import cv2
import numpy as np
import torch
from ultralytics import YOLO
from openai import OpenAI
from ui import AirSignUI

# Ограничиваем потоки PyTorch, чтобы не конфликтовать с OpenCV и Bionic на 16 ГБ ОЗУ
torch.set_num_threads(4)

# --- НАСТРОЙКИ ---
MODEL_PATH = "best.pt"
CONF_THRESHOLD = 0.45
HOLD_DURATION = 1.5
GRACE_PERIOD = 0.25
COOLDOWN_DURATION = 3.0

LLM_BASE_URL = "http://localhost:1235/v1"
LLM_API_KEY = "lm-studio"
LLM_MODEL_FALLBACK = "qwen2.5-7b-instruct"

CONTEXTS = {
    1: "Обычный режим",
    2: "На морозе в перчатках",
    3: "За рулем",
    4: "Заняты руки / Доступная среда"
}

GESTURE_INTENT = {
    "palm": "Поздороваться ('Привет!'), привлечь внимание или попросить подождать секунду",
    "fist": "Твердо подтвердить: 'Да, подтверждаю', 'Готов', 'Сделаю'",
    "like": "Одобрить и согласиться: 'Отлично!', 'Супер', 'Договорились'",
    "ok": "Сообщить, что всё в порядке, принято и под контролем",
    "peace": "Попрощаться ('До связи!'), пожелать удачи или сказать 'Скоро буду'",
    "67": "Обыграть вирусный интернет-мем «6-7» (six-seven) — легкий вайб, суета или оценка обстановки в стиле «чисто на 6-7», БЕЗ скучного «50 на 50»"
}

FALLBACK_DICT = {
    (1, "palm"): "Привет! Я на связи, секунду.",
    (1, "fist"): "Да, подтверждаю, всё сделаю.",
    (1, "like"): "Отлично, полностью согласен!",
    (1, "ok"): "Всё окей, принято.",
    (1, "peace"): "Скоро буду, до связи!",
    (1, "67"): "Да обычный день, вайб чисто на 6-7.",

    (2, "palm"): "Привет! Я на морозе, пишу жестом.",
    (2, "fist"): "Да, подтверждаю, руки в перчатках.",
    (2, "like"): "Супер, договорились! Иду по морозу.",
    (2, "ok"): "Всё ок, я в порядке, хоть и дубак.",
    (2, "peace"): "Уже бегу греться, скоро буду!",
    (2, "67"): "На улице минус, но настроение чисто 6-7!",

    (3, "palm"): "Внимание, я за рулем, отвечу позже.",
    (3, "fist"): "Принято, подтверждаю, еду по маршруту.",
    (3, "like"): "Отлично, договорились, я в пути!",
    (3, "ok"): "Всё хорошо, дорога под контролем.",
    (3, "peace"): "Уже подъезжаю, скоро буду.",
    (3, "67"): "Еду в потоке, обстановка чисто на 6-7!",

    (4, "palm"): "Подожди минуту, у меня заняты руки.",
    (4, "fist"): "Да, сделаю, как только освобожу руки.",
    (4, "like"): "Супер, спасибо! Отправляю без рук.",
    (4, "ok"): "Всё под контролем, просто руки заняты.",
    (4, "peace"): "Освобожусь — напишу, до связи!",
    (4, "67"): "Руки заняты, суета, но вайб на 6-7!"
}

SYSTEM_PROMPT = (
    "Ты — умная клавиатура жестового ввода в мессенджере AirSign. "
    "Пользователь НЕ общается с тобой — он использует тебя, чтобы напечатать и отправить короткое сообщение другу.\n"
    "ПРАВИЛА:\n"
    "1. Выдай ОДНУ естественную фразу ОТ ПЕРВОГО ЛИЦА (от имени самого пользователя) на русском языке, строго до 90 символов.\n"
    "2. ЗАПРЕЩЕНО отвечать как ассистент, задавать вопросы, здороваться с пользователем, ставить кавычки или смайлики.\n"
    "3. Обязательно вплетай физический контекст пользователя (мороз/перчатки, за рулем, заняты руки).\n"
    "4. Для жеста с мемом «6-7» используй именно цифры «6-7» как сленговую оценку вайба или ситуации (никогда не пиши «50 на 50»).\n\n"
    "Примеры правильного вывода:\n"
    "- Ситуация: За рулем | Смысл: Твердо подтвердить -> Принято, подтверждаю, еду по маршруту.\n"
    "- Ситуация: На морозе в перчатках | Смысл: Мем 6-7 -> На улице дубак, но вайб чисто на 6-7.\n"
    "- Ситуация: Заняты руки | Смысл: Попрощаться -> Руки заняты, освобожусь — напишу, до связи!"
)

client = OpenAI(base_url=LLM_BASE_URL, api_key=LLM_API_KEY, timeout=30.0)
model = YOLO(MODEL_PATH)
ui = AirSignUI()

current_context = 1
chat_history = [("Покажите жест для ввода сообщения...", datetime.now().strftime("%H:%M"), False)]
is_generating = False

def get_active_model_id():
    try:
        models = client.models.list()
        if models.data:
            return models.data[0].id
    except Exception:
        pass
    return LLM_MODEL_FALLBACK

def fetch_llm_message(ctx_id, gesture):
    global is_generating
    is_generating = True

    ctx_name = CONTEXTS[ctx_id]
    intent = GESTURE_INTENT.get(gesture, gesture)
    user_prompt = f"Ситуация: {ctx_name} | Смысл: {intent} ->"

    try:
        active_model = get_active_model_id()
        response = client.chat.completions.create(
            model=active_model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.6,
            max_tokens=50
        )
        raw_text = response.choices[0].message.content or ""
        clean_text = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()
        clean_text = clean_text.split("\n")[0].strip('"\'«»- ')
        final_msg = clean_text[:95] if clean_text else FALLBACK_DICT.get((ctx_id, gesture), "Сообщение отправлено.")
    except Exception:
        final_msg = FALLBACK_DICT.get((ctx_id, gesture), f"[{ctx_name}] {intent}")
    finally:
        chat_history.append((final_msg, datetime.now().strftime("%H:%M"), False))
        if len(chat_history) > 5:
            chat_history.pop(0)
        is_generating = False

def on_mouse_click(event, x, y, flags, param):
    global current_context
    if event == cv2.EVENT_LBUTTONDOWN:
        clicked_mode = ui.handle_click(x, y)
        if clicked_mode is not None:
            current_context = clicked_mode

def main():
    global current_context

        # Прогрев YOLO на пустом кадре до запуска камеры и окна
    model(np.zeros((416, 416, 3), dtype=np.uint8), imgsz=416, verbose=False)

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    if not cap.isOpened():
        print("[ОШИБКА] Не удалось открыть веб-камеру.")
        return

    win_name = "AirSign Prototype"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win_name, 450, 800)
    cv2.setMouseCallback(win_name, on_mouse_click)

    held_gesture = None
    hold_start_time = 0.0
    last_seen_time = 0.0
    cooldown_until = 0.0

    print("AirSign запущен. Клавиши 1-4 или клик мышью: смена режима, C: очистить чат, Q: выход.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        now = time.time()

        results = model(frame, imgsz=416, conf=CONF_THRESHOLD, verbose=False)
        detected_gesture = None
        best_conf = 0.0

        for r in results:
            for box in r.boxes:
                conf = float(box.conf[0])
                if conf > best_conf:
                    best_conf = conf
                    cls_id = int(box.cls[0])
                    detected_gesture = model.names[cls_id]
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    # Аккуратная тонкая рамка вокруг руки
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (160, 230, 0), 2)
                    cv2.putText(frame, f"{detected_gesture} {conf:.2f}", (x1, max(95, y1 - 8)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (160, 230, 0), 2)

        status_text = "Готов к вводу"
        hold_progress = 0.0
        hold_label = ""

        if now < cooldown_until:
            rem = cooldown_until - now
            status_text = f"Отправлено ({rem:.1f}с)"
            held_gesture = None
        elif is_generating:
            status_text = "Qwen2.5 формирует текст..."
            held_gesture = None
        else:
            if detected_gesture is not None:
                last_seen_time = now
                if detected_gesture == held_gesture:
                    elapsed = now - hold_start_time
                else:
                    held_gesture = detected_gesture
                    hold_start_time = now
                    elapsed = 0.0
            else:
                if held_gesture is not None and (now - last_seen_time) <= GRACE_PERIOD:
                    elapsed = now - hold_start_time
                else:
                    held_gesture = None
                    elapsed = 0.0

            if held_gesture is not None:
                hold_progress = min(elapsed / HOLD_DURATION, 1.0)
                hold_label = f"Жест: {held_gesture.upper()}"
                status_text = "Удерживайте жест..."

                if elapsed >= HOLD_DURATION:
                    cooldown_until = now + COOLDOWN_DURATION
                    gesture_to_send = held_gesture
                    held_gesture = None
                    hold_progress = 0.0
                    threading.Thread(
                        target=fetch_llm_message,
                        args=(current_context, gesture_to_send),
                        daemon=True
                    ).start()

        frame = ui.render(
            frame=frame,
            ctx_id=current_context,
            history=chat_history,
            status_text=status_text,
            hold_progress=hold_progress,
            hold_label=hold_label,
            is_generating=is_generating
        )
        cv2.imshow(win_name, frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), ord('Q'), 27):
            break
        elif key in (ord('1'), ord('2'), ord('3'), ord('4')):
            current_context = int(chr(key))
        elif key in (ord('c'), ord('C')):
            chat_history.clear()

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
