"""Створення шаблонів.
  З живої гри:   python capture.py <ім'я>
  З відео:       python capture.py <ім'я> <файл.mp4> <секунда>
Виділи кнопку мишею, ENTER - зберегти, C - скасувати."""
import sys
import cv2
from bot import grab_window, load_config

name = sys.argv[1] if len(sys.argv) > 1 else None
if not name:
    sys.exit(__doc__)
if len(sys.argv) >= 4:
    cap = cv2.VideoCapture(sys.argv[2])
    cap.set(cv2.CAP_PROP_POS_MSEC, float(sys.argv[3]) * 1000)
    ok, img = cap.read()
    if not ok:
        sys.exit("Не вдалося прочитати кадр")
else:
    img, _ = grab_window(load_config()["window_title"])
x, y, w, h = cv2.selectROI("Виділи кнопку", img)
cv2.destroyAllWindows()
if w and h:
    cv2.imwrite(f"templates/{name}.png", img[y:y + h, x:x + w])
    print(f"Збережено templates/{name}.png")
