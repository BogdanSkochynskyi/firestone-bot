"""Firestone: бот збору нагород і запуску таймерів.

Кожне завдання: головний екран -> фіксований шлях -> дії -> назад на головний екран.
Бот клікає ЛИШЕ по шаблонах з templates/. Зелені кнопки = можна натискати,
сірі (таймер іде) шаблонам не відповідають і ігноруються.
"""
import _thread
import ctypes
import os
import sys
import threading
import time

import cv2
import mss
import numpy as np
import pyautogui
import pygetwindow as gw
import yaml

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # консоль Windows (cp1252)
except Exception:
    pass

pyautogui.FAILSAFE = True  # курсор у лівий верхній кут екрана = аварійна зупинка
HERE = os.path.dirname(os.path.abspath(__file__))
_cache = {}
_missing = set()
_fail_memory = {}
_view = "base"        # поточне положення карти (крок pan)
_try_result = None    # чим закінчився останній try_each
STATS = {"pass": {}, "total": {}}  # підпис -> кількість (за прохід / за весь час)
START = time.time()  # try_each: {мітка: {точка: до_якого_часу_пропускати}}
DEBUG = "--debug" in sys.argv  # зберігати кожен знімок екрана в debug/
_dbg_n = [0]


def _dbg(shot):
    os.makedirs(os.path.join(HERE, "debug"), exist_ok=True)
    _dbg_n[0] += 1
    cv2.imwrite(os.path.join(HERE, "debug", "%03d.png" % _dbg_n[0]), shot)
CFG = {}


def log(*a):
    line = " ".join(str(x) for x in (time.strftime("%Y-%m-%d %H:%M:%S"),) + a)
    print(line, flush=True)
    with open(os.path.join(HERE, "bot.log"), "a", encoding="utf-8") as f:
        f.write(line + "\n")


def stat(key, n=1):
    """Порахувати дію. key - назва шаблону (підпис береться з config.yaml: stats) або готовий підпис."""
    if not n:
        return
    label = CFG.get("stats", {}).get(key, key if key[:1].isupper() else None)
    if label is None:
        return
    for part in ("pass", "total"):
        STATS[part][label] = STATS[part].get(label, 0) + n


def fmt_stats(d):
    if not d:
        return "        (нічого)"
    order = list(CFG.get("stats", {}).values())
    keys = sorted(d, key=lambda k: (order.index(k) if k in order else 999, k))
    return "\n".join("        %-34s %d" % (k, d[k]) for k in keys)


def fmt_dur(sec):
    sec = int(sec)
    h, m, s = sec // 3600, sec % 3600 // 60, sec % 60
    return ("%dг %02dхв" % (h, m)) if h else ("%dхв %02dс" % (m, s))


def report_pass(n, started):
    log("=== Прохід #%d за %s ===\n%s" % (n, fmt_dur(time.time() - started), fmt_stats(STATS["pass"])))
    log("=== Всього за %s роботи ===\n%s" % (fmt_dur(time.time() - START), fmt_stats(STATS["total"])))
    STATS["pass"] = {}


def load_config():
    with open(os.path.join(HERE, "config.yaml"), encoding="utf-8") as f:
        return yaml.safe_load(f)


# ---------- екран ----------

def find_window(title):
    # лише точна назва: інакше підхоплюється, напр., термінал з "firestone" у заголовку
    wins = [w for w in gw.getWindowsWithTitle(title) if w.title.strip() == title and w.width > 200]
    if not wins:
        raise RuntimeError(f"Вікно '{title}' не знайдено")
    return wins[0]


def grab_window(title):
    w = find_window(title)
    if w.isMinimized:
        w.restore()
    try:
        w.activate()
    except Exception:
        pass
    size = CFG.get("window_size")
    if size and (w.width, w.height) != tuple(size):
        # шаблони й еталон карти зняті при цьому розмірі: інша ширина = інший масштаб гри
        log("    вікно гри %dx%d -> повертаю розмір %dx%d" % (w.width, w.height, size[0], size[1]))
        w.resizeTo(size[0], size[1])
        time.sleep(1.5)
        w = find_window(title)
    time.sleep(0.2)
    region = {"left": w.left, "top": w.top, "width": w.width, "height": w.height}
    with mss.MSS() if hasattr(mss, "MSS") else mss.mss() as s:
        shot = np.array(s.grab(region))
    if DEBUG:
        _dbg(shot)
    return cv2.cvtColor(shot, cv2.COLOR_BGRA2BGR), region


def grab():
    return grab_window(CFG["window_title"])


# ---------- шаблони ----------

def template(name):
    """(зображення, маска|None). PNG з альфа-каналом = порівнювати лише непрозору частину."""
    if name not in _cache:
        path = os.path.join(HERE, "templates", name + ".png")
        img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if img is None:
            raise FileNotFoundError(path)
        if img.shape[2] == 4:
            _cache[name] = (img[:, :, :3].copy(), img[:, :, 3].copy())
        else:
            _cache[name] = (img, None)
    return _cache[name]


def match(img, name):
    """Карта схожості шаблону по всьому зображенню."""
    tpl, mask = template(name)
    res = cv2.matchTemplate(img, tpl, cv2.TM_CCOEFF_NORMED, mask=mask)
    return np.nan_to_num(res, nan=0, posinf=0, neginf=0), tpl.shape[:2]


def threshold(name):
    return CFG.get("thresholds", {}).get(name, CFG["threshold"])


def locate(name, img=None, region=None, limit=20, area=None):
    """Центри всіх збігів (екранні координати) у порядку читання: зверху вниз, зліва направо."""
    if not os.path.exists(os.path.join(HERE, "templates", name + ".png")):
        if name not in _missing:
            _missing.add(name)
            log("    [!] немає шаблону templates/%s.png - крок пропускається" % name)
        return []
    if img is None:
        img, region = grab()
    res, (h, w) = match(img, name)
    ys, xs = np.where(res >= threshold(name))
    pts = []
    for _, x, y in sorted(zip(res[ys, xs], xs, ys), reverse=True):
        if all(abs(x - px) > w // 2 or abs(y - py) > h // 2 for px, py in pts):
            pts.append((int(x), int(y)))
        if len(pts) >= 20:
            break
    pts.sort(key=lambda p: (p[1] // max(h, 1), p[0]))  # порядок читання
    if area:  # [x0, y0, x1, y1] - частки вікна, де шукати
        W, H = img.shape[1], img.shape[0]
        pts = [(x, y) for x, y in pts
               if area[0] <= (x + w / 2) / W <= area[2] and area[1] <= (y + h / 2) / H <= area[3]]
    return [(region["left"] + x + w // 2, region["top"] + y + h // 2) for x, y in pts[:limit]]


def visible(name):
    return bool(locate(name, limit=1))


def click_at(pt):
    # Гра ігнорує "миттєвий" клік: спершу навести курсор, потім натиснути з утриманням.
    pyautogui.moveTo(pt[0], pt[1], duration=0.15)
    time.sleep(0.1)
    pyautogui.mouseDown()
    time.sleep(0.08)
    pyautogui.mouseUp()
    time.sleep(CFG["click_delay"])


def click(name, area=None):
    pts = locate(name, limit=1, area=area)
    if not pts and name in CFG.get("fallbacks", {}):
        # напр. напис "Місто" на новому фоні не впізнається - клікаємо відносно "Мапа"
        anchor, dx, dy = CFG["fallbacks"][name]
        pts = [(x + dx, y + dy) for x, y in locate(anchor, limit=1, area=area)]
    if pts:
        click_at(pts[0])
        return True
    return False


def wait_for(name, timeout):
    end = time.time() + timeout
    while time.time() < end:
        if visible(name):
            return True
        time.sleep(0.4)
    return False


def close_one():
    for name in CFG["close_buttons"]:
        if click(name):
            return True
    return False


def at_home(img=None, region=None):
    """Головний екран = видно всі home_markers (написи "Місто", "Мапа") і жодного хрестика."""
    if img is None:
        img, region = grab()
    # досить одного напису: на різних фонах (зима, осінь...) то один, то інший ледь недотягує
    # до порогу. Хибно спрацювати не може: в інших вікнах завжди є хрестик.
    markers = any(locate(n, img, region, limit=1) for n in CFG["home_markers"])
    xs = [p for n in CFG["close_buttons"] for p in locate(n, img, region, limit=1)]
    return markers and not xs, xs


def ensure_home(tries=8):
    """Закриває вікна хрестиками, поки не опиниться на головному екрані.
    Esc НЕ тиснемо: на головному екрані він відкриває "Зберегти та вийти"."""
    for _ in range(tries):
        home, xs = at_home()
        if home:
            return True
        if xs:
            click_at(xs[0])
        else:
            time.sleep(1)  # екран ще вантажиться / анімація
    img, region = grab()
    if at_home(img, region)[0]:
        return True
    # діагностика: що саме не впізналось (напр. новий фон головного екрана)
    scores = ", ".join("%s %.2f/%.2f" % (n, float(match(img, n)[0].max()), threshold(n))
                       for n in CFG["home_markers"] + CFG["close_buttons"])
    log("    головний екран не впізнано:", scores)
    save_fail("home", "home")
    return False


# ---------- кроки ----------

def has_badge(pt, offset, tol=15):
    """Червоний значок-дзвіночок у точці pt+offset (біля назви будівлі / на картці)."""
    want = (pt[0] + offset[0], pt[1] + offset[1])
    return any(abs(x - want[0]) <= tol and abs(y - want[1]) <= tol for x, y in locate("badge"))


def step_click(step):
    name = step["click"]
    if step.get("badge"):  # заходити лише якщо біля цілі є значок "є що забрати"
        if not (visible(name) or (step.get("retry") and wait_for(name, step["retry"]))):
            raise StepFailed(name)
        pt = locate(name, limit=1)
        if pt and not has_badge(pt[0], step["badge"]):
            log("   ", name, "- немає значка, пропускаю")
            raise TaskSkip()
    ok = click(name) or (step.get("retry") and wait_for(name, step["retry"]) and click(name))
    # verify: гра може "проковтнути" клік під час анімації - якщо кнопка досі на місці, тиснемо ще
    for _ in range(2 if ok and step.get("verify") else 0):
        time.sleep(0.5)
        if not click(name):
            break
        log("   ", name, "- повторний клік")
    log("   ", name, "OK" if ok else "немає")
    if ok:
        stat(name)
        _clicked.add(name)
    if not ok and not step.get("optional"):
        raise StepFailed(name)


def step_click_all(step):
    """Клікає по кнопці, поки вона є на екрані (після кожного кліку шукає наново)."""
    name, n = step["click_all"], 0
    for _ in range(step.get("max", 10)):
        if not click(name, step.get("area")):
            break
        n += 1
        for extra in step.get("after_each", []):  # напр. "Гаразд" у попапі нагород
            if wait_for(extra, 3):
                click(extra)
    log("   ", name, f"x{n}")
    stat(name, n)


def step_try_each(step):
    """Перебирає цілі (іконки місій, вузли дерева) у порядку пріоритету/зліва направо.
    Клік по цілі -> якщо з'явилась кнопка confirm -> клік; інакше закрити вікно
    і більше не чіпати це місце. Скасувати/Прискорити бот не натискає ніколи."""
    targets, confirm = step["try_each"], step["confirm"]
    done, fails, heavy_blocked, cands_logged = 0, 0, False, False
    # remember_fails: місця, де вже був "невдалий" попап (місія ще йде), пропускаються N секунд
    # пам'ять окремо для кожного положення карти (pan): ті самі координати - інше місце
    mem = _fail_memory.setdefault((step.get("label", str(targets)), _view), {})
    now = time.time()
    tried = [pt for pt, until in mem.items() if until > now]
    global _try_result
    _try_result = "limit"  # limit | stop (напр. немає загонів) | empty (на екрані нічого не лишилось)
    while done < step.get("max", 10) and fails < step.get("max_fails", 10):
        img, region = grab()
        if step.get("require") and not locate(step["require"], img, region, limit=1):
            log("   ", step["require"], "немає - більше нічого не запускаю")
            break
        # лічильник вільних загонів "N/7" над картою: 0 - стоп, 1 - лише звичайні місії
        free = None
        if step.get("free_count"):
            area = step.get("free_area")
            for n, tpl in step["free_count"].items():
                if locate(tpl, img, region, limit=1, area=area):
                    free = int(n)
            if not cands_logged:
                cands_logged = True
                log("    вільних загонів:", "2+ (або не прочитано)" if free is None else free)
                if free is None:  # знімок лічильника - щоб перевірити, чи це справді 2+
                    H, W = img.shape[:2]
                    a = area or [0, 0, 1, 1]
                    cv2.imwrite(os.path.join(HERE, "debug", "squads_last.png"),
                                img[int(a[1] * H):int(a[3] * H), int(a[0] * W):int(a[2] * W)])
        if free == 0:
            log("    вільних загонів 0 - більше не запускаю")
            _try_result = "stop"
            break
        cands = []
        for prio, name in enumerate(targets):
            if (heavy_blocked or free == 1) and name in step.get("heavy", ()):
                continue
            for pt in find_targets(name, img, region):
                if step.get("skip_flagged") and has_flags(img, region, pt):
                    continue  # місія вже йде
                if all(abs(pt[0] - x) > 12 or abs(pt[1] - y) > 12 for x, y in tried):
                    cands.append((prio, pt, name))
        if not cands:
            _try_result = "empty"
            break
        if step.get("order") == "left_to_right":
            cands.sort(key=lambda c: (c[1][0], c[1][1]))
        else:
            cands.sort(key=lambda c: c[0])
        _, pt, name = cands[0]
        tried.append(pt)
        # хрестики, що вже є (закривають сам екран), - щоб потім закрити лише попап
        screen_x = [p for n in CFG["close_buttons"] for p in locate(n, img, region)]
        click_at(pt)
        if wait_for(confirm, step.get("confirm_wait", 2)):
            click(confirm)
            done += 1
            log("   ", name, "->", confirm)
        else:
            stop = step.get("stop_if") and visible(step["stop_if"])
            no_squads = bool(stop)  # не запам'ятовувати надовго: загони звільняться
            if stop and name in step.get("heavy", ()):
                # дракону/штурвалу/лапі треба 2 загони: якщо не вистачило - решту "важких"
                # у цьому проході пропускаємо, а звичайні (1 загін) ще пробуємо
                heavy_blocked, stop = True, False
                log("   ", name, "-", step["stop_if"], "- важкі пропускаю, пробую звичайні")
            fails += 1
            log("   ", name, "- немає", confirm, "- закриваю попап")
            close_popup(screen_x)
            if not no_squads and step.get("remember_fails"):
                mem[pt] = time.time() + step["remember_fails"]
            if stop:  # напр. "У вас недостатньо загонів" - далі пробувати марно
                _try_result = "stop"
                log("   ", step["stop_if"], "- зупиняю крок")
                time.sleep(0.5)
                break
        # Попап мусить зникнути: інакше наступний клік по "іконці" може влучити
        # в кнопку попапу (напр. "Скасувати"). Тому зупиняємось.
        time.sleep(0.5)
        if popup_open(screen_x):
            log("    попап не закрився - зупиняю крок")
            _try_result = "stop"
            break
    log("   ", step.get("label", "try_each"), f"запущено: {done}")
    stat(confirm, done)


def find_targets(name, img, region):
    """Шаблон або спеціальний пошук за кольором (назва з '@')."""
    if name == "@research_nodes":
        return research_nodes(img, region)
    return locate(name, img, region)


def research_nodes(img, region):
    """Доступні вузли дерева досліджень у будь-якому дереві: яскраво-синя картка зі шкалою
    "N/M". Закриті (сірі), на макс. рівні (світло-блакитні) і ті, що вже йдуть (золоті),
    мають інший колір і сюди не потрапляють. Під відкритим попапом фон темніє - теж не
    потрапляють."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    mask = ((h >= 109) & (h <= 116) & (s > 215) & (v > 190) & (v < 240)).astype(np.uint8)
    _, _, st, _ = cv2.connectedComponentsWithStats(mask)
    return [(region["left"] + int(x + w // 2), region["top"] + int(y + hh // 2))
            for x, y, w, hh, a in st[1:] if w >= 60 and 25 <= hh <= 60]


def has_flags(img, region, pt, limit=0.22):
    """Місія, що вже йде (з прапорцями), не має під іконкою сірої плашки з таймером
    (таймер показує, скільки ще місія доступна). Плашки немає = місія вже йде.
    Червоні прапорці напряму не шукаємо: їх плутало з червоними деревами на карті."""
    x, y = pt[0] - region["left"], pt[1] - region["top"]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    grey = (hsv[:, :, 1] < 45) & (hsv[:, :, 2] > 40) & (hsv[:, :, 2] < 190)
    pill = grey[y + 12:y + 18, max(x - 16, 0):x + 16]
    return not (pill.size and pill.mean() > limit)


def popup_open(screen_x):
    img, region = grab()
    return any(all(abs(p[0] - x) > 10 or abs(p[1] - y) > 10 for x, y in screen_x)
               for n in CFG["close_buttons"] for p in locate(n, img, region))


def close_popup(screen_x):
    """Закрити попап: хрестик, якого не було до його відкриття."""
    img, region = grab()
    for n in CFG["close_buttons"]:
        for p in locate(n, img, region):
            if all(abs(p[0] - x) > 10 or abs(p[1] - y) > 10 for x, y in screen_x):
                click_at(p)
                return True
    return False


class StepFailed(Exception):
    pass


class TaskSkip(Exception):
    """Нема чого робити (немає значка) - завдання завершується без помилки."""


def save_fail(task_name, what):
    """Знімок екрана в момент збою: debug/fail_<час>_<крок>.png (завжди, без --debug)."""
    try:
        w = find_window(CFG["window_title"])
        with mss.MSS() if hasattr(mss, "MSS") else mss.mss() as s:
            shot = np.array(s.grab({"left": w.left, "top": w.top, "width": w.width, "height": w.height}))
        os.makedirs(os.path.join(HERE, "debug"), exist_ok=True)
        fn = "fail_%s_%s.png" % (time.strftime("%m%d-%H%M%S"), what)
        cv2.imwrite(os.path.join(HERE, "debug", fn), shot)
        log("    знімок:", "debug/" + fn)
    except Exception as e:
        log("    знімок не вдався:", e)


def drag(dx, dy, avoid=()):
    """Перетягнути карту затиснутою ЛКМ на dx, dy (частки вікна). Ліва кнопка
    затискається далеко від іконок avoid (щоб не відкрити місію)."""
    img, region = grab()
    W, H = region["width"], region["height"]
    icons = [p for n in avoid for p in locate(n, img, region)]
    cx, cy = region["left"] + W // 2, region["top"] + H // 2
    for ox, oy in [(0, 0), (0, 80), (0, -80), (90, 0), (-90, 0), (90, 90), (-90, -90)]:
        sx, sy = int(cx - dx * W / 2 + ox), int(cy - dy * H / 2 + oy)
        if all(abs(sx - x) > 60 or abs(sy - y) > 60 for x, y in icons):
            break
    ex, ey = int(sx + dx * W), int(sy + dy * H)
    pyautogui.moveTo(sx, sy, duration=0.15)
    time.sleep(0.1)
    pyautogui.mouseDown()
    time.sleep(0.15)
    for i in range(1, 11):  # плавно, щоб гра сприйняла як перетягування, а не клік
        pyautogui.moveTo(sx + (ex - sx) * i // 10, sy + (ey - sy) * i // 10)
        time.sleep(0.04)
    time.sleep(0.2)  # зупинитись перед відпусканням - без інерції
    pyautogui.mouseUp()
    time.sleep(1.2)  # карта, перетягнута за край, пружинить назад ~0.7с (видно на move.mp4)


MAP_REF = os.path.join(HERE, "templates", "map_ref.png")


def map_offset(img):
    """Наскільки карта зсунута відносно еталонного знімка templates/map_ref.png (пікс.).
    Шукаємо в поточному знімку ~20 невеликих ділянок еталона й беремо медіану зсуву:
    іконки місій, хмари й анімації псують окремі ділянки, але не більшість."""
    ref = cv2.imread(MAP_REF)
    if ref is None or ref.shape != img.shape:
        return None
    H, W = ref.shape[:2]
    ps, found = 100, []
    # ділянки еталона шукаємо в поточному знімку і навпаки (так ловиться і великий зсув,
    # коли від еталона на екрані лишився лише куток)
    for src, dst, sign in ((ref, img, 1), (img, ref, -1)):
        for cy in range(int(H * 0.2), int(H * 0.85), 50):
            for cx in range(int(W * 0.18), int(W * 0.86), 50):
                if cx < W * 0.32 and cy < H * 0.42:  # панель зліва вгорі (не рухається з картою)
                    continue
                if cx < W * 0.17 + ps // 2 or cx > W * 0.9 - ps // 2:  # панелі з боків
                    continue
                p = src[cy - ps // 2:cy + ps // 2, cx - ps // 2:cx + ps // 2]
                if p.std() < 25:  # однотонний океан - нічого не скаже
                    continue
                r = cv2.matchTemplate(dst, p, cv2.TM_CCOEFF_NORMED)
                _, s, _, loc = cv2.minMaxLoc(r)
                if s > 0.6:  # освітлення/сезон карти змінюється - поріг м'який, рятує голосування
                    found.append((sign * (loc[0] + ps // 2 - cx), sign * (loc[1] + ps // 2 - cy)))
    if not found:
        return None
    # найбільша група ділянок з однаковим зсувом (±4 пікс.)
    a = np.array(found)
    votes = [(np.abs(a - p).max(1) <= 4).sum() for p in a]
    best = a[int(np.argmax(votes))]
    group = a[np.abs(a - best).max(1) <= 4]
    if len(group) < 4 or len(group) < 0.3 * len(a):  # ділянки не погоджуються між собою
        return None
    med = np.median(group, 0)
    return int(med[0]), int(med[1])


def map_home(avoid=(), fallback=None):
    """Поставити карту в еталонне положення (templates/map_ref.png).
    Немає еталона - зберегти поточний вигляд як еталон. Еталон не впізнано
    (напр. змінився сезон) - повернути карту на fallback (сумарний зсув pan)."""
    img, region = grab()
    if not os.path.exists(MAP_REF):
        cv2.imwrite(MAP_REF, img)
        log("    еталон карти збережено: templates/map_ref.png (видали файл, щоб записати новий)")
        return
    W, H = region["width"], region["height"]
    for _ in range(3):
        off = map_offset(img)
        if off is None:
            log("    карту не впізнано за еталоном (templates/map_ref.png)")
            if fallback and (abs(fallback[0]) > 0.01 or abs(fallback[1]) > 0.01):
                log("    карта -> назад на стільки ж, скільки рухали")
                drag(-fallback[0], -fallback[1], avoid)
            return
        if abs(off[0]) <= 10 and abs(off[1]) <= 10:
            return
        log("    карта зсунута на %+d,%+d пікс. -> на місце" % off)
        if abs(off[0]) < 40 and abs(off[1]) < 40:
            # гра не помічає коротке перетягування (на +5,-8 карта не рухалась) -
            # тому спершу відводимо карту на 80 пікс. убік, потім ставимо точно
            drag(-off[0] / W, (-off[1] + 80) / H, avoid)
            drag(0, -80 / H, avoid)
        else:
            drag(-off[0] / W, -off[1] / H, avoid)
        fallback = None
        img, region = grab()


def step_pan(step):
    """Якщо останній try_each вибрав усе видиме, а загони ще лишились (не спрацював stop_if),
    рухаємо карту до кутів (views) і на кожному виконуємо steps. Кут досягається
    великим перетягуванням: карта впирається в край, тож положення щоразу однакове."""
    global _view
    if _try_result != "empty":
        log("    карту не рухаю (%s)" % ("загонів немає" if _try_result == "stop" else "ліміт"))
        return
    moved = [0.0, 0.0]  # сумарний зсув - щоб наприкінці повернути карту на місце
    try:
        for v in step["views"]:
            _view = v["name"]
            log("    карта ->", _view)
            for _ in range(v.get("times", 1)):
                drag(v["drag"][0], v["drag"][1], step.get("avoid", ()))
                moved[0] += v["drag"][0]
                moved[1] += v["drag"][1]
            if DEBUG:
                # imwrite не вміє кирилицю в імені файлу - тому номер кута
                cv2.imwrite(os.path.join(HERE, "debug", "pan_%d.png" % step["views"].index(v)), grab()[0])
            run_steps(step["steps"])
            if _try_result == "stop":
                break
        # карта не впирається в край - без повернення вона "відпливала б" з кожним проходом
        map_home(step.get("avoid", ()), fallback=moved)
    finally:
        _view = "base"


def run_steps(steps):
    for step in steps:
        if step.get("disabled"):
            continue
        if "wait" in step:
            time.sleep(step["wait"])
        elif "pan" in step:
            step_pan(step)
        elif "map_home" in step:
            map_home(step.get("avoid", ()))
        elif "click_all" in step:
            step_click_all(step)
        elif "try_each" in step:
            step_try_each(step)
        elif "city_round" in step:
            step_city_round(step)
        elif "click" in step:
            step_click(step)


def uniq(pts, d=10):
    out = []
    for p in pts:
        if all(abs(p[0] - q[0]) > d or abs(p[1] - q[1]) > d for q in out):
            out.append(p)
    return out


def back_to_city(title, tries=8):
    """Закриває попапи/екрани будівель, поки не видно заголовок міста і рівно один хрестик
    (хрестик самого міста). Якщо гра викинула на головний екран - знову заходить у місто."""
    for _ in range(tries):
        img, region = grab()
        xs = uniq([p for n in CFG["close_buttons"] for p in locate(n, img, region)])
        if locate(title, img, region, limit=1) and len(xs) <= 1:
            return True
        if xs:
            click_at(max(xs, key=lambda p: p[1]))  # нижній хрестик = верхній попап
        elif at_home(img, region)[0]:
            click("btn_city")
        else:
            time.sleep(1)
    return False


_last_visit = {}


STATE_FILE = os.path.join(HERE, "state.json")  # час останньої "порожньої" перевірки будівель


def load_state():
    import json
    try:
        with open(STATE_FILE, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def save_state():
    import json
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(_last_check, f, ensure_ascii=False, indent=1)


_last_check = load_state()  # будівля -> коли востаннє зібрано (done_if), unix-час
_clicked = set()            # успішні кліки step_click під час поточного візиту


def step_city_round(step):
    """Один захід у місто: обійти всі будівлі зі значком (і ті, що мають власний інтервал),
    після кожної повернутися в місто, а не на головний екран."""
    title = step["title"]
    if not wait_for(title, 5):
        raise StepFailed(title)
    for v in step["visits"]:
        name = v["name"]
        if v.get("every") and time.time() < _last_visit.get(name, 0) + v["every"]:
            continue
        # recheck_after_min: нещодавно зібрали (done_if) - чекаємо N хв від збору
        recheck = v.get("recheck_after_min", 0) * 60
        if recheck and time.time() < _last_check.get(name, 0) + recheck:
            continue
        img, region = grab()
        pt = locate(v["building"], img, region, limit=1)
        if not pt:
            log("   ", name, "- будівлю не знайдено")
            stat("Помилки (крок не вдався)")
            continue
        if v.get("badge"):
            want = (pt[0][0] + v["badge"][0], pt[0][1] + v["badge"][1])
            if not any(abs(x - want[0]) <= 15 and abs(y - want[1]) <= 15
                       for x, y in locate("badge", img, region)):
                stat("Пропущено (немає значка)")
                continue
        log("  ->", name)
        _last_visit[name] = time.time()
        try:
            off = v.get("click_offset", (0, 0))  # напр. знайшли табличку - клікаємо в саму будівлю
            click_at((pt[0][0] + off[0], pt[0][1] + off[1]))
            _clicked.clear()
            run_steps(v["steps"])
            if recheck and v.get("done_if") in _clicked:  # зібрано (і таймер перезапущено)
                _last_check[name] = time.time()
                save_state()
                log("    зібрано - наступна перевірка не раніше %s" % time.strftime(
                    "%H:%M", time.localtime(time.time() + recheck)))
        except TaskSkip:
            stat("Пропущено (немає значка)")
        except StepFailed as e:
            log("    обов'язковий крок не вдався:", e)
            stat("Помилки (крок не вдався)")
            save_fail(name, str(e))
        if not back_to_city(title):
            log("    не вдалося повернутись у місто")
            raise StepFailed("back_to_city")


def run_task(task):
    log("->", task["name"])
    if not ensure_home():
        log("    не вдалося повернутись на головний екран - пропускаю")
        return
    try:
        run_steps(task["steps"])
    except TaskSkip:
        stat("Пропущено (немає значка)")
    except StepFailed as e:
        log("    обов'язковий крок не вдався:", e)
        stat("Помилки (крок не вдався)")
        save_fail(task["name"], str(e))
    finally:
        ensure_home()


def check_elevation():
    """Гра з правами адміністратора ігнорує кліки від неадмінського процесу (UIPI)."""
    import ctypes
    import ctypes.wintypes as wt
    try:
        if ctypes.windll.shell32.IsUserAnAdmin():
            return
        hwnd = find_window(CFG["window_title"])._hWnd
        pid = wt.DWORD()
        ctypes.windll.user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        h = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid.value)
        tok, el, sz = wt.HANDLE(), wt.DWORD(), wt.DWORD()
        if ctypes.windll.advapi32.OpenProcessToken(h, 0x0008, ctypes.byref(tok)):
            ctypes.windll.advapi32.GetTokenInformation(tok, 20, ctypes.byref(el), 4, ctypes.byref(sz))
            if el.value:
                log("[!] Гра запущена від адміністратора, а бот - ні: Windows блокує кліки.")
                log("    Запусти бот з консолі 'від імені адміністратора' або гру без адмін-прав.")
                sys.exit(1)
    except RuntimeError:
        pass


def main():
    global CFG
    CFG = load_config()
    check_elevation()
    if "--map-ref" in sys.argv:  # відкрий карту в грі, постав як треба -> python bot.py --map-ref
        cv2.imwrite(MAP_REF, grab()[0])
        log("Еталон карти збережено: templates/map_ref.png")
        return
    only = [a for a in sys.argv[1:] if a != "--debug"]  # python bot.py "Інженер" - запустити одне завдання один раз
    tasks = [t for t in CFG["tasks"] if not t.get("disabled")]
    if only:
        for t in tasks:
            if t["name"] in only:
                run_task(t)
        return
    interval = CFG.get("interval", 300)
    threading.Thread(target=watch_stop_key, daemon=True).start()
    log("Бот запущено (прохід кожні %d с). Зупинка: F8 (будь-де), Ctrl+C у терміналі або курсор у лівий верхній кут." % interval)
    passes = 0
    while True:
        started = time.time()
        for t in tasks:  # один прохід = усі завдання по черзі
            try:
                run_task(t)
            except pyautogui.FailSafeException:
                log("Аварійна зупинка (курсор у куті екрана). Всього:\n" + fmt_stats(STATS["total"]))
                return
            except Exception as e:
                import traceback
                log("Помилка:", repr(e))
                log(traceback.format_exc())
        passes += 1
        report_pass(passes, started)
        log("Наступний прохід о %s" % time.strftime("%H:%M:%S", time.localtime(started + interval)))
        while time.time() < started + interval:  # короткими шматками - щоб F8 спрацьовувала одразу
            time.sleep(0.3)


STOP_KEY = 0x77  # F8. Ctrl+C не працює, поки бот працює: фокус у вікні гри, а не в терміналі


def watch_stop_key():
    """Глобальна клавіша зупинки: працює, яке б вікно не було активне."""
    while True:
        if ctypes.windll.user32.GetAsyncKeyState(STOP_KEY) & 0x8000:
            pyautogui.mouseUp()  # про всяк випадок, якщо зупинили посеред перетягування карти
            _thread.interrupt_main()  # те саме, що Ctrl+C
            return
        time.sleep(0.1)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        log("Зупинено (Ctrl+C). Всього за %s роботи:\n%s" % (fmt_dur(time.time() - START), fmt_stats(STATS["total"])))
    except Exception:
        import traceback
        log("Бот впав:\n" + traceback.format_exc())
        raise
