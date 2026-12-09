import math
import cv2
import numpy as np
from hand_detector import HandDetector
from effects import DustDisintegrationEffect

DRAW_COLOR = (60, 185, 245)  # BGR (amber)
BRUSH_THICKNESS = 5
BG_BRIGHTNESS = 0.75
MIN_MOVE_DIST = 3
MAX_JUMP_DIST = 140
ENTER_DRAW_FRAMES = 2
EXIT_DRAW_FRAMES = 4
CLEAR_TRIGGER_FRAMES = 3
MAX_LOST_FRAMES = 5
SHOW_SKELETON = True


def main():
    global SHOW_SKELETON

    cap = cv2.VideoCapture(0)
    detector = HandDetector(max_hands=1, detection_con=0.4, presence_con=0.3, track_con=0.3)
    clear_effect = DustDisintegrationEffect(dissolve_duration=0.28, max_particles=1800)

    canvas = None
    alpha_mask = None

    xp, yp = 0, 0
    smooth_x, smooth_y = 0.0, 0.0

    active_mode = "IDLE"
    draw_enter_streak = 0
    draw_exit_streak = 0
    clear_streak = 0
    lost_frames = 0

    while True:
        success, frame = cap.read()
        if not success:
            break

        frame = cv2.flip(frame, 1)

        if canvas is None:
            canvas = np.zeros_like(frame)
            alpha_mask = np.zeros(frame.shape[:2], dtype=np.uint8)

        # Model doğruluğunu korumak için karartma işleminden önce ham kare üzerinde algılama yapılır
        detector.find_hands(frame, draw=False)
        lm_list = detector.find_positions(frame)

        frame = cv2.convertScaleAbs(frame, alpha=BG_BRIGHTNESS, beta=0)
        if SHOW_SKELETON:
            detector.draw_hands(frame)

        if clear_effect.active:
            clear_effect.update(canvas, alpha_mask)
            active_mode = "IDLE"
            draw_enter_streak = 0
            draw_exit_streak = 0
            clear_streak = 0
            xp, yp = 0, 0
        elif lm_list:
            lost_frames = 0
            fingers = detector.fingers_up(lm_list)
            is_open_palm = (fingers == [1, 1, 1, 1, 1])
            has_drawing = np.any(alpha_mask)

            if is_open_palm and has_drawing:
                active_mode = "IDLE"
                draw_enter_streak = 0
                draw_exit_streak = 0
                xp, yp = 0, 0
                clear_streak += 1

                if clear_streak >= CLEAR_TRIGGER_FRAMES:
                    px, py = lm_list[9][1], lm_list[9][2]
                    clear_effect.start(px, py, canvas, alpha_mask)
                    clear_streak = 0
            else:
                clear_streak = 0
                raw_draw = (fingers[1:] == [1, 0, 0, 0])

                # Asimetrik debounce: çizime hızlı girip tek karelik titremelerde çizgiyi bölmemek için çıkış daha temkinli
                if active_mode == "IDLE":
                    if raw_draw:
                        draw_enter_streak += 1
                        if draw_enter_streak >= ENTER_DRAW_FRAMES:
                            active_mode = "DRAW"
                            draw_exit_streak = 0
                    else:
                        draw_enter_streak = 0
                else:
                    if raw_draw:
                        draw_exit_streak = 0
                    else:
                        draw_exit_streak += 1
                        if draw_exit_streak >= EXIT_DRAW_FRAMES:
                            active_mode = "IDLE"
                            draw_enter_streak = 0
                            xp, yp = 0, 0

                x1, y1 = lm_list[8][1], lm_list[8][2]

                if active_mode == "DRAW" and raw_draw:
                    if (xp == 0 and yp == 0) or math.hypot(x1 - xp, y1 - yp) > MAX_JUMP_DIST:
                        smooth_x, smooth_y = float(x1), float(y1)
                        xp, yp = x1, y1
                    else:
                        # Hıza duyarlı EMA: yavaş hareketlerde titremeyi süzer, hızlı geçişlerde gecikmeyi düşürür
                        raw_dist = math.hypot(x1 - smooth_x, y1 - smooth_y)
                        alpha = min(0.75, max(0.25, raw_dist / 50.0))
                        smooth_x = alpha * x1 + (1 - alpha) * smooth_x
                        smooth_y = alpha * y1 + (1 - alpha) * smooth_y

                    curr_x, curr_y = int(round(smooth_x)), int(round(smooth_y))

                    if math.hypot(curr_x - xp, curr_y - yp) >= MIN_MOVE_DIST:
                        cv2.line(canvas, (xp, yp), (curr_x, curr_y), DRAW_COLOR, BRUSH_THICKNESS, cv2.LINE_AA)
                        cv2.line(alpha_mask, (xp, yp), (curr_x, curr_y), 255, BRUSH_THICKNESS, cv2.LINE_AA)
                        xp, yp = curr_x, curr_y

                    cv2.circle(frame, (curr_x, curr_y), BRUSH_THICKNESS + 4, (255, 255, 255), 1, cv2.LINE_AA)
                    cv2.circle(frame, (curr_x, curr_y), BRUSH_THICKNESS, DRAW_COLOR, cv2.FILLED, cv2.LINE_AA)

                elif active_mode == "DRAW":
                    cv2.circle(frame, (x1, y1), BRUSH_THICKNESS + 2, DRAW_COLOR, 1, cv2.LINE_AA)
                else:
                    xp, yp = 0, 0
                    cv2.circle(frame, (x1, y1), 7, (210, 210, 210), 1, cv2.LINE_AA)

            if SHOW_SKELETON:
                cv2.putText(
                    frame,
                    f"{fingers} | {active_mode}",
                    (16, 32),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (230, 230, 230),
                    1,
                    cv2.LINE_AA
                )
        else:
            clear_streak = 0
            # Kısa süreli hareket bulanıklığında çizgi hafızasını hemen sıfırlamamak için kayıp toleransı
            lost_frames += 1
            if lost_frames > MAX_LOST_FRAMES:
                active_mode = "IDLE"
                draw_enter_streak = 0
                draw_exit_streak = 0
                xp, yp = 0, 0

        # Premultiplied alpha blending: LINE_AA kenarlarında siyah hale oluşmasını engeller
        inv_alpha = (255 - alpha_mask)[:, :, np.newaxis]
        bg = ((frame.astype(np.uint16) * inv_alpha) // 255).astype(np.uint8)
        frame = cv2.add(bg, canvas)

        if clear_effect.active:
            frame = clear_effect.render_overlay(frame)

        cv2.imshow("Hand Motion Tracker", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('c') and np.any(alpha_mask) and not clear_effect.active:
            h, w = frame.shape[:2]
            clear_effect.start(w // 2, h // 2, canvas, alpha_mask)
        elif key == ord('h'):
            SHOW_SKELETON = not SHOW_SKELETON
        elif key == ord('q') or key == 27:
            break

        if cv2.getWindowProperty("Hand Motion Tracker", cv2.WND_PROP_VISIBLE) < 1:
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()