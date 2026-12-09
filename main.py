from collections import deque
import math
import time
import cv2
import numpy as np
from hand_detector import HandDetector
from effects import PortalSparkSystem, DustDisintegrationEffect
from shapes import ShapeDrawer, StirTracker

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

TIP_IDS = [4, 8, 12, 16, 20]


def detect_shape_sides(fingers):
    # 3 parmak için hem [baş, işaret, orta] hem [işaret, orta, yüzük] tutuşu desteklenir
    if fingers in ([1, 1, 1, 0, 0], [0, 1, 1, 1, 0]):
        return 3
    if fingers in ([0, 1, 1, 1, 1], [1, 1, 1, 1, 0]):
        return 4
    return None


def compute_finger_span(lm_list, fingers):
    raised = [(lm_list[TIP_IDS[i]][1], lm_list[TIP_IDS[i]][2]) for i in range(5) if fingers[i] == 1]
    if len(raised) < 2:
        return 90.0
    return max(
        math.hypot(p1[0] - p2[0], p1[1] - p2[1])
        for idx, p1 in enumerate(raised)
        for p2 in raised[idx + 1:]
    )


def main():
    global SHOW_SKELETON

    cap = cv2.VideoCapture(0)
    detector = HandDetector(max_hands=1, detection_con=0.4, presence_con=0.3, track_con=0.3)
    clear_effect = DustDisintegrationEffect(dissolve_duration=0.28, max_particles=1800)
    portal_sparks = PortalSparkSystem(max_count=180)
    shape_drawer = ShapeDrawer(
        enter_frames=4,
        exit_grace_frames=4,
        hold_duration=0.65,
        steady_px=10.0,
        steady_r=5.0,
        steady_roll=0.10,
    )
    stir_tracker = StirTracker(detect_window=0.80, active_window=0.38)

    canvas = None
    alpha_mask = None

    xp, yp = 0, 0
    smooth_x, smooth_y = 0.0, 0.0

    active_mode = "IDLE"
    draw_enter_streak = 0
    draw_exit_streak = 0
    clear_streak = 0
    lost_frames = 0

    stir_session = False
    stroke_history = deque(maxlen=6)
    last_snapshot_time = 0.0
    last_frame_time = time.perf_counter()

    while True:
        success, frame = cap.read()
        if not success:
            break

        now = time.perf_counter()
        dt = min(now - last_frame_time, 0.05)
        last_frame_time = now
        color_phase = (now * 0.15) % 1.0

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

        actively_stirring = False

        if clear_effect.active:
            clear_effect.update(canvas, alpha_mask)
            shape_drawer.release()
            stir_tracker.reset()
            stroke_history.clear()
            stir_session = False
            active_mode = "IDLE"
            draw_enter_streak = 0
            draw_exit_streak = 0
            clear_streak = 0
            xp, yp = 0, 0
        elif lm_list:
            lost_frames = 0
            fingers = detector.fingers_up(lm_list)
            is_open_palm = (fingers == [1, 1, 1, 1, 1])
            has_content = np.any(alpha_mask) or shape_drawer.has_prisms()
            shape_sides = detect_shape_sides(fingers)

            if is_open_palm and has_content:
                shape_drawer.release()
                stir_tracker.reset()
                stroke_history.clear()
                stir_session = False
                active_mode = "IDLE"
                draw_enter_streak = 0
                draw_exit_streak = 0
                xp, yp = 0, 0
                clear_streak += 1

                if clear_streak >= CLEAR_TRIGGER_FRAMES:
                    px, py = lm_list[9][1], lm_list[9][2]
                    shape_drawer.bake_all_to_canvas(canvas, alpha_mask, BRUSH_THICKNESS, phase=color_phase)
                    portal_sparks.clear()
                    clear_effect.start(px, py, canvas, alpha_mask)
                    clear_streak = 0
            elif shape_sides is not None:
                clear_streak = 0
                stir_tracker.reset()
                stroke_history.clear()
                stir_session = False
                active_mode = "IDLE"
                draw_enter_streak = 0
                draw_exit_streak = 0
                xp, yp = 0, 0

                cx, cy = lm_list[9][1], lm_list[9][2]
                wx, wy = lm_list[0][1], lm_list[0][2]
                span = compute_finger_span(lm_list, fingers)
                # Bilekten avuç merkezine vektörün dikeye göre açısı prizmaya canlı eğim verir
                hand_tilt = math.atan2(cx - wx, wy - cy)
                shape_drawer.update_placement(shape_sides, cx, cy, span, hand_tilt=hand_tilt)
            else:
                clear_streak = 0
                shape_drawer.tick_missing()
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
                            stir_session = False
                            stir_tracker.reset()
                            stroke_history.clear()
                            xp, yp = 0, 0

                x1, y1 = lm_list[8][1], lm_list[8][2]

                if active_mode == "DRAW" and stir_session:
                    # Kalem bırakıldı: işaret parmağı çevrildikçe tüm prizmalar döner, çizim yapılmaz
                    is_spinning, omega, _ = stir_tracker.feed(x1, y1, now, active=True)
                    if is_spinning:
                        actively_stirring = True
                        shape_drawer.apply_global_spin(omega)
                        cv2.circle(frame, (x1, y1), 10, (235, 195, 95), 2, cv2.LINE_AA)
                        cv2.circle(frame, (x1, y1), 3, (255, 245, 220), cv2.FILLED, cv2.LINE_AA)
                    else:
                        cv2.circle(frame, (x1, y1), 7, (210, 210, 210), 1, cv2.LINE_AA)

                elif active_mode == "DRAW" and raw_draw:
                    if (xp == 0 and yp == 0) or math.hypot(x1 - xp, y1 - yp) > MAX_JUMP_DIST:
                        smooth_x, smooth_y = float(x1), float(y1)
                        xp, yp = x1, y1
                        if shape_drawer.has_prisms():
                            stroke_history.clear()
                            stroke_history.append((now, canvas.copy(), alpha_mask.copy()))
                            last_snapshot_time = now
                            stir_tracker.reset()
                    else:
                        # Hıza duyarlı EMA: yavaş hareketlerde titremeyi süzer, hızlı geçişlerde gecikmeyi düşürür
                        raw_dist = math.hypot(x1 - smooth_x, y1 - smooth_y)
                        alpha = min(0.75, max(0.25, raw_dist / 50.0))
                        smooth_x = alpha * x1 + (1 - alpha) * smooth_x
                        smooth_y = alpha * y1 + (1 - alpha) * smooth_y

                    curr_x, curr_y = int(round(smooth_x)), int(round(smooth_y))

                    if shape_drawer.has_prisms():
                        if now - last_snapshot_time >= 0.20:
                            stroke_history.append((now, canvas.copy(), alpha_mask.copy()))
                            last_snapshot_time = now

                        detected_stir, omega, stir_start_t = stir_tracker.feed(curr_x, curr_y, now, active=False)
                        if detected_stir:
                            # Karıştırma algılandığı an kalemi bırak ve başlangıç kıvrımını tuvalden geri al
                            if stroke_history:
                                chosen = stroke_history[0]
                                for snap in stroke_history:
                                    if snap[0] <= stir_start_t:
                                        chosen = snap
                                canvas[:] = chosen[1]
                                alpha_mask[:] = chosen[2]
                                stroke_history.clear()

                            stir_session = True
                            actively_stirring = True
                            xp, yp = 0, 0
                            shape_drawer.apply_global_spin(omega)
                            cv2.circle(frame, (curr_x, curr_y), 10, (235, 195, 95), 2, cv2.LINE_AA)

                    if not stir_session:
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
                if shape_sides == 3:
                    mode_label = "TRIANGULAR PRISM"
                elif shape_sides == 4:
                    mode_label = "SQUARE PRISM"
                elif stir_session:
                    mode_label = "PORTAL SPIN" if actively_stirring else "SPIN DECAY"
                else:
                    mode_label = active_mode
                cv2.putText(
                    frame,
                    f"{fingers} | {mode_label}",
                    (16, 32),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (230, 230, 230),
                    1,
                    cv2.LINE_AA,
                )
        else:
            clear_streak = 0
            shape_drawer.tick_missing()
            # Kısa süreli hareket bulanıklığında çizgi hafızasını hemen sıfırlamamak için kayıp toleransı
            lost_frames += 1
            if lost_frames > MAX_LOST_FRAMES:
                active_mode = "IDLE"
                draw_enter_streak = 0
                draw_exit_streak = 0
                stir_session = False
                stir_tracker.reset()
                stroke_history.clear()
                xp, yp = 0, 0

        shape_drawer.step_physics(dt, sparks=portal_sparks, actively_stirred=actively_stirring)

        # Premultiplied alpha blending: LINE_AA kenarlarında siyah hale oluşmasını engeller
        inv_alpha = (255 - alpha_mask)[:, :, np.newaxis]
        bg = ((frame.astype(np.uint16) * inv_alpha) // 255).astype(np.uint8)
        frame = cv2.add(bg, canvas)

        frame = shape_drawer.render_overlay(frame, BRUSH_THICKNESS, phase=color_phase)
        frame = portal_sparks.update_and_render(frame)

        if clear_effect.active:
            frame = clear_effect.render_overlay(frame)

        cv2.imshow("Hand Motion Tracker", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('c') and (np.any(alpha_mask) or shape_drawer.has_prisms()) and not clear_effect.active:
            h, w = frame.shape[:2]
            shape_drawer.bake_all_to_canvas(canvas, alpha_mask, BRUSH_THICKNESS, phase=color_phase)
            portal_sparks.clear()
            stir_session = False
            stir_tracker.reset()
            stroke_history.clear()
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