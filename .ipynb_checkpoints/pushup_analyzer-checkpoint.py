#!/usr/bin/env python3
"""
Pushup Analyzer (clean, MP 0.10+)
- Forms: standard, wide, narrow, knee, one-arm
- Surface angle: incline / decline / flat
- Auto-calibrated elbow thresholds (down/up) from your own motion
- Per-rep scoring: depth, lockout, alignment (+ feedback)
- On-screen strictness slider (webcam mode): '[' to decrease, ']' to increase
- Detects pushup vs standing/sitting

Install:
  pip install mediapipe==0.10.14 opencv-python numpy pandas

Video usage:
  python pushup_analyzer_clean.py --video /path/Pushups.mp4 --out outputs --strictness 0.5

Webcam usage (interactive slider):
  python pushup_analyzer_clean.py --webcam 0 --out outputs --strictness 0.6

Outputs:
  outputs/pushup_analysis.mp4       (or .avi fallback)
  outputs/pushup_analysis.csv       (per rep)
  outputs/pushup_summary.json       (session summary)
"""
import os
import cv2
import json
import math
import argparse
import numpy as np
import pandas as pd
from collections import deque
import mediapipe as mp

# ------------- Geometry & helpers -------------
def angle_3pt(a, b, c):
    ab = np.array([a[0] - b[0], a[1] - b[1]])
    cb = np.array([c[0] - b[0], c[1] - b[1]])
    ab /= (np.linalg.norm(ab) + 1e-9)
    cb /= (np.linalg.norm(cb) + 1e-9)
    cosang = float(np.clip(np.dot(ab, cb), -1.0, 1.0))
    return float(np.degrees(np.arccos(cosang)))

def get_xy(landmarks, idx, shape):
    h, w = shape[:2]
    lm = landmarks[idx]
    return (lm.x * w, lm.y * h)

def lerp(a, b, t):
    return a + (b - a) * t

# ------------- Scoring -------------
def score_depth(min_elbow, strict):
    good = lerp(65, 55, strict)   # 100% if <= good
    bad  = lerp(115, 125, strict) # 0% if >= bad
    if np.isnan(min_elbow): return 0.0
    if min_elbow <= good: return 100.0
    if min_elbow >= bad:  return 0.0
    return float(np.interp(min_elbow, [good, (good+bad)/2, bad], [100, 50, 0]))

def score_lockout(max_elbow, strict):
    full = lerp(170, 178, strict)  # 100% if >= full
    zero = lerp(150, 160, strict)  # 0% if <= zero
    if np.isnan(max_elbow): return 0.0
    if max_elbow >= full: return 100.0
    if max_elbow <= zero: return 0.0
    return float(np.interp(max_elbow, [zero, (zero+full)/2, full], [0, 50, 100]))

def score_alignment(hip_series, strict):
    dev = [abs(v - 180) for v in hip_series if not np.isnan(v)]
    if not dev: return 0.0
    mean_dev = float(np.mean(dev))
    tol_best = lerp(7, 3, strict)
    tol_worst = lerp(35, 45, strict)
    if mean_dev <= tol_best: return 100.0
    if mean_dev >= tol_worst: return 0.0
    mid = (tol_best + tol_worst) / 2.0
    if mean_dev <= mid:
        return float(np.interp(mean_dev, [tol_best, mid], [100, 50]))
    return float(np.interp(mean_dev, [mid, tol_worst], [50, 0]))

def rep_feedback(depth, lockout, align):
    todo = []
    if depth < 80: todo.append("go deeper")
    if lockout < 80: todo.append("lock your arms more")
    if align < 70: todo.append("keep hips aligned")
    if not todo: return "great rep!"
    return ", ".join(todo[:-1]) + (" and " if len(todo) > 1 else "") + todo[-1]

# ------------- Pose indices (MP 0.10+: PoseLandmark) -------------
L = mp.solutions.pose.PoseLandmark
IDX = {
    "LS": L.LEFT_SHOULDER.value,  "RS": L.RIGHT_SHOULDER.value,
    "LE": L.LEFT_ELBOW.value,     "RE": L.RIGHT_ELBOW.value,
    "LW": L.LEFT_WRIST.value,     "RW": L.RIGHT_WRIST.value,
    "LH": L.LEFT_HIP.value,       "RH": L.RIGHT_HIP.value,
    "LK": L.LEFT_KNEE.value,      "RK": L.RIGHT_KNEE.value,
    "LA": L.LEFT_ANKLE.value,     "RA": L.RIGHT_ANKLE.value,
}

def extract_features(landmarks, shape):
    pts = {k: get_xy(landmarks, v, shape) for k, v in IDX.items()}
    shoulder_dist = abs(pts["LS"][0] - pts["RS"][0])
    wrist_dist = abs(pts["LW"][0] - pts["RW"][0])

    knee_L = angle_3pt(pts["LH"], pts["LK"], pts["LA"])
    knee_R = angle_3pt(pts["RH"], pts["RK"], pts["RA"])
    knee_angle = float(np.nanmean([knee_L, knee_R]))

    shoulder_mid = ((pts["LS"][0] + pts["RS"][0]) / 2.0, (pts["LS"][1] + pts["RS"][1]) / 2.0)
    hip_mid = ((pts["LH"][0] + pts["RH"][0]) / 2.0, (pts["LH"][1] + pts["RH"][1]) / 2.0)
    v = np.array([shoulder_mid[0] - hip_mid[0], shoulder_mid[1] - hip_mid[1]])
    v /= (np.linalg.norm(v) + 1e-9)
    torso_angle = abs(np.degrees(np.arctan2(v[1], v[0])))
    torso_angle = torso_angle if torso_angle <= 90 else 180 - torso_angle

    elbow_L = angle_3pt(pts["LS"], pts["LE"], pts["LW"])
    elbow_R = angle_3pt(pts["RS"], pts["RE"], pts["RW"])
    elbow_angle = float(np.nanmean([elbow_L, elbow_R]))

    hip_L = angle_3pt(pts["LS"], pts["LH"], pts["LA"])
    hip_R = angle_3pt(pts["RS"], pts["RH"], pts["RA"])
    hip_angle = float(np.nanmean([hip_L, hip_R]))

    wrist_y_mean = (pts["LW"][1] + pts["RW"][1]) / 2.0
    shoulder_y_mean = (pts["LS"][1] + pts["RS"][1]) / 2.0
    hip_y_mean = (pts["LH"][1] + pts["RH"][1]) / 2.0
    ankle_y_mean = (pts["LA"][1] + pts["RA"][1]) / 2.0

    return dict(
        wrist_dist=wrist_dist, shoulder_dist=shoulder_dist, knee_angle=knee_angle,
        torso_angle=torso_angle, elbow_angle=elbow_angle, hip_angle=hip_angle,
        wrist_y_mean=wrist_y_mean, shoulder_y_mean=shoulder_y_mean,
        hip_y_mean=hip_y_mean, ankle_y_mean=ankle_y_mean,
        elbow_L=elbow_L, elbow_R=elbow_R,
        wrist_Ly=pts["LW"][1], wrist_Ry=pts["RW"][1],
    )

# ------------- State & Form -------------
def classify_state(f):
    ta, ka = f["torso_angle"], f["knee_angle"]
    wy, sy, hy = f["wrist_y_mean"], f["shoulder_y_mean"], f["hip_y_mean"]
    if not np.isnan(ta) and 70 <= ta <= 110 and (np.isnan(ka) or ka > 160): return "standing"
    if not np.isnan(ta) and 60 <= ta <= 120 and (not np.isnan(ka) and ka < 150): return "sitting"
    if not np.isnan(ta) and ta <= 25 and not any(np.isnan(v) for v in (wy, sy, hy)):
        if (sy < hy + 80) and (wy > sy): return "pushup"
    return "unknown"

def classify_primary_form(rep_feats, strict, shoulder_dist_session):
    if not rep_feats: return "standard"
    wd = np.median([f["wrist_dist"] for f in rep_feats if not np.isnan(f["wrist_dist"])] or [np.nan])
    sd = np.median([f["shoulder_dist"] for f in rep_feats if not np.isnan(f["shoulder_dist"])] or [np.nan])

    # One-arm detection
    eL = [f["elbow_L"] for f in rep_feats if not np.isnan(f["elbow_L"])]
    eR = [f["elbow_R"] for f in rep_feats if not np.isnan(f["elbow_R"])]
    if eL and eR:
        minL, maxL = np.percentile(eL, [10, 90])
        minR, maxR = np.percentile(eR, [10, 90])
        rangeL, rangeR = maxL - minL, maxR - minR
        sep_needed = lerp(30, 45, strict)
        near_lock = lerp(172, 178, strict)
        left_driver  = (rangeL - rangeR) >= sep_needed and maxR >= near_lock
        right_driver = (rangeR - rangeL) >= sep_needed and maxL >= near_lock
        wyL = np.median([f["wrist_Ly"] for f in rep_feats if not np.isnan(f["wrist_Ly"])] or [0])
        wyR = np.median([f["wrist_Ry"] for f in rep_feats if not np.isnan(f["wrist_Ry"])] or [0])
        wrist_sep = abs(wyL - wyR)
        sd_med = float(np.median(shoulder_dist_session)) if shoulder_dist_session else sd
        if (left_driver or right_driver) and wrist_sep >= 0.05 * sd_med:
            return "one-arm"

    # Wide/narrow via dynamic shoulder baseline
    if shoulder_dist_session:
        sd_med = float(np.median(shoulder_dist_session))
        wide_cut = (1.25 + 0.1*strict) * sd_med
        narrow_cut = (0.85 - 0.1*strict) * sd_med
    else:
        wide_cut = 1.3 * sd
        narrow_cut = 0.8 * sd

    if wd >= wide_cut: return "wide"
    if wd <= narrow_cut: return "narrow"
    # knee
    k_vals = [f["knee_angle"] for f in rep_feats if not np.isnan(f["knee_angle"])]
    if k_vals and np.median(k_vals) < 160: return "knee"
    return "standard"

def classify_surface_angle(rep_feats, strict):
    """
    Tag incline/decline by normalized wrist–ankle vertical offset across the rep.
    ratio = median((wrist_y - ankle_y) / |shoulder_y - ankle_y|)
    If ratio <= -T => incline; >= +T => decline; else flat.
    """
    if not rep_feats: return "flat"
    deltas, norms = [], []
    for f in rep_feats:
        wy, ay = f["wrist_y_mean"], f["ankle_y_mean"]
        sy = f["shoulder_y_mean"]
        delta = wy - ay
        norm = abs(sy - ay) + 1e-6
        if not (np.isnan(delta) or np.isnan(norm)):
            deltas.append(delta); norms.append(norm)
    if not deltas: return "flat"
    ratio = float(np.median(np.array(deltas) / np.array(norms)))
    T = 0.08 * (1.0 - 0.5*strict)  # 0.08..0.04
    if ratio <= -T: return "incline"
    if ratio >=  T: return "decline"
    return "flat"

# ------------- Rep counter with auto-tune -------------
class RepCounter:
    def __init__(self, strict=0.5):
        self.strict = float(np.clip(strict, 0.0, 1.0))
        self.up_th = 165.0
        self.down_th = 95.0
        self.state = "top"
        self.frames_in_state = 0
        self.current = []
        self.completed = []
        self.elbow_history = deque(maxlen=1500)

    def update_auto_thresholds(self):
        if len(self.elbow_history) < 90: return
        arr = np.array([v for v in self.elbow_history if not np.isnan(v)])
        if arr.size < 60: return
        lo = np.percentile(arr, 20)
        hi = np.percentile(arr, 80)
        self.down_th = float(np.clip(lerp(lo + 5, lo - 5, self.strict), 70, 110))
        self.up_th   = float(np.clip(lerp(hi - 5, hi + 5, self.strict), 155, 179))

    def step(self, idx, elbow_angle):
        if not np.isnan(elbow_angle):
            self.elbow_history.append(elbow_angle)
        self.update_auto_thresholds()

        if np.isnan(elbow_angle):
            self.state = "top"; self.frames_in_state = 0; self.current = []; return None
        if self.state == "top":
            if elbow_angle < self.down_th:
                self.state = "down"; self.frames_in_state = 1; self.current = [idx]
            else:
                self.frames_in_state += 1
        else:
            self.current.append(idx)
            if elbow_angle > self.up_th and self.frames_in_state >= 4:
                rep = self.current[:]
                self.completed.append(rep)
                self.state = "top"; self.frames_in_state = 0; self.current = []
                return rep
            else:
                self.frames_in_state += 1
        return None

# ------------- Main processing -------------
def run_stream(capture, out_path, strictness, interactive, write_video=True, out_csv=None, out_json=None):
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    W = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)); H = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = None
    if write_video:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(out_path, fourcc, fps, (W, H))
        if not writer.isOpened():
            fourcc2 = cv2.VideoWriter_fourcc(*"XVID")
            out_path = os.path.splitext(out_path)[0] + ".avi"
            writer = cv2.VideoWriter(out_path, fourcc2, fps, (W, H))

    mp_pose = mp.solutions.pose
    mp_draw = mp.solutions.drawing_utils
    mp_styles = mp.solutions.drawing_styles
    pose = mp_pose.Pose(model_complexity=1, smooth_landmarks=True)

    rep_counter = RepCounter(strict=strictness)
    strict = float(strictness)

    feats_all = []
    body_states = []
    forms = []  # primary form text list for HUD
    shoulder_dist_session = []

    rows = []
    rep_num = 0
    last_score, last_tip = None, ""
    last_form, last_tag = "-", "flat"

    i = 0
    while True:
        ok, frame = capture.read()
        if not ok: break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = pose.process(rgb)

        if res.pose_landmarks:
            f = extract_features(res.pose_landmarks.landmark, frame.shape)
            feats_all.append(f)
            shoulder_dist_session.append(f["shoulder_dist"])

            st = classify_state(f)
            body_states.append(st)

            if st == "pushup":
                rep_frames = rep_counter.step(i, f["elbow_angle"])
                if rep_frames is not None and len(rep_frames) > 0:
                    rep_num += 1
                    rfeats = [feats_all[j] for j in rep_frames if j < len(feats_all)]
                    elbows = [g["elbow_angle"] for g in rfeats]
                    hips = [g["hip_angle"] for g in rfeats]
                    minE = float(np.nanmin(elbows)) if elbows else np.nan
                    maxE = float(np.nanmax(elbows)) if elbows else np.nan
                    depth = score_depth(minE, strict)
                    lock  = score_lockout(maxE, strict)
                    align = score_alignment(hips, strict)
                    score = round(0.4*depth + 0.4*lock + 0.2*align, 1)
                    last_score, last_tip = score, rep_feedback(depth, lock, align)

                    form = classify_primary_form(rfeats, strict, shoulder_dist_session)
                    tag = classify_surface_angle(rfeats, strict)
                    last_form, last_tag = form, tag
                    forms.append(f"{form} ({tag})" if tag != "flat" else form)

                    t0 = rep_frames[0]/fps; t1 = rep_frames[-1]/fps
                    rows.append(dict(
                        rep=rep_num, start_time_s=round(t0,2), end_time_s=round(t1,2),
                        form=form, surface=tag,
                        min_elbow_deg=round(minE,1) if not np.isnan(minE) else None,
                        max_elbow_deg=round(maxE,1) if not np.isnan(maxE) else None,
                        depth_score=round(depth,1), lockout_score=round(lock,1),
                        alignment_score=round(align,1), rep_score=score, feedback=last_tip
                    ))

        # Overlay
        overlay = frame.copy()
        if res.pose_landmarks:
            mp_draw.draw_landmarks(overlay, res.pose_landmarks, mp_pose.POSE_CONNECTIONS,
                                   landmark_drawing_spec=mp_styles.get_default_pose_landmarks_style())

        state_txt = body_states[-1] if body_states else "unknown"
        form_txt = (f"{last_form} ({last_tag})" if last_tag!="flat" else last_form) if rep_num>0 else "-"
        hud = [f"STATE: {state_txt}", f"FORM: {form_txt}", f"REPS: {rep_num}"]
        if last_score is not None:
            hud += [f"LAST REP: {last_score:.1f}%", f"TIPS: {last_tip}"]
        y=30
        for k, line in enumerate(hud):
            cv2.putText(overlay, line, (12, y + k*28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2, cv2.LINE_AA)

        # Strictness bar (shown in any mode)
        bar_w = int(W*0.5); bar_h=12; bx=int(W*0.25); by=H-30
        cv2.rectangle(overlay, (bx, by), (bx+bar_w, by+bar_h), (220,220,220), 2)
        knob_x = bx + int(bar_w * np.clip(strict, 0, 1))
        cv2.circle(overlay, (knob_x, by+bar_h//2), 8, (255,255,255), -1)
        cv2.putText(overlay, f"Strictness: {strict:.2f}  [ [ - ] + ]", (bx, by-8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2, cv2.LINE_AA)

        if writer is not None:
            writer.write(overlay)

        if interactive:
            cv2.imshow("Pushup Analyzer", overlay)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('['):
                strict = float(np.clip(strict - 0.02, 0.0, 1.0)); rep_counter.strict = strict
            elif key == ord(']'):
                strict = float(np.clip(strict + 0.02, 0.0, 1.0)); rep_counter.strict = strict
            elif key == ord('s'):
                cv2.imwrite(os.path.splitext(out_path)[0] + "_snapshot.jpg", overlay)

        i += 1

    if writer is not None:
        writer.release()
    pose.close()
    if interactive:
        cv2.destroyAllWindows()

    # Tables
    df = pd.DataFrame(rows)
    if out_csv:
        df.to_csv(out_csv, index=False)

    # Summary
    if not df.empty:
        form_tag = np.where(df["surface"]=="flat", df["form"], df["form"] + " (" + df["surface"] + ")")
        summary = (df.assign(form_tag=form_tag)
                     .groupby("form_tag")
                     .agg(count=("rep","count"),
                          avg_score=("rep_score","mean"),
                          avg_depth=("depth_score","mean"),
                          avg_lockout=("lockout_score","mean"),
                          avg_alignment=("alignment_score","mean"))
                     .reset_index())
        summary["avg_score"] = summary["avg_score"].round(1)
        summary["avg_depth"] = summary["avg_depth"].round(1)
        summary["avg_lockout"] = summary["avg_lockout"].round(1)
        summary["avg_alignment"] = summary["avg_alignment"].round(1)
        per_form_counts = dict(zip(summary["form_tag"], summary["count"]))
        avg_scores = dict(zip(summary["form_tag"], summary["avg_score"]))
    else:
        per_form_counts, avg_scores = {}, {}

    if out_json:
        with open(out_json, "w") as f:
            json.dump(dict(
                output_video=out_path,
                total_reps=int(df["rep"].max()) if not df.empty else 0,
                per_form_counts=per_form_counts,
                average_scores_by_form=avg_scores,
                strictness=strict
            ), f, indent=2)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", type=str, help="Path to input video")
    ap.add_argument("--webcam", type=int, help="Webcam index (e.g., 0)")
    ap.add_argument("--out", type=str, default="outputs", help="Output directory")
    ap.add_argument("--strictness", type=float, default=0.5, help="0..1 strictness; adjust live with [ and ]")
    ap.add_argument("--no_video", action="store_true", help="Do not write output video (view-only in webcam mode)")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    out_vid = os.path.join(args.out, "pushup_analysis.mp4")
    out_csv = os.path.join(args.out, "pushup_analysis.csv")
    out_json = os.path.join(args.out, "pushup_summary.json")

    interactive = args.webcam is not None

    if args.video:
        cap = cv2.VideoCapture(args.video)
        if not cap.isOpened():
            raise RuntimeError("Could not open video.")
        run_stream(cap, out_vid, args.strictness, interactive=False, write_video=not args.no_video,
                   out_csv=out_csv, out_json=out_json)
        cap.release()

    if args.webcam is not None:
        cap = cv2.VideoCapture(args.webcam)
        if not cap.isOpened():
            raise RuntimeError("Could not open webcam.")
        run_stream(cap, out_vid, args.strictness, interactive=True, write_video=not args.no_video,
                   out_csv=out_csv, out_json=out_json)
        cap.release()

if __name__ == "__main__":
    main()
