
import argparse, json, time, numpy as np, cv2, torch
import mediapipe as mp
from models.temporal_transformer import TemporalTransformerClassifier
from textifier.rules import gloss_to_text
from textifier.llm_polish import polish_with_llm
import pyttsx3

def norm_landmarks(landmarks, width, height):
    for i in range(0, len(landmarks), 3):
        landmarks[i]   = landmarks[i] / max(1.0, width)
        landmarks[i+1] = landmarks[i+1] / max(1.0, height)
    return landmarks

def holistic_step(holistic, frame):
    H, W = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    res = holistic.process(rgb)
    def push(lms):
        if not lms: return [0.0,0.0,0.0]
        out = []
        for lm in lms.landmark: out.extend([lm.x*W, lm.y*H, lm.z])
        return out
    feats = push(res.pose_landmarks) + push(res.face_landmarks) + push(res.left_hand_landmarks) + push(res.right_hand_landmarks)
    return np.array(norm_landmarks(feats, W, H), dtype=np.float32)


def _load_config_yaml(path):
    try:
        import yaml, json as _json
        with open(path, "r") as f:
            return yaml.safe_load(f)
    except Exception:
        return None

def _apply_cfg_args(args, cfg):
    if not cfg: return args
    # Realtime section
    rt = cfg.get("realtime", {})
    for k in ["window", "threshold", "stride", "tts", "llm_model"]:
        if hasattr(args, k) and rt.get(k) is not None:
            setattr(args, k, rt[k])
    # Paths section
    p = cfg.get("paths", {})
    for k in ["model_path", "labels_json", "vocab_json"]:
        if hasattr(args, k) and p.get(k) is not None:
            setattr(args, k, p[k])
    return args
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default=None, help="YAML config file")
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--labels_json", required=True)
    ap.add_argument("--window", type=int, default=128)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--topk", type=int, default=3, help="show top-k predictions")
    ap.add_argument("--min_conf", type=float, default=0.5, help="gating threshold to commit a prediction")
    ap.add_argument("--tts", action="store_true")
    ap.add_argument("--llm_model", type=str, default=None, help="HF model name or local path for polishing")
    args = ap.parse_args()
    if args.config:
        cfg = _load_config_yaml(args.config)
        args = _apply_cfg_args(args, cfg)

    ckpt = torch.load(args.model_path, map_location="cpu")
    labels = json.load(open(args.labels_json))["labels"]
    cfg = ckpt["cfg"]
    model = TemporalTransformerClassifier(cfg["input_dim"], cfg["num_classes"],
                d_model=cfg["d_model"], n_layers=cfg["layers"], n_heads=cfg["heads"],
                dim_ff=cfg["ff"], dropout=cfg["dropout"]).eval()
    model.load_state_dict(ckpt["state_dict"])

    if args.tts:
        tts = pyttsx3.init()
        last_spoken = ""

    mp_holistic = mp.solutions.holistic
    cap = cv2.VideoCapture(0)
    if not cap.isOpened(): raise RuntimeError("Cannot open webcam")

    with mp_holistic.Holistic(static_image_mode=False, model_complexity=1, smooth_landmarks=True, refine_face_landmarks=True) as holistic:
        ring = []
        t_prev = time.time()
        while True:
            ok, frame = cap.read()
            if not ok: break
            feats = holistic_step(holistic, frame)
            ring.append(feats)
            if len(ring) > args.window: ring = ring[-args.window:]
            X = np.stack(ring, axis=0)
            if X.shape[0] < args.window:
                pad = np.zeros((args.window - X.shape[0], X.shape[1]), dtype=np.float32)
                X = np.concatenate([X, pad], axis=0)
            X = torch.from_numpy(X).unsqueeze(0)
            with torch.no_grad():
                logits = model(X)
                probs = torch.softmax(logits, dim=-1)[0].numpy()
            # Top-K
            idxs = probs.argsort()[::-1][:max(1, args.topk)]
            tops = [(labels[i], float(probs[i])) for i in idxs]
            # Unsure gating (commit only if above min_conf)
            committed = tops[0] if tops and tops[0][1] >= args.min_conf else None
            if committed:
                gloss, p = committed
                natural = gloss_to_text([gloss])
            else:
                natural = ""
            if args.llm_model and natural:
                natural = polish_with_llm(natural, model_name_or_path=args.llm_model)

            if args.tts and committed and natural and natural != last_spoken:
                try:
                    tts.stop(); tts.say(natural); tts.runAndWait(); last_spoken = natural
                except Exception: pass

            t = time.time(); fps = 1.0 / max(1e-3, t - t_prev); t_prev = t
            y0 = 28
            cv2.putText(frame, "Top-k:", (10, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,0), 2)
            for j, (g, pj) in enumerate(tops):
                y = y0 + 28*(j+1)
                cv2.putText(frame, f"{j+1}. {g} ({pj:.2f})", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0) if j==0 else (200,200,200), 2)
            if committed:
                cv2.putText(frame, f"EN: {natural}", (10, y0 + 28*(len(tops)+1)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255,255,255), 2)
            else:
                cv2.putText(frame, "Unsure (below threshold)", (10, y0 + 28*(len(tops)+1)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,165,255), 2)
            cv2.putText(frame, f"FPS~{fps:.1f}", (10, y0 + 28*(len(tops)+2)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200,200,200), 2)
            cv2.imshow("ASL Live (Torch)", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'): break
    cap.release(); cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
