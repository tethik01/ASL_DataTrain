
import argparse, json, time, numpy as np, cv2, torch
import mediapipe as mp
from models.temporal_transformer import TemporalTransformerCTC
from textifier.simple_polish import polish
from textifier.llm_polish import polish_with_llm
from textifier.rules import gloss_to_text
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

def ctc_greedy_decode(log_probs, itos):
    ids = log_probs.argmax(dim=-1).cpu().tolist()
    prev, out = None, []
    for i in ids:
        if i != prev and i != 0:
            out.append(itos[i])
        prev = i
    if all(len(tok)==1 for tok in out):
        return "".join(out)
    return " ".join(out)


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
    ap.add_argument("--vocab_json", required=True)
    ap.add_argument("--window", type=int, default=128)
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--tts", action="store_true")
    ap.add_argument("--llm_model", type=str, default=None, help="HF model name or local path for polishing")
    args = ap.parse_args()
    if args.config:
        cfg = _load_config_yaml(args.config)
        args = _apply_cfg_args(args, cfg)

    ckpt = torch.load(args.model_path, map_location="cpu")
    voc = json.load(open(args.vocab_json)); itos = voc["itos"]
    cfg = ckpt["cfg"]
    model = TemporalTransformerCTC(cfg["input_dim"], cfg["vocab_size"],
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
        ring = []; t_prev, frame_count = time.time(), 0
        while True:
            ok, frame = cap.read()
            if not ok: break
            feats = holistic_step(holistic, frame)
            ring.append(feats)
            if len(ring) > args.window: ring = ring[-args.window:]
            frame_count += 1

            text = ""
            if frame_count % args.stride == 0:
                X = np.stack(ring, axis=0)
                if X.shape[0] < args.window:
                    pad = np.zeros((args.window - X.shape[0], X.shape[1]), dtype=np.float32)
                    X = np.concatenate([X, pad], axis=0)
                X = torch.from_numpy(X).unsqueeze(0)
                with torch.no_grad():
                    lp = model(X)[0]
                raw = ctc_greedy_decode(lp, itos)
                # Character LM polish vs gloss rules
                if all(len(tok)==1 for tok in itos[1:2]):
                    text = polish(raw)
                    if args.llm_model and text:
                        text = polish_with_llm(text, model_name_or_path=args.llm_model)
                else:
                    text = gloss_to_text(raw)
                    if args.llm_model and text:
                        text = polish_with_llm(text, model_name_or_path=args.llm_model)

            if args.tts and text and text != last_spoken:
                try:
                    tts.stop(); tts.say(text); tts.runAndWait(); last_spoken = text
                except Exception: pass

            t = time.time(); fps = 1.0 / max(1e-3, t - t_prev); t_prev = t
            if text:
                cv2.putText(frame, f"CTC: {text}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)
            cv2.putText(frame, f"FPS~{fps:.1f}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200,200,200), 2)
            cv2.imshow("ASL Live CTC (Torch)", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'): break
    cap.release(); cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
