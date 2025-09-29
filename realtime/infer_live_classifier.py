# realtime/infer_live_classifier.py
import argparse, json, time, cv2, numpy as np, torch
from models.temporal_transformer import TemporalTransformerClassifier
import mediapipe as mp

def load(ckpt, labels_json):
    ck = torch.load(ckpt, map_location="cpu"); cfg = ck["cfg"]
    model = TemporalTransformerClassifier(cfg["input_dim"], cfg["num_classes"],
        d_model=cfg["d_model"], n_layers=cfg["layers"], n_heads=cfg["heads"],
        dim_ff=cfg["ff"], dropout=cfg["dropout"]).eval()
    model.load_state_dict(ck["state_dict"])
    labels = json.load(open(labels_json))["labels"]
    return model, labels, cfg["input_dim"]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="outputs/best.pt")
    ap.add_argument("--labels_json", default="outputs/labels.json")
    ap.add_argument("--seq_len", type=int, default=128)
    ap.add_argument("--topk", type=int, default=3)
    args = ap.parse_args()

    model, labels, D = load(args.ckpt, args.labels_json)
    cap = cv2.VideoCapture(0)
    hol = mp.solutions.holistic.Holistic(static_image_mode=False, model_complexity=1, min_detection_confidence=0.5, min_tracking_confidence=0.5)

    buf = []
    while True:
        ok, frame = cap.read()
        if not ok: break
        h,w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = hol.process(rgb)

        def xyzs(lms, n):
            out = np.zeros((n,3), np.float32)
            if lms and getattr(lms, "landmark", None):
                pts = lms.landmark
                m = min(n, len(pts))
                for i in range(m):
                    out[i,0] = pts[i].x * w; out[i,1] = pts[i].y * h; out[i,2] = pts[i].z
            out[:,0]/=max(1,w); out[:,1]/=max(1,h)
            return out
        feat = np.concatenate([xyzs(res.pose_landmarks,33), xyzs(res.face_landmarks,468),
                               xyzs(res.left_hand_landmarks,21), xyzs(res.right_hand_landmarks,21)],0).reshape(-1)
        buf.append(feat)
        if len(buf) > args.seq_len: buf = buf[-args.seq_len:]

        # Predict when we have enough frames
        if len(buf) == args.seq_len:
            X = torch.from_numpy(np.stack(buf,0)).unsqueeze(0)
            with torch.no_grad():
                probs = torch.softmax(model(X), dim=-1)[0].numpy()
            idxs = probs.argsort()[-args.topk:][::-1]
            txt = " | ".join([f"{labels[i]}:{probs[i]:.2f}" for i in idxs])
            cv2.putText(frame, txt, (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

        cv2.imshow("ASL classifier (ESC to quit)", frame)
        if cv2.waitKey(1) == 27: break

    hol.close(); cap.release(); cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
