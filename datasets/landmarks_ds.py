
import numpy as np, pandas as pd, torch
from torch.utils.data import Dataset

class LandmarksDataset(Dataset):
    """
    Reads an index CSV with columns: path,label[,transcript]
    Each `path` points to a .npz file with keys: X [T,D], label (string)
    """
    def __init__(self, index_csv, split=None, label2id=None, max_len=128, for_ctc=False, stoi=None):
        self.df = pd.read_csv(index_csv)
        if split is not None:
            self.df = self.df[self.df["split"]==split].reset_index(drop=True)
        self.max_len = max_len
        self.for_ctc = for_ctc
        self.label2id = label2id
        self.stoi = stoi

        # Infer D
        sample = np.load(self.df.iloc[0]["path"], allow_pickle=True)["X"]
        self.D = int(sample.shape[1])

    def __len__(self):
        return len(self.df)

    def pad_trim(self, X):
        T, D = X.shape
        if T >= self.max_len:
            return X[:self.max_len]
        pad = np.zeros((self.max_len - T, D), dtype=np.float32)
        return np.concatenate([X, pad], axis=0)

    def encode_transcript(self, text):
        # text may be characters ("HELLO") or gloss tokens ("HELLO THANK YOU")
        if self.stoi is None:
            raise ValueError("stoi (vocab) not set for CTC dataset")
        if " " in text.strip():
            tokens = text.strip().split()
            ids = [self.stoi.get(tok, 0) for tok in tokens]  # 0 is <blank>
        else:
            # char-level
            ids = [self.stoi.get(ch, 0) for ch in list(text.strip())]
        return np.array(ids, dtype=np.int32)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        npz = np.load(row["path"], allow_pickle=True)
        X = npz["X"].astype(np.float32)
        X = self.pad_trim(X)

        if not self.for_ctc:
            lab = row["label"]
            y = self.label2id[lab]
            return torch.from_numpy(X), torch.tensor(y, dtype=torch.long)
        else:
            text = row.get("transcript", None)
            if text is None or (isinstance(text, float) and np.isnan(text)):
                # empty transcript -> length 0 target
                tgt = np.zeros((0,), dtype=np.int32)
            else:
                tgt = self.encode_transcript(str(text))
            return torch.from_numpy(X), torch.from_numpy(tgt)
