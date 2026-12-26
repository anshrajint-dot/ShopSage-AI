"""Uses BERT-BiGRU if it has been trained, otherwise the TF-IDF baseline."""
from pathlib import Path
import joblib

ART = Path(__file__).resolve().parents[2]/"ml/artifacts"

class Sentiment:
    def __init__(self):
        d = ART/"bert_bigru"
        if (d/"metrics.json").exists():
            import torch
            from transformers import AutoConfig, AutoModel, AutoTokenizer
            from .bert_bigru import BertBiGRU
            self.tok = AutoTokenizer.from_pretrained(d)
            self.net = BertBiGRU(AutoModel.from_config(AutoConfig.from_pretrained(d/"bert_config")))
            self.net.load_state_dict(torch.load(d/"model.pt", map_location="cpu"))
            self.net.eval(); self.name = "BERT-BiGRU-Softmax"
        else:
            self.net = None; self.name = "TF-IDF + Logistic Regression (baseline)"
            self.base = joblib.load(ART/"baseline.joblib")

    def positive_probs(self, texts):
        if self.net is None:
            return [float(p) for p in self.base.predict_proba(texts)[:, 1]]
        import torch
        out = []
        with torch.no_grad():
            for i in range(0, len(texts), 32):
                e = self.tok(texts[i:i+32], padding=True, truncation=True, max_length=128, return_tensors="pt")
                out += self.net(e["input_ids"], e["attention_mask"]).softmax(1)[:, 1].tolist()
        return out
