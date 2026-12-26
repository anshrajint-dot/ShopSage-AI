"""Train BERT-BiGRU-Softmax. Run on a GPU (Google Colab is fine):
    python ml/train_bert_bigru.py --epochs 3
Saves ml/artifacts/bert_bigru/ which the API loads automatically."""
import argparse, json, sys
from pathlib import Path
import torch
from torch import nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

ROOT = Path(__file__).resolve().parents[1]
sys.path += [str(ROOT/"backend"), str(ROOT/"ml")]
from app.bert_bigru import BertBiGRU
from train_baseline import load

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="bert-base-uncased")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    a = ap.parse_args()
    torch.manual_seed(42)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    X, y = load()
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.2, stratify=y, random_state=42)
    Xtr, Xva, ytr, yva = train_test_split(Xtr, ytr, test_size=.125, stratify=ytr, random_state=42)
    tok = AutoTokenizer.from_pretrained(a.model)
    def collate(rows):
        enc = tok([r[0] for r in rows], padding=True, truncation=True, max_length=128, return_tensors="pt")
        return enc["input_ids"], enc["attention_mask"], torch.tensor([r[1] for r in rows])
    loader = lambda X, y, s=False: DataLoader(list(zip(X, y)), a.batch, shuffle=s, collate_fn=collate)
    model = BertBiGRU(AutoModel.from_pretrained(a.model)).to(dev)
    train = loader(Xtr, ytr, True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=.01)
    sch = get_linear_schedule_with_warmup(opt, len(train)//2, len(train)*a.epochs)
    lossf = nn.CrossEntropyLoss()

    def evaluate(dl):
        model.eval(); t, p = [], []
        with torch.no_grad():
            for ids, mask, lab in dl:
                p += model(ids.to(dev), mask.to(dev)).argmax(1).cpu().tolist(); t += lab.tolist()
        return accuracy_score(t, p), f1_score(t, p)

    out = ROOT/"ml/artifacts/bert_bigru"; out.mkdir(parents=True, exist_ok=True)
    best = -1
    for ep in range(a.epochs):
        model.train()
        for ids, mask, lab in train:
            opt.zero_grad()
            loss = lossf(model(ids.to(dev), mask.to(dev)), lab.to(dev))
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sch.step()
        acc, f1 = evaluate(loader(Xva, yva))
        print(f"epoch {ep+1}: val accuracy={acc:.4f} f1={f1:.4f}")
        if f1 > best:
            best = f1; torch.save(model.state_dict(), out/"model.pt")
    model.load_state_dict(torch.load(out/"model.pt", map_location=dev))
    acc, f1 = evaluate(loader(Xte, yte))
    tok.save_pretrained(out); model.bert.config.save_pretrained(out/"bert_config")
    json.dump(dict(test_accuracy=acc, test_f1=f1, test_size=len(yte), base=a.model), open(out/"metrics.json","w"))
    print(f"TEST accuracy={acc:.4f} f1={f1:.4f}")

if __name__ == "__main__":
    main()
