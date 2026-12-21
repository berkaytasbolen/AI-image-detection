"""Doğrusal sınıflandırıcıyı eğitir ve yardımcı dedektörlerle birleştirir.

    python train_head.py --data external_data/openfake_tiny --extra external_data/extra

Reddit setinin tek sıralı görselleri geliştirmeye katılır, çift sıralıları yalnızca testtir.
Ek setlerde (fetch_extra.py) her beşinci görsel yalnızca testtir.

1. Geliştirme verisi görsel bazında 5'e bölünür (bir görselin tüm sürümleri aynı parçada).
   Her parçanın ConvNeXt logiti, o parçayı görmeyen sınıflandırıcıdan alınır.
2. Birleştirme ağırlıkları ve karar eşikleri bu "görülmemiş" logitlerle bulunur.
3. Son sınıflandırıcı tüm geliştirme verisiyle kurulur; test verisi yalnızca son ölçümde kullanılır.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from app.features import HEAD_FILE

VARIANTS = ("", ".aug", ".wa", ".hq")
CORE = ("core_train-00000-of-00002", "core_train-00001-of-00002",
        "core_validation-00000-of-00002", "core_validation-00001-of-00002")
CORE_TEST, REDDIT = "core_test-00000-of-00001", "reddit_test-00000-of-00001"
TESTS = {
    "guncel": (CORE_TEST, ""), "sikistirilmis": (CORE_TEST, ".aug"), "whatsapp": (CORE_TEST, ".wa"),
    "kucultulmus": (CORE_TEST, ".hq"), "reddit_kucultulmus": (REDDIT, ".hq"),
    "reddit": (REDDIT, ""), "reddit_whatsapp": (REDDIT, ".wa"),
}
EXTRA = ("catalog", "nano", "gpt", "commfor")
C = 3
MAX_FALSE_ALARM = 0.02  # gerçek fotoğrafa "yapay" deme
MAX_MISS = 0.03         # yapay görsele "gerçek" deme


def combine(x):
    """Bütün görünüm + kesitlerin ortalaması."""
    return np.concatenate([x[:, 0], x[:, 1:].mean(1)], 1).astype(np.float32)


def fit_head(X, y, w):
    return LogisticRegression(C=C, max_iter=2000).fit(X, y, sample_weight=w)


def fit_stack(S, y, w):
    """Negatif olmayan ağırlıklı lojistik regresyon: hiçbir dedektör ters yönde oy kullanamaz."""
    mu = np.full(S.shape[1], 1 / S.shape[1])

    def loss(t):
        z = S @ t[:-1] + t[-1]
        g = w * (1 / (1 + np.exp(-z)) - y) / w.sum()
        return (w * (np.logaddexp(0, z) - y * z)).sum() / w.sum() + 1e-2 * ((t[:-1] - mu) ** 2).sum(), \
            np.append(S.T @ g + 2e-2 * (t[:-1] - mu), g.sum())

    r = minimize(loss, np.append(mu, 0.), jac=True, bounds=[(0, None)] * len(mu) + [(None, None)])
    return r.x[:-1], r.x[-1]


def weighted_quantile(v, w, q):
    o = np.argsort(v)
    return v[o][np.searchsorted(np.cumsum(w[o]) / w.sum(), q)]


def balance(y, domain):
    """Her alan (genel / Reddit / ek) ve sınıf eşit toplam ağırlık alır."""
    w = np.zeros(len(y))
    for d in np.unique(domain):
        for c in (0, 1):
            m = (domain == d) & (y == c)
            w[m] = len(y) / 2 / len(np.unique(domain)) / m.sum()
    return w


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--extra", type=Path)
    ap.add_argument("--out", type=Path, default=HEAD_FILE)
    args = ap.parse_args()
    data, extra = args.data, [n for n in EXTRA if args.extra and (args.extra / f"{n}.mix.npz").exists()]

    def load(name, variant, keep=slice(None)):
        data = args.extra if name in EXTRA else args.data
        det = np.load(data / f"{name}{variant}.det.npz")
        return combine(np.load(data / f"{name}{variant}.npz")["x"])[keep], det["det"][keep], det["y"][keep], det["model"][keep]

    parts, groups, domain = [], [], []
    for name, variants in [(n, VARIANTS) for n in CORE] + [(REDDIT, ("", ".wa", ".hq"))]:
        for v in variants:
            part = load(name, v, slice(1, None, 2) if name == REDDIT else slice(None))
            parts.append(part)
            groups += [f"{name}/{i}" for i in range(len(part[2]))]
            domain += [int(name == REDDIT)] * len(part[2])
    for name in extra:
        for v in ("", ".mix"):
            x, det, label, model = load(name, v)
            i = np.flatnonzero(np.arange(len(label)) % 5)
            parts.append((x[i], det[i], label[i], model[i]))
            groups += [f"{name}/{k}" for k in i]
            domain += [2] * len(i)
    X, D, y = (np.concatenate([p[i] for p in parts]) for i in range(3))
    domain, w = np.array(domain), balance(np.asarray(y), np.array(domain))

    own = np.zeros(len(y))
    for a, b in GroupKFold(5).split(X, y, groups):
        own[b] = fit_head(X[a], y[a], w[a]).decision_function(X[b])
    S = np.column_stack([own, D])
    sw, sb = fit_stack(S, y, w)
    p = 1 / (1 + np.exp(-(S @ sw + sb)))
    hi = float(weighted_quantile(p[y == 0], w[y == 0], 1 - MAX_FALSE_ALARM))
    lo = float(weighted_quantile(p[y == 1], w[y == 1], MAX_MISS))
    lo, hi = min(lo, .5), max(hi, .5)
    head = fit_head(X, y, w)
    print(f"görsel={len(set(groups))} birleştirme={sw.round(3)} b={sb:.3f} eşikler=({lo:.2f}, {hi:.2f})")

    tests = {}
    for label, (name, variant) in TESTS.items():
        Xt, Dt, yt, model = load(name, variant, slice(0, None, 2) if name == REDDIT else slice(None))
        St = np.column_stack([head.decision_function(Xt), Dt])
        p = 1 / (1 + np.exp(-(St @ sw + sb)))
        r, a = p[yt == 0], p[yt == 1]
        tests[label] = {
            "n": len(yt), "n_real": len(r), "accuracy": float(((p > .5) == yt).mean()), "auc": float(roc_auc_score(yt, p)),
            "false_alarm": float((r > hi).mean()), "caught": float((a > hi).mean()),
            "missed": float((a < lo).mean()), "unsure": float(((p >= lo) & (p <= hi)).mean()),
        }
        print(label, {k: round(v, 3) for k, v in tests[label].items()})
        print("   tek tek AUC (convnext, base, frontier, lowq):", [round(roc_auc_score(yt, St[:, i]), 3) for i in range(4)])

    logit_lo, logit_hi = np.log(lo / (1 - lo)), np.log(hi / (1 - hi))
    for name in extra:
        for v in ("", ".mix"):
            Xt, Dt, yt, model = load(name, v, slice(0, None, 5))
            z = np.column_stack([head.decision_function(Xt), Dt]) @ sw + sb
            tests[f"ek_{name}{v}"] = {"n": len(yt), "real": bool(yt[0] == 0),
                                      "ai": float((z > logit_hi).mean()), "real_verdict": float((z < logit_lo).mean())}
            print(f"ek_{name}{v}", tests[f"ek_{name}{v}"])

    args.out.write_text(json.dumps({
        "weight": head.coef_[0].tolist(), "bias": float(head.intercept_[0]),
        "stack": {"weight": sw.tolist(), "bias": float(sb)},
        "thresholds": [lo, hi], "metrics": {"tests": tests, "train_n": len(set(groups))},
    }), encoding="utf-8")


if __name__ == "__main__":
    main()
