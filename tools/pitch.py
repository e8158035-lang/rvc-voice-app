import numpy as np
def yin(x, frames, hop=160, W=768, tau_max=330, tau_min=15, thr=0.15, gate=0.008):
    x = x.astype(np.float32); half = W // 2; raw = np.zeros(frames, np.float32)
    for i in range(frames):
        start = i * hop - half
        seg = np.zeros(W + tau_max, np.float32)
        a, b = max(start, 0), min(start + W + tau_max, len(x))
        if b > a: seg[a - start:b - start] = x[a:b]
        if np.sqrt(np.mean(seg[:W] ** 2)) < gate: continue
        d = np.zeros(tau_max + 2, np.float32)
        for t in range(1, tau_max + 1): d[t] = np.sum((seg[:W] - seg[t:t + W]) ** 2)
        cm = np.ones(tau_max + 2, np.float32); run = 0.0
        for t in range(1, tau_max + 1):
            run += d[t]; cm[t] = d[t] * t / run if run > 0 else 1.0
        t = tau_min; found = -1
        while t < tau_max:
            if cm[t] < thr:
                while t + 1 < tau_max and cm[t + 1] < cm[t]: t += 1
                found = t; break
            t += 1
        if found < 0: continue
        tf = float(found)
        if 1 < found < tau_max:
            a_, b_, c_ = cm[found - 1], cm[found], cm[found + 1]; den = 2 * (a_ - 2 * b_ + c_)
            if abs(den) > 1e-9: tf += (a_ - c_) / den
        f = 16000.0 / tf
        if 50 <= f <= 1100: raw[i] = f
    out = np.zeros(frames, np.float32)
    for i in range(frames):
        w = [raw[min(max(i + k, 0), frames - 1)] for k in range(-2, 3)]; out[i] = sorted(w)[2]
    return out
