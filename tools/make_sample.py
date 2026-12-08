import sys, wave, numpy as np
from rvc_python.infer import RVCInference
src, out, model = sys.argv[1:4]
rvc = RVCInference(device="cpu:0")
rvc.load_model(model, version="v2")
rvc.set_params(f0method="rmvpe", f0up_key=0)
rvc.infer_file(src, out)
with wave.open(out) as w:
    n = w.getnframes(); sr = w.getframerate()
    x = np.frombuffer(w.readframes(n), dtype=np.int16).astype(float)
print("OK sr", sr, "sec", n / sr, "rms", float(np.sqrt((x**2).mean())))
assert n / sr > 1 and np.abs(x).max() > 500, "output looks silent"
