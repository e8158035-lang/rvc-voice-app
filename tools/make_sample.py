import sys, wave, numpy as np
from rvc_python.infer import RVCInference
src, out, model = sys.argv[1:4]
rvc = RVCInference(device="cpu:0")
rvc.load_model(model, version="v2")
rvc.set_params(f0method="rmvpe", f0up_key=0)
import scipy.io.wavfile as wf
info = rvc.vc.vc_single(sid=0, input_audio_path=src, f0_up_key=0, f0_method="rmvpe", file_index="", index_rate=0.0, filter_radius=3, resample_sr=0, rms_mix_rate=1.0, protect=0.33, f0_file="", file_index2="")
if not isinstance(info, tuple) or not hasattr(info[0], "dtype"):
    print("VC_SINGLE FAILED:", str(info)[:3000]); sys.exit(1)
wf.write(out, rvc.vc.tgt_sr, info[0])
with wave.open(out) as w:
    n = w.getnframes(); sr = w.getframerate()
    x = np.frombuffer(w.readframes(n), dtype=np.int16).astype(float)
print("OK sr", sr, "sec", n / sr, "rms", float(np.sqrt((x**2).mean())))
assert n / sr > 1 and np.abs(x).max() > 500, "output looks silent"
