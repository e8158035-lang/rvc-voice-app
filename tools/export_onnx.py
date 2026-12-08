import os, glob, sys, sysconfig, shutil
os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
import numpy as np, torch, onnxruntime as ort, librosa, scipy.io.wavfile as wf
sys.path.insert(0, "tools")
from pitch import yin
from rvc_python.lib.infer_pack.models_onnx import SynthesizerTrnMsNSFsidM
OUT = "android/app/src/main/assets"; os.makedirs(OUT, exist_ok=True)

# ---- 1) synthesizer (the user's .pth) -> ONNX
cpt = torch.load("model/mi-test.pth", map_location="cpu")
cpt["config"][-3] = cpt["weight"]["emb_g.weight"].shape[0]
net = SynthesizerTrnMsNSFsidM(*cpt["config"], is_half=False, version=cpt.get("version", "v1"))
net.load_state_dict(cpt["weight"], strict=False); net.eval()
args = (torch.rand(1, 200, 768), torch.tensor([200]).long(), torch.randint(5, 255, (1, 200)),
        torch.rand(1, 200), torch.LongTensor([0]), torch.rand(1, 192, 200))
kw = dict(dynamic_axes={"phone": [1], "pitch": [1], "pitchf": [1], "rnd": [2]}, do_constant_folding=False,
          opset_version=13, input_names=["phone", "phone_lengths", "pitch", "pitchf", "ds", "rnd"], output_names=["audio"])
try: torch.onnx.export(net, args, f"{OUT}/synth.onnx", dynamo=False, **kw)
except TypeError: torch.onnx.export(net, args, f"{OUT}/synth.onnx", **kw)
print("synth exported", os.path.getsize(f"{OUT}/synth.onnx") / 1e6, "MB")

# ---- 2) HuBERT (content encoder, layer 12) -> ONNX
from fairseq import checkpoint_utils
import fairseq.models.wav2vec.wav2vec2 as _w2v, fairseq.models.wav2vec.utils as _w2u
_noop = lambda x, multiple, dim=-1, value=0: (x, 0)  # tracing-safe (padding only affects odd lengths)
_w2v.pad_to_multiple = _noop; _w2u.pad_to_multiple = _noop
sp = sysconfig.get_paths()["purelib"]
cands = glob.glob("**/hubert_base.pt", recursive=True) + glob.glob(sp + "/**/hubert_base.pt", recursive=True)
print("hubert at", cands); hp = cands[0]
models, _, _ = checkpoint_utils.load_model_ensemble_and_task([hp], suffix="")
hm = models[0].float().eval()
class W(torch.nn.Module):
    def __init__(s, m): super().__init__(); s.m = m
    def forward(s, source):
        f, _ = s.m.extract_features(source=source.squeeze(1), padding_mask=None, mask=False, output_layer=12)
        return f
w = W(hm).eval(); dummy = torch.randn(1, 1, 32000)
hk = dict(input_names=["source"], output_names=["feats"], dynamic_axes={"source": {2: "n"}, "feats": {1: "t"}}, opset_version=14)
with torch.no_grad():
    ref = w(dummy)
    try: torch.onnx.export(w, dummy, "hubert_fp32.onnx", dynamo=False, **hk)
    except TypeError: torch.onnx.export(w, dummy, "hubert_fp32.onnx", **hk)
print("hubert exported", os.path.getsize("hubert_fp32.onnx") / 1e6, "MB")
s32 = ort.InferenceSession("hubert_fp32.onnx", providers=["CPUExecutionProvider"])
o = s32.run(None, {"source": dummy.numpy()})[0]
print("hubert parity maxdiff vs torch", float(np.abs(o - ref.numpy()).max()))

# int8 dynamic quantization, kept only if close to fp32
from onnxruntime.quantization import quantize_dynamic, QuantType
quantize_dynamic("hubert_fp32.onnx", "hubert_int8.onnx", weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul"])
y16, _ = librosa.load("input.wav", sr=16000)
src = y16[None, None, :].astype(np.float32)
a = ort.InferenceSession("hubert_fp32.onnx", providers=["CPUExecutionProvider"]).run(None, {"source": src})[0][0]
b = ort.InferenceSession("hubert_int8.onnx", providers=["CPUExecutionProvider"]).run(None, {"source": src})[0][0]
cos = float(np.mean(np.sum(a * b, 1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-9)))
print("int8 vs fp32 cosine", cos)
use = "hubert_int8.onnx" if cos > 0.985 else "hubert_fp32.onnx"
shutil.copy(use, f"{OUT}/hubert.onnx"); print("using", use, os.path.getsize(f"{OUT}/hubert.onnx") / 1e6, "MB")

# ---- 3) full pipeline exactly as the Android app does it
hs = ort.InferenceSession(f"{OUT}/hubert.onnx", providers=["CPUExecutionProvider"])
ss = ort.InferenceSession(f"{OUT}/synth.onnx", providers=["CPUExecutionProvider"])
x = y16.copy(); pk = np.abs(x).max()
if pk > 0.95: x = x / pk * 0.95
f = hs.run(None, {"source": x[None, None, :].astype(np.float32)})[0][0]
T = f.shape[0]; frames = T * 2
phone = np.repeat(f, 2, axis=0)[None].astype(np.float32)
f0 = yin(x, frames)
mn, mx = 1127 * np.log(1 + 50 / 700), 1127 * np.log(1 + 1100 / 700)
mel = 1127 * np.log(1 + f0 / 700); pos = mel > 0
mel[pos] = (mel[pos] - mn) * 254 / (mx - mn) + 1; mel[mel <= 1] = 1; mel[mel > 255] = 255
pitch = np.rint(mel).astype(np.int64)[None]
print("voiced frames", int((f0 > 0).sum()), "/", frames)
rnd = np.random.randn(1, 192, frames).astype(np.float32)
audio = ss.run(None, {"phone": phone, "phone_lengths": np.array([frames], np.int64), "pitch": pitch,
                      "pitchf": f0[None].astype(np.float32), "ds": np.array([0], np.int64), "rnd": rnd})[0].reshape(-1)
pcm = (np.clip(audio, -1, 1) * 32767).astype(np.int16)
wf.write("sample_onnx.wav", 40000, pcm)
print("ONNX pipeline OK: sec", len(pcm) / 40000, "rms", float(np.sqrt(np.mean(pcm.astype(float) ** 2))))
assert len(pcm) / 40000 > 1 and np.abs(pcm).max() > 500
