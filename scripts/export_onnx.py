#!/usr/bin/env python3
"""Export the released ResNet to ONNX, check it against PyTorch, write the demo's example records and
reference scores, then upload the ONNX file (model repo) and the static Space (hf/space). Log in first with
`hf auth login`. Needs: torch, onnx, onnxruntime, huggingface_hub, wfdb."""
import inspect, json, sys
from pathlib import Path
import numpy as np, torch, onnxruntime as ort
from huggingface_hub import HfApi, hf_hub_download
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "hf" / "model"))
from model import ECGResNet

REPO, SPACE, ONNX = "MHkhan50/ptbxl-ecg-resnet", "MHkhan50/ecg-superclass-check", "resnet_s23.onnx"
out = ROOT / "hf" / "space"
cfg = json.load(open(hf_hub_download(REPO, "config.json")))
ckpt = torch.load(hf_hub_download(REPO, "resnet_s23_best.pt"), map_location="cpu", weights_only=True)
m = ECGResNet(**{k: tuple(v) if isinstance(v, list) else v for k, v in cfg["model_kwargs"].items()})
m.load_state_dict(ckpt["model_state_dict"]); m.eval()

x = torch.zeros(1, 12, 1000)
kw = dict(input_names=["ecg"], output_names=["logits"], opset_version=17)
if "dynamo" in inspect.signature(torch.onnx.export).parameters:
    kw["dynamo"] = False
onnx_path = ROOT / "hf" / ONNX
torch.onnx.export(m, x, str(onnx_path), **kw)
sess = ort.InferenceSession(str(onnx_path))
rng = np.random.default_rng(0)
worst = 0.0
for _ in range(5):
    a = rng.standard_normal((1, 12, 1000)).astype(np.float32)
    with torch.no_grad():
        t = m(torch.from_numpy(a)).numpy()
    worst = max(worst, float(np.abs(sess.run(None, {"ecg": a})[0] - t).max()))
print("ONNX vs PyTorch max logit difference:", worst)
if worst > 1e-3:
    sys.exit("ONNX output does not match PyTorch - stopped, nothing uploaded.")

import wfdb
(out / "examples").mkdir(parents=True, exist_ok=True)
leads, mean, std = cfg["input"]["leads"], np.array(cfg["input"]["mean"], "f4")[:, None], np.array(cfg["input"]["std"], "f4")[:, None]
ref = {}
for rid in ["00001", "00002", "00003"]:
    rec = wfdb.rdrecord(rid + "_lr", pn_dir="ptb-xl/1.0.3/records100/00000")
    names = [n.upper() for n in rec.sig_name]
    sig = np.stack([rec.p_signal[:, names.index(l)] for l in leads])[:, :1000].astype("f4")
    np.savetxt(out / "examples" / f"ptbxl_{rid}.csv", sig.T, delimiter=",", header=",".join(leads), comments="", fmt="%.4f")
    sig = np.loadtxt(out / "examples" / f"ptbxl_{rid}.csv", delimiter=",", skiprows=1).T.astype("f4")  # same values the browser reads
    with torch.no_grad():
        p = torch.sigmoid(m(torch.from_numpy((sig - mean) / std)[None])).numpy()[0]
    ref[f"ptbxl_{rid}.csv"] = [round(float(v), 6) for v in p]
    print(rid, dict(zip(cfg["labels"], np.round(p, 3))))
(out / "examples" / "reference.json").write_text(json.dumps(ref, indent=1))

api = HfApi()
print("Logged in as", api.whoami()["name"])
api.upload_file(path_or_fileobj=str(onnx_path), path_in_repo=ONNX, repo_id=REPO,
                commit_message="Add ONNX export (opset 17) for in-browser use")
api.create_repo(SPACE, repo_type="space", space_sdk="static", exist_ok=True)
api.upload_folder(repo_id=SPACE, repo_type="space", folder_path=str(out), commit_message="ECG Superclass Check (runs in the browser)")
print("DONE  https://huggingface.co/spaces/" + SPACE)
