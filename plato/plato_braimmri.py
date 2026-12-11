"""Plato's Key on REAL brain MRI images (UniqueData/brain-mri-dataset).

Two real pretrained vision encoders (resnet18 -> 512d, mobilenet_v2 -> 1280d) embed the
SAME brain MRI images. Fit Plato's Key (orthogonal R + scale s) by Procrustes on TRAIN
images, evaluate HELD-OUT alignment cosine + cross-encoder retrieval. Non-tautological.
"""
import json, os
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
from datasets import load_dataset

SEED = 0
D = 64
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plato_braimmri_result.json")
torch.manual_seed(SEED); np.random.seed(SEED)

print("loading brain MRI dataset...")
CANDIDATES = ["youngp5/BrainMRI", "achuash/brain_mri_slices", "tanzuhuggingface/brainmri",
              "miladfa7/Brain-MRI-Images-for-Brain-Tumor-Detection", "gymprathap/Brain-MRI-LGG-Segmentation",
              "Ara88/MRI_images_brain_tumors"]
ds = None; used = None
for cid in CANDIDATES:
    try:
        d = load_dataset(cid, split="train")
        cols = d.column_names
        imgcol = next((c for c in ("image", "img", "jpg", "png") if c in cols), None)
        if imgcol is None:
            # maybe a nested features image column
            for c in cols:
                try:
                    if d.features[c].dtype == "image":
                        imgcol = c; break
                except Exception:
                    pass
        if imgcol is None:
            print(f"  {cid}: no image column ({cols})"); continue
        ds, used, IMGCOL = d, cid, imgcol
        break
    except Exception as e:
        print(f"  {cid}: {type(e).__name__}")
if ds is None:
    raise SystemExit("no brain MRI dataset could be loaded")
print("images:", len(ds), "using", used, "column", IMGCOL, "columns:", ds.column_names)

tf = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

def make_encoder(name):
    if name == "resnet18":
        m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        m.fc = nn.Identity()
    elif name == "mobilenet_v2":
        m = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
        m.classifier = nn.Identity()
    m.eval()
    return m

encA, encB = make_encoder("resnet18"), make_encoder("mobilenet_v2")

def embed(enc, images):
    out = []
    with torch.no_grad():
        for i in range(0, len(images), 32):
            batch = torch.stack([tf(im) for im in images[i:i+32]])
            out.append(enc(batch).numpy())
    return np.concatenate(out).astype(np.float32)

imgs = [im.convert("RGB") for im in ds[IMGCOL]][:400]
print("embedding with resnet18..."); Xa = embed(encA, imgs)
print("embedding with mobilenet_v2..."); Yb = embed(encB, imgs)
N = Xa.shape[0]
print(f"N={N} dims A={Xa.shape[1]} B={Yb.shape[1]}")

# PCA to common D (fit on train)
rng = np.random.default_rng(SEED); perm = rng.permutation(N); ntr = int(N * 0.6)
tr, te = perm[:ntr], perm[ntr:]
mx, my = Xa[tr].mean(0), Yb[tr].mean(0)
def pca(X, d):
    Xc = X - X.mean(0); _, _, Vt = np.linalg.svd(Xc, full_matrices=False); return Vt[:d].T
Pa, Pb = pca(Xa[tr], D), pca(Yb[tr], D)
Xtr, Ytr = (Xa[tr]-mx)@Pa, (Yb[tr]-my)@Pb
Xte, Yte = (Xa[te]-mx)@Pa, (Yb[te]-my)@Pb

U, S, Vt = np.linalg.svd(Xtr.T @ Ytr); R = Vt.T @ U.T; s = S.sum()/(Xtr**2).sum()
print(f"P1 s={s:.4f} R ortho err={np.linalg.norm(R@R.T-np.eye(D)):.2e}")

def cos(X, Y, R=None, s=1.0):
    Xm = X if R is None else s*X@R.T
    a = Xm/(np.linalg.norm(Xm,axis=1,keepdims=True)+1e-12)
    b = Y/(np.linalg.norm(Y,axis=1,keepdims=True)+1e-12)
    return float((a*b).sum(1).mean())

raw = cos(Xte, Yte); aligned = cos(Xte, Yte, R, s)
print(f"P1 cosine held-out: raw={raw:+.4f} -> plato={aligned:.4f} (delta={aligned-raw:+.4f})")

Qa = s*Yte@R
Qn = Qa/(np.linalg.norm(Qa,axis=1,keepdims=True)+1e-12)
Kn = Xte/(np.linalg.norm(Xte,axis=1,keepdims=True)+1e-12)
sim = Qn@Kn.T
top1 = float((sim.argmax(1)==np.arange(len(Qa))).mean())
k=8; topk = np.argsort(-sim,1)[:,:k]
topk_acc = float(np.mean([np.arange(len(Qa))[i] in topk[i] for i in range(len(Qa))]))
print(f"P2 cross-retrieval top-1={top1:.4f} top-{k}={topk_acc:.4f} (random {1/len(Qa):.4f})")

res = {"dataset":used,"N":int(N),"train":int(ntr),"test":int(N-ntr),
       "encA":"resnet18(512)","encB":"mobilenet_v2(1280)","common_D":D,"scale_s":float(s),
       "R_ortho_err":float(np.linalg.norm(R@R.T-np.eye(D))),"cos_heldout_raw":raw,
       "cos_heldout_plato":aligned,"delta":aligned-raw,"retrieval_top1":top1,
       "retrieval_top8":topk_acc,"random_top1":1.0/len(Qa)}
with open(OUT,"w") as f: json.dump(res,f,indent=2)
print("saved:", OUT)