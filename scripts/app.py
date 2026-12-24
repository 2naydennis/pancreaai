# app.py: a small demo. It shows the pancreas outline and the mass candidates the models draw on a CT scan.
# Run: streamlit run scripts/app.py
# Needs: models/cv_1_foldK.pt, models/mass3d_foldK.pt and the dataset in data/. Not for medical use.

import csv
import glob
import os
import tempfile
import numpy as np
import streamlit as st
import torch
import torch.nn.functional as F
import SimpleITK as sitk
from scipy import ndimage
from monai.networks.nets import UNet as UNet3D
from monai.inferers import sliding_window_inference
from unet import UNet

FOLDER, PATCH = "data/Task07_Pancreas", (48, 96, 96)
CUT, SMALLEST = 0.5, 0.1    # The same cut and smallest candidate (cm3) as paper/plan_mass.md.
device = os.environ.get("APP_DEVICE") or ("mps" if torch.backends.mps.is_available() else "cpu")
st.set_page_config(page_title="PancreaAI demo", layout="wide")

@st.cache_resource
def load_models(fold):
    flat = UNet(width=16).to(device)
    flat.load_state_dict(torch.load(f"models/cv_1_fold{fold}.pt", map_location=device))
    solid = UNet3D(spatial_dims=3, in_channels=1, out_channels=1, channels=(16, 32, 64, 128, 256), strides=(2, 2, 2, 2), num_res_units=2).to(device)
    solid.load_state_dict(torch.load(f"models/mass3d_fold{fold}.pt", map_location=device))
    return flat.eval(), solid.eval()

def read_scan(path):
    scan = sitk.ReadImage(path)
    if scan.GetDimension() != 3:
        raise ValueError("this file is not a 3D scan")
    scan = sitk.DICOMOrient(scan, "RAS")    # Turn it the same way as the training scans.
    hu = sitk.GetArrayFromImage(scan)[:, ::2, ::2].astype(np.float32)    # Every second pixel, as in training.
    sx, sy, sz = scan.GetSpacing()
    return hu, (sz, sy * 2, sx * 2)

# The pancreas outline (2D model, slice by slice) and the mass probability (3D model).
@st.cache_data(max_entries=3, show_spinner="The models are reading the scan...")
def ask(path, fold, stamp):
    hu, spacing = read_scan(path)
    flat, solid = load_models(fold)
    grey = (hu.clip(-100, 240) + 100) / 340
    x = torch.from_numpy((grey * 255).astype(np.uint8).astype(np.float32) / 255)[:, None]
    even = ndimage.zoom(hu, (spacing[0] / 2.5, 1, 1), order=1)           # Slices 2.5 mm apart for the 3D model.
    even = ((even.clip(-100, 240) + 100) / 340 * 255).round().astype(np.uint8).astype(np.float32) / 255
    with torch.no_grad():
        pancreas = np.concatenate([(torch.sigmoid(flat(x[i:i + 16].to(device))[:, 0]) > 0.5).cpu().numpy() for i in range(0, len(x), 16)])
        prob = torch.sigmoid(sliding_window_inference(torch.from_numpy(even)[None, None], PATCH, 4, solid, overlap=0.25, sw_device=device, device="cpu"))
    prob = F.interpolate(prob, size=hu.shape, mode="trilinear", align_corners=True)[0, 0].numpy()
    return hu, spacing, pancreas, prob

# Candidates, best score first.
def candidates(prob, spacing):
    cm3 = np.prod(spacing) / 1000
    pieces, count = ndimage.label(prob > CUT, np.ones((3, 3, 3)))
    out = []
    for i, box in enumerate(ndimage.find_objects(pieces), 1):
        piece = pieces[box] == i
        if piece.sum() * cm3 >= SMALLEST:
            out.append({"id": i, "score": float(prob[box][piece].mean()), "cm3": float(piece.sum() * cm3), "slice": int(box[0].start + piece.sum(axis=(1, 2)).argmax())})
    return pieces, sorted(out, key=lambda c: -c["score"])

# Draw the rim of a mask in one colour.
def rim(picture, mask, colour):
    edge = mask & ~ndimage.binary_erosion(mask, iterations=2)
    picture[edge] = colour

st.title("PancreaAI demo")
st.warning("Student research project. **Not a medical device. Do not use it for any health decision.** It was trained only on patients who have a mass, so it often marks healthy tissue, and it can miss real tumours.")

ready = sorted(int(p[-4]) for p in glob.glob("models/mass3d_fold[0-4].pt"))
if not ready:
    st.error("No mass model yet. Run scripts/train_mass3d.py first.")
    st.stop()

with st.sidebar:
    source = st.radio("Scan", ["A patient from the dataset", "My own file"])
    truth_path = None
    if source == "A patient from the dataset":
        fold_of = {r["patient"]: int(r["fold"]) for p in sorted(glob.glob("outputs/paper/cv_1_fold*.csv")) for r in csv.DictReader(open(p))}
        choices = [n for n in sorted(fold_of) if fold_of[n] in ready and os.path.exists(f"{FOLDER}/imagesTr/{n}.nii.gz")]
        if not choices:
            st.error("The dataset is not in the data folder.")
            st.stop()
        name = st.selectbox("Patient", choices)
        path, fold = f"{FOLDER}/imagesTr/{name}.nii.gz", fold_of[name]
        truth_path = f"{FOLDER}/labelsTr/{name}.nii.gz"
        st.caption(f"Drawn by the models of fold {fold}, which never saw this patient.")
    else:
        upload = st.file_uploader("CT scan (.nii.gz). It stays on this computer.", type=["gz"])
        if upload is None:
            st.info("Choose a file to start.")
            st.stop()
        path = os.path.join(tempfile.gettempdir(), "pancreaai_upload.nii.gz")
        with open(path, "wb") as f:
            f.write(upload.getbuffer())
        fold = ready[0]
    show_expert = truth_path is not None and st.checkbox("Show the expert's drawing", value=False)

try:
    hu, spacing, pancreas, prob = ask(path, fold, os.path.getmtime(path))
except Exception as problem:
    print("Could not read the scan:", problem)
    st.error("This scan could not be read. Is it a CT scan saved as .nii.gz?")
    st.stop()
pieces, found = candidates(prob, spacing)

left, right = st.columns([3, 2])
with right:
    st.subheader("Mass candidates")
    if found:
        st.dataframe([{"#": n, "Score": round(c["score"], 2), "Volume (cm³)": round(c["cm3"], 1), "Slice": c["slice"]} for n, c in enumerate(found, 1)], hide_index=True)
        pick = st.selectbox("Go to candidate", range(1, len(found) + 1)) - 1
        middle = found[pick]["slice"]
    else:
        st.write("No candidate. This does **not** mean the scan is healthy.")
        middle = int(pancreas.sum(axis=(1, 2)).argmax())
    st.caption("The score is the model's own number, not the chance of cancer.")
    st.metric("Pancreas outline", f"{pancreas.sum() * np.prod(spacing) / 1000:.0f} cm³")
    if show_expert:
        label = sitk.GetArrayFromImage(sitk.ReadImage(truth_path))[:, ::2, ::2]
        mass = label == 2
        drawn = np.isin(pieces, [c["id"] for c in found])
        st.metric("Expert's mass", f"{mass.sum() * np.prod(spacing) / 1000:.1f} cm³")
        st.metric("Dice of the drawn mass", f"{2 * (drawn & mass).sum() / (drawn.sum() + mass.sum()):.2f}")

with left:
    z = st.slider("Slice", 0, len(hu) - 1, middle, key=f"slice_{path}_{middle}")
    grey = ((hu[z].clip(-100, 240) + 100) / 340 * 255).astype(np.uint8)
    picture = np.kron(np.stack([grey] * 3, axis=-1), np.ones((3, 3, 1), np.uint8))    # Bigger, so thin rims can be seen.
    big = lambda mask: np.kron(mask, np.ones((3, 3), bool)).astype(bool)
    if show_expert:
        rim(picture, big(label[z] > 0), (0, 220, 220))
        rim(picture, big(mass[z]), (255, 220, 0))
    rim(picture, big(pancreas[z]), (90, 220, 90))
    rim(picture, big(np.isin(pieces[z], [c["id"] for c in found])), (255, 70, 200))
    st.image(picture[::-1, ::-1], width="stretch")
    st.caption("Green: pancreas outline. Pink: mass candidate." + (" Cyan: expert's pancreas and mass. Yellow: expert's mass." if show_expert else ""))
