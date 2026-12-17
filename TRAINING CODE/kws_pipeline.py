"""Reproducible, dataset-preserving DS-CNN keyword-spotting utilities.

This module never writes to ``training`` or ``testing``.  All artifacts are
written below ``outputs`` by the notebook that imports it.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import librosa
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_recall_fscore_support)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset


@dataclass(frozen=True)
class Config:
    train_dir: str = "training"
    test_dir: str = "testing"
    output_dir: str = "outputs"
    seed: int = 42
    sample_rate: int = 16000
    seconds: float = 1.0
    n_fft: int = 512
    win_length: int = 480
    hop_length: int = 160
    n_mels: int = 40
    f_min: int = 20
    f_max: int = 4000
    batch_size: int = 64
    epochs: int = 60
    patience: int = 10
    lr: float = 1e-3
    weight_decay: float = 1e-4
    val_fraction: float = .15
    num_workers: int = 0

    @property
    def num_samples(self): return int(self.sample_rate * self.seconds)


LABELS = ["Hello ISRO", "Unknown", "Noise"]
LABEL_TO_ID = {label: i for i, label in enumerate(LABELS)}


def seed_everything(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def make_output_dirs(cfg: Config) -> Dict[str, Path]:
    root = Path(cfg.output_dir)
    paths = {name: root / name for name in ("models", "plots", "reports", "metrics")}
    for path in paths.values(): path.mkdir(parents=True, exist_ok=True)
    (paths["metrics"] / "label_mapping.json").write_text(json.dumps(LABEL_TO_ID, indent=2))
    (paths["metrics"] / "feature_config.json").write_text(json.dumps(asdict(cfg), indent=2))
    return paths


def infer_label(path: Path) -> str:
    name = path.name.lower()
    if name.startswith("hello isro"): return "Hello ISRO"
    if name.startswith("unknown"): return "Unknown"
    if name.startswith("noise"): return "Noise"
    return "Unknown"  # retain existing notebook convention, but report it.


def _file_hash(path: Path, block: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(block), b""): h.update(chunk)
    return h.hexdigest()


def inspect_dataset(cfg: Config) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Read metadata only, identify bad files/duplicates, and write reports."""
    records, issues = [], []
    for split, folder in (("train", Path(cfg.train_dir)), ("test", Path(cfg.test_dir))):
        if not folder.is_dir(): raise FileNotFoundError(f"Missing finalized dataset folder: {folder}")
        files = sorted(folder.glob("*.wav"))
        if not files: issues.append({"split": split, "path": str(folder), "issue": "no_wav_files"})
        for path in files:
            try:
                info = sf.info(path)
                # Opening a small block catches files whose headers alone look valid.
                sf.read(path, frames=min(32, info.frames), dtype="float32", always_2d=True)
                records.append(dict(path=str(path), filename=path.name, split=split,
                    label=infer_label(path), class_id=LABEL_TO_ID[infer_label(path)],
                    samplerate=info.samplerate, channels=info.channels, frames=info.frames,
                    duration=info.duration, subtype=info.subtype, sha256=_file_hash(path)))
            except Exception as exc:
                issues.append({"split": split, "path": str(path), "issue": "corrupt_or_unreadable", "detail": str(exc)})
    df, issue_df = pd.DataFrame(records), pd.DataFrame(issues)
    if df.empty: raise RuntimeError("No readable WAV files found; datasets were not changed.")
    duplicate_df = df[df.duplicated("sha256", keep=False)].sort_values("sha256").copy()
    duplicate_df["cross_split_duplicate"] = duplicate_df.groupby("sha256")["split"].transform("nunique").gt(1)
    unknown_names = df[~df.filename.str.lower().str.startswith(("hello isro", "unknown", "noise"))]
    if not unknown_names.empty:
        issue_df = pd.concat([issue_df, pd.DataFrame({"split": unknown_names.split, "path": unknown_names.path,
            "issue": "unrecognized_name_treated_as_unknown", "detail": "review manually"})], ignore_index=True)
    return df, issue_df, duplicate_df


def report_dataset(df, issues, duplicates, paths):
    df.to_csv(paths["reports"] / "dataset_inventory.csv", index=False)
    issues.to_csv(paths["reports"] / "dataset_issues.csv", index=False)
    duplicates.to_csv(paths["reports"] / "potential_duplicates.csv", index=False)
    summary = {"samples": int(len(df)), "by_split_and_class": df.groupby(["split", "label"]).size().unstack(fill_value=0).to_dict(),
        "sample_rates": df.samplerate.value_counts().to_dict(), "channels": df.channels.value_counts().to_dict(),
        "duration_seconds": {"min": float(df.duration.min()), "median": float(df.duration.median()), "max": float(df.duration.max())},
        "issues": int(len(issues)), "exact_duplicate_rows": int(len(duplicates)),
        "cross_split_duplicate_rows": int(duplicates.cross_split_duplicate.sum()) if not duplicates.empty else 0}
    (paths["reports"] / "dataset_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    if not issues.empty or (not duplicates.empty and duplicates.cross_split_duplicate.any()):
        print("WARNING: see outputs/reports/dataset_issues.csv and potential_duplicates.csv. Nothing was changed.")
    return summary


def fixed_split(df: pd.DataFrame, cfg: Config):
    """Keeps testing intact; deterministically derives validation only from training."""
    train_full, test = df.query("split == 'train'").copy(), df.query("split == 'test'").copy()
    train, val = train_test_split(train_full, test_size=cfg.val_fraction, stratify=train_full.class_id, random_state=cfg.seed)
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def load_standardized(path: str, cfg: Config, random_crop=False) -> torch.Tensor:
    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    wave = torch.from_numpy(audio.T)
    wave = wave.mean(dim=0, keepdim=True)  # mono without touching source file
    if sr != cfg.sample_rate: wave = torchaudio.functional.resample(wave, sr, cfg.sample_rate)
    n = wave.shape[-1]
    if n > cfg.num_samples:
        start = random.randint(0, n - cfg.num_samples) if random_crop else (n - cfg.num_samples) // 2
        wave = wave[:, start:start + cfg.num_samples]
    elif n < cfg.num_samples:
        missing = cfg.num_samples - n
        left = random.randint(0, missing) if random_crop else missing // 2
        wave = F.pad(wave, (left, missing - left))
    # Peak normalization is bounded and does not apply speech-destroying filtering.
    return wave / wave.abs().amax().clamp_min(1e-6)


def augment_waveform(wave: torch.Tensor, cfg: Config, real_noise: torch.Tensor | None = None) -> torch.Tensor:
    """Mild dynamic training-only augmentation; never writes audio files."""
    if random.random() < .75:
        shift = random.randint(-int(.10 * cfg.sample_rate), int(.10 * cfg.sample_rate))
        wave = torch.roll(wave, shift, dims=-1)
    if random.random() < .85: wave = wave * (10 ** (random.uniform(-10, 4) / 20))
    if random.random() < .55:
        rms = wave.pow(2).mean().sqrt().clamp_min(1e-4)
        wave = wave + torch.randn_like(wave) * rms / (10 ** (random.uniform(15, 30) / 20))
    if real_noise is not None and random.random() < .65:
        # Mix a noise-class clip at a realistic 8--25 dB SNR, entirely in memory.
        speech_rms = wave.pow(2).mean().sqrt().clamp_min(1e-4)
        noise_rms = real_noise.pow(2).mean().sqrt().clamp_min(1e-4)
        snr_db = random.uniform(8, 25)
        wave = wave + real_noise * (speech_rms / noise_rms) / (10 ** (snr_db / 20))
    if random.random() < .25:  # mild one-tap room reflection
        delay = random.randint(int(.008 * cfg.sample_rate), int(.030 * cfg.sample_rate))
        echo = F.pad(wave[..., :-delay], (delay, 0)) * random.uniform(.08, .22)
        wave = wave + echo
    return wave.clamp(-1, 1)


class KWSDataset(Dataset):
    def __init__(self, frame, cfg, training=False, robustness=None, noise_paths=None): self.df, self.cfg, self.training, self.robustness, self.noise_paths = frame.reset_index(drop=True), cfg, training, robustness, list(noise_paths or [])
    def __len__(self): return len(self.df)
    def __getitem__(self, index):
        row = self.df.iloc[index]; wave = load_standardized(row.path, self.cfg, self.training)
        # Never mix a noise clip into a Noise-labelled example: that preserves its identity.
        real_noise = None
        if self.training and int(row.class_id) != LABEL_TO_ID["Noise"] and self.noise_paths:
            real_noise = load_standardized(random.choice(self.noise_paths), self.cfg, random_crop=True)
        if self.training: wave = augment_waveform(wave, self.cfg, real_noise)
        if self.robustness: wave = apply_robustness(wave, self.cfg, self.robustness)
        return wave, int(row.class_id), row.path


class LogMel(nn.Module):
    def __init__(self, cfg):
        super().__init__(); self.mel = torchaudio.transforms.MelSpectrogram(sample_rate=cfg.sample_rate, n_fft=cfg.n_fft,
            win_length=cfg.win_length, hop_length=cfg.hop_length, n_mels=cfg.n_mels, f_min=cfg.f_min, f_max=cfg.f_max, power=2.0)
    def forward(self, wave): return torch.log(self.mel(wave).clamp_min(1e-10))


class MFCC(nn.Module):
    """MFCC alternative with the same analysis window and Mel-band configuration."""
    def __init__(self, cfg, n_mfcc=13):
        super().__init__()
        self.mfcc = torchaudio.transforms.MFCC(sample_rate=cfg.sample_rate, n_mfcc=n_mfcc,
            melkwargs={"n_fft": cfg.n_fft, "win_length": cfg.win_length,
                       "hop_length": cfg.hop_length, "n_mels": cfg.n_mels,
                       "f_min": cfg.f_min, "f_max": cfg.f_max, "power": 2.0})
    def forward(self, wave): return self.mfcc(wave)


class SmallCNN(nn.Module):
    def __init__(self, n=3):
        super().__init__(); self.net = nn.Sequential(nn.Conv2d(1,16,3,padding=1),nn.BatchNorm2d(16),nn.ReLU6(),nn.MaxPool2d(2),nn.Conv2d(16,32,3,padding=1),nn.BatchNorm2d(32),nn.ReLU6(),nn.MaxPool2d(2),nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(32,n))
    def forward(self, x): return self.net(x)


class DSBlock(nn.Module):
    def __init__(self, inp, out, stride=1):
        super().__init__(); self.net = nn.Sequential(nn.Conv2d(inp,inp,3,stride,1,groups=inp,bias=False),nn.BatchNorm2d(inp),nn.ReLU6(inplace=True),nn.Conv2d(inp,out,1,bias=False),nn.BatchNorm2d(out),nn.ReLU6(inplace=True))
    def forward(self,x): return self.net(x)


class DSCNN(nn.Module):
    def __init__(self, variant="small", n=3):
        super().__init__(); specs={"tiny":(12,[16,24,32]),"small":(16,[24,40,64]),"medium":(20,[32,56,80]),"high":(24,[40,72,112])}; stem, widths=specs[variant]
        layers=[nn.Conv2d(1,stem,3,2,1,bias=False),nn.BatchNorm2d(stem),nn.ReLU6(inplace=True)]; inp=stem
        for i,out in enumerate(widths): layers.append(DSBlock(inp,out,2 if i == 1 else 1)); inp=out
        self.net=nn.Sequential(*layers,nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(inp,n)); self.variant=variant
    def forward(self,x): return self.net(x)


def count_parameters(model): return sum(p.numel() for p in model.parameters() if p.requires_grad)
def model_kib(model): return sum(p.numel()*p.element_size() for p in model.state_dict().values()) / 1024


def _epoch(model, extractor, loader, loss_fn, device, optimizer=None):
    train = optimizer is not None; model.train(train); extractor.eval(); losses=[]; pred=[]; target=[]
    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for wave, y, _ in loader:
            wave,y=wave.to(device),y.to(device); logits=model(extractor(wave)); loss=loss_fn(logits,y)
            if train: optimizer.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.); optimizer.step()
            losses.append(loss.item()); pred.extend(logits.argmax(1).cpu().tolist()); target.extend(y.cpu().tolist())
    return {"loss":float(np.mean(losses)), "accuracy":accuracy_score(target,pred), "f1":f1_score(target,pred,average="macro",zero_division=0)}


def train_model(name, model, train, val, cfg, device, paths, feature="logmel", train_frame=None, noise_paths=None):
    extractor=(LogMel(cfg) if feature == "logmel" else MFCC(cfg)).to(device); model=model.to(device); train_frame = train if train_frame is None else train_frame; counts=train_frame.class_id.value_counts().reindex(range(3),fill_value=0).values
    weights=torch.tensor(counts.sum()/(len(counts)*counts),dtype=torch.float32,device=device)
    # Weighting is useful only when the observed distribution is meaningfully uneven.
    use_weights = counts.max() / max(counts.min(), 1) >= 1.5
    print("Class counts:", counts, "class weights:", weights.cpu().numpy() if use_weights else "not used")
    loss_fn=nn.CrossEntropyLoss(weight=weights if use_weights else None); opt=torch.optim.AdamW(model.parameters(),lr=cfg.lr,weight_decay=cfg.weight_decay)
    sched=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode="max",factor=.5,patience=3); loaders=[DataLoader(KWSDataset(x,cfg,training=(i==0),noise_paths=noise_paths if i == 0 else None),batch_size=cfg.batch_size,shuffle=(i==0),num_workers=cfg.num_workers) for i,x in enumerate((train,val))]
    history=[]; best=-1.; stale=0; checkpoint=paths["models"] / f"best_{name}.pt"
    for epoch in range(1,cfg.epochs+1):
        tr=_epoch(model,extractor,loaders[0],loss_fn,device,opt); va=_epoch(model,extractor,loaders[1],loss_fn,device); row={"epoch":epoch,**{f"train_{k}":v for k,v in tr.items()},**{f"val_{k}":v for k,v in va.items()},"lr":opt.param_groups[0]["lr"]}; history.append(row); sched.step(va["f1"])
        if va["f1"] > best + 1e-5: best=va["f1"]; stale=0; torch.save({"model":model.state_dict(),"config":asdict(cfg),"variant":name},checkpoint)
        else: stale += 1
        print(f"{name} {epoch:02d}: val F1={va['f1']:.3f}, acc={va['accuracy']:.3f}")
        if stale >= cfg.patience: print("Early stopping."); break
    model.load_state_dict(torch.load(checkpoint,map_location=device)["model"]); hist=pd.DataFrame(history); hist.to_csv(paths["metrics"] / f"{name}_history.csv",index=False)
    return model, extractor, hist, checkpoint


def wakeword_metrics(y, target_probability, threshold):
    """Binary Hello ISRO metrics; valid for validation selection or frozen-test use."""
    truth=np.asarray(y)==0; hit=np.asarray(target_probability)>=threshold
    tp=int((hit & truth).sum()); fp=int((hit & ~truth).sum()); fn=int((~hit & truth).sum()); tn=int((~hit & ~truth).sum())
    precision=tp/max(tp+fp,1); recall=tp/max(tp+fn,1)
    return dict(threshold=float(threshold), TP=tp, FP=fp, FN=fn, TN=tn, precision=precision,
        recall=recall, f1=2*precision*recall/max(precision+recall,1e-12), FPR=fp/max(fp+tn,1),
        FNR=fn/max(fn+tp,1), specificity=tn/max(tn+fp,1))


def predict(model, extractor, frame, cfg, device, robustness=None):
    loader=DataLoader(KWSDataset(frame,cfg,robustness=robustness),batch_size=cfg.batch_size,shuffle=False,num_workers=cfg.num_workers); model.eval(); extractor.eval(); probs=[]; target=[]; names=[]
    with torch.no_grad():
        for wave,y,p in loader: probs.append(torch.softmax(model(extractor(wave.to(device))),1).cpu().numpy()); target.extend(y.tolist()); names.extend(p)
    probs=np.concatenate(probs); return np.asarray(target), probs.argmax(1), probs, names


def evaluate(name, model, extractor, frame, cfg, device, paths):
    y,p,prob,names=predict(model,extractor,frame,cfg,device); report=classification_report(y,p,labels=range(3),target_names=LABELS,output_dict=True,zero_division=0); cm=confusion_matrix(y,p,labels=range(3))
    pd.DataFrame(report).T.to_csv(paths["reports"] / f"{name}_classification_report.csv"); pd.DataFrame({"path":names,"true":y,"pred":p,"target_probability":prob[:,0]}).to_csv(paths["reports"] / f"{name}_predictions.csv",index=False)
    plt.figure(figsize=(6,5)); sns.heatmap(cm,annot=True,fmt="d",cmap="Blues",xticklabels=LABELS,yticklabels=LABELS); plt.xlabel("Predicted"); plt.ylabel("True"); plt.tight_layout(); plt.savefig(paths["plots"] / f"{name}_confusion_matrix.png",dpi=150); plt.show()
    return {"name":name,"accuracy":accuracy_score(y,p),"macro_f1":f1_score(y,p,average="macro",zero_division=0),"parameters":count_parameters(model),"model_kib":model_kib(model),"target_precision":report["Hello ISRO"]["precision"],"target_recall":report["Hello ISRO"]["recall"]}, (y,p,prob,names,cm,report)


def threshold_analysis(y, probabilities, paths):
    truth=(np.asarray(y)==0); scores=probabilities[:,0]; rows=[]
    for th in [.50,.60,.70,.80,.90]:
        hit=scores >= th; tp=(hit&truth).sum(); fp=(hit&~truth).sum(); fn=(~hit&truth).sum(); tn=(~hit&~truth).sum(); prec=tp/max(tp+fp,1); rec=tp/max(tp+fn,1)
        rows.append(dict(threshold=th,true_positives=int(tp),false_positives=int(fp),false_negatives=int(fn),true_negatives=int(tn),precision=prec,recall=rec,f1=2*prec*rec/max(prec+rec,1e-12),false_positive_rate=fp/max(fp+tn,1),false_negative_rate=fn/max(fn+tp,1)))
    out=pd.DataFrame(rows); out.to_csv(paths["metrics"] / "threshold_analysis.csv",index=False); best=out.sort_values(["f1","false_positive_rate"],ascending=[False,True]).iloc[0]
    return out, best


def temporal_smoothing(probabilities, y, threshold, window=3, required=2, cooldown=10):
    """Order-dependent stream simulation. Treat results as indicative only for this clip dataset."""
    score=probabilities[:,0]; smooth=pd.Series(score).rolling(window, min_periods=1).mean().to_numpy(); events=[]; run=0; cool=0
    for s in smooth:
        run=run+1 if s >= threshold else 0
        if cool: cool-=1; events.append(False)
        elif run >= required: events.append(True); cool=cooldown; run=0
        else: events.append(False)
    events=np.array(events); neg=np.asarray(y)!=0
    return {"events":int(events.sum()),"false_activations":int((events&neg).sum()),"target_events":int((events&~neg).sum()),"note":"Clip ordering is not a real continuous stream; use this as decision-logic simulation."}


def apply_robustness(wave,cfg,kind):
    if kind=="noise": return (wave+torch.randn_like(wave)*.02).clamp(-1,1)
    if kind=="low_gain": return wave*.35
    if kind=="time_shift": return torch.roll(wave,int(.08*cfg.sample_rate),-1)
    if kind=="reverb": return (wave+F.pad(wave[...,:-int(.02*cfg.sample_rate)],(int(.02*cfg.sample_rate),0))*.18).clamp(-1,1)
    raise ValueError(kind)


def robustness_report(model, extractor, test, cfg, device, paths):
    rows=[]
    for condition in ["original","noise","low_gain","time_shift","reverb"]:
        y,p,_,_=predict(model,extractor,test,cfg,device,None if condition=="original" else condition)
        rows.append({"condition":condition,"accuracy":accuracy_score(y,p),"macro_f1":f1_score(y,p,average="macro",zero_division=0),"target_recall":precision_recall_fscore_support(y,p,labels=[0],zero_division=0)[1][0]})
    out=pd.DataFrame(rows); out.to_csv(paths["metrics"] / "robustness_results.csv",index=False); return out


def plot_history(history, paths, name="selected_dscnn"):
    fig,axes=plt.subplots(1,3,figsize=(15,4))
    for ax,key,title in zip(axes,["loss","accuracy","f1"],["Loss","Accuracy","Macro F1"]):
        for split in ("train","val"):
            col=f"{split}_{key}"
            if col in history: ax.plot(history.epoch,history[col],label=split)
        ax.set_title(title); ax.legend(); ax.grid(alpha=.25)
    fig.tight_layout(); fig.savefig(paths["plots"] / f"{name}_training_curves.png",dpi=150); plt.show()


def plot_errors(frame, y, pred, probs, cfg, paths, limit=8):
    errors=np.where(np.asarray(y)!=np.asarray(pred))[0][:limit]
    rows=[]
    for j,i in enumerate(errors):
        wave=load_standardized(frame.iloc[i].path,cfg).squeeze().numpy(); mel=LogMel(cfg)(torch.tensor(wave)[None,None]).squeeze().numpy()
        fig,ax=plt.subplots(2,1,figsize=(9,4)); ax[0].plot(wave); ax[0].set_title(f"true={LABELS[y[i]]}; predicted={LABELS[pred[i]]}; P(Hello ISRO)={probs[i,0]:.3f}"); ax[1].imshow(mel,aspect="auto",origin="lower"); fig.tight_layout(); file=paths["plots"]/f"error_{j:02d}.png"; fig.savefig(file,dpi=150); plt.show(); rows.append({"path":frame.iloc[i].path,"true":LABELS[y[i]],"predicted":LABELS[pred[i]],"target_confidence":float(probs[i,0]),"plot":str(file)})
    pd.DataFrame(rows).to_csv(paths["reports"] / "error_analysis.csv",index=False); return pd.DataFrame(rows)


def predict_audio(path, model, extractor, cfg, device, threshold):
    wave=load_standardized(path,cfg).unsqueeze(0).to(device); model.eval(); extractor.eval()
    with torch.no_grad(): prob=torch.softmax(model(extractor(wave)),1)[0].cpu().numpy()
    return {"predicted_label":LABELS[int(prob.argmax())],"wake_word_detected":bool(prob[0]>=threshold),"target_confidence":float(prob[0]),"probabilities":dict(zip(LABELS,map(float,prob)))}


def export_model_to_tflite(model, extractor, cfg, paths, name="dscnn_high_mfcc", sample_df=None):
    """Export trained PyTorch model to TFLite (FP32, FP16, and INT8 quantized)."""
    import subprocess, sys
    import tensorflow as tf
    if hasattr(sys.stdout, 'reconfigure'):
        try: sys.stdout.reconfigure(encoding='utf-8')
        except Exception: pass

    model_eval = model.to("cpu").eval()
    extractor_eval = extractor.to("cpu").eval()
    dummy_wave = torch.randn(1, 1, cfg.num_samples)
    with torch.no_grad():
        dummy_features = extractor_eval(dummy_wave)

    models_dir = Path(paths["models"])
    onnx_path = models_dir / f"{name}.onnx"
    tflite_dir = models_dir / f"{name}_tflite"

    # Export ONNX graph using classic TorchScript exporter
    torch.onnx.export(
        model_eval, dummy_features, str(onnx_path),
        export_params=True, opset_version=14, do_constant_folding=True,
        input_names=["input_features"], output_names=["logits"],
        dynamo=False
    )

    # Convert ONNX to TFLite using onnx2tf
    cmd = [sys.executable, "-m", "onnx2tf", "-i", str(onnx_path), "-o", str(tflite_dir), "--non_verbose"]
    subprocess.run(cmd, check=True)

    fp32_path = models_dir / f"{name}_float32.tflite"
    fp16_path = models_dir / f"{name}_float16.tflite"
    int8_path = models_dir / f"{name}_int8.tflite"

    if (tflite_dir / f"{name}_float32.tflite").exists():
        shutil.copy2(tflite_dir / f"{name}_float32.tflite", fp32_path)
    elif list(tflite_dir.glob("*_float32.tflite")):
        shutil.copy2(list(tflite_dir.glob("*_float32.tflite"))[0], fp32_path)

    if (tflite_dir / f"{name}_float16.tflite").exists():
        shutil.copy2(tflite_dir / f"{name}_float16.tflite", fp16_path)
    elif list(tflite_dir.glob("*_float16.tflite")):
        shutil.copy2(list(tflite_dir.glob("*_float16.tflite"))[0], fp16_path)

    # Export INT8 Quantized model if sample_df provided
    if sample_df is not None and not sample_df.empty:
        try:
            int8_converter = tf.lite.TFLiteConverter.from_saved_model(str(tflite_dir))
            int8_converter.optimizations = [tf.lite.Optimize.DEFAULT]

            def representative_data_gen():
                count = 0
                for _, row in sample_df.iterrows():
                    if count >= 100: break
                    w = load_standardized(row.path, cfg).unsqueeze(0)
                    with torch.no_grad():
                        feat = extractor_eval(w).numpy().astype(np.float32)
                    input_shape = int8_converter.target_spec.supported_ops
                    if feat.shape != (1, 13, 101, 1):
                        feat = np.transpose(feat, (0, 2, 3, 1))
                    yield [feat]
                    count += 1

            int8_converter.representative_dataset = representative_data_gen
            int8_tflite = int8_converter.convert()
            int8_path.write_bytes(int8_tflite)
        except Exception as err:
            print(f"INT8 quantization info: {err}")


    # Remove temporary conversion folder and ONNX file
    shutil.rmtree(tflite_dir, ignore_errors=True)
    if onnx_path.exists(): onnx_path.unlink()

    # Generate C Array header for microcontrollers (ESP32-S3)
    c_header_path = models_dir / f"model_data_{name}_int8.h"
    target_tflite = int8_path if int8_path.exists() else (fp32_path if fp32_path.exists() else None)
    if target_tflite and target_tflite.exists():
        try:
            from convert_tflite_to_c import tflite_to_c_array
            default_header = models_dir / "model_data.h"
            tflite_to_c_array(target_tflite, default_header, array_name="g_model", alignment=16)
        except Exception as c_err:
            print(f"C header export notice: {c_err}")

    results = {}
    for label, path in [("float32", fp32_path), ("float16", fp16_path), ("int8", int8_path)]:
        if path.exists():
            results[label] = {
                "path": str(path),
                "size_kib": float(path.stat().st_size / 1024)
            }
    if (models_dir / "model_data.h").exists():
        results["c_header"] = {
            "path": str(models_dir / "model_data.h"),
            "size_kib": float((models_dir / "model_data.h").stat().st_size / 1024)
        }
    return results


def predict_tflite_audio(path, tflite_path, extractor, cfg, threshold):
    """Single-file audio inference using TFLite interpreter."""
    import tensorflow as tf
    wave = load_standardized(path, cfg).unsqueeze(0)
    extractor_eval = extractor.to("cpu").eval()
    with torch.no_grad():
        feat = extractor_eval(wave).numpy().astype(np.float32)

    interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    expected_shape = input_details[0]["shape"]
    if list(feat.shape) != list(expected_shape):
        if list(np.transpose(feat, (0, 2, 3, 1)).shape) == list(expected_shape):
            feat = np.transpose(feat, (0, 2, 3, 1))

    interpreter.set_tensor(input_details[0]["index"], feat)
    interpreter.invoke()
    logits = interpreter.get_tensor(output_details[0]["index"])

    # Softmax probabilities
    exp_logits = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
    prob = (exp_logits / np.sum(exp_logits, axis=-1, keepdims=True))[0]

    return {
        "predicted_label": LABELS[int(prob.argmax())],
        "wake_word_detected": bool(prob[0] >= threshold),
        "target_confidence": float(prob[0]),
        "probabilities": dict(zip(LABELS, map(float, prob)))
    }

