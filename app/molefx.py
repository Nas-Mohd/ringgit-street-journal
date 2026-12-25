"""
MoLE FX model package: the Hugging Face layout, loading, inference and the monthly index.

This file has no imports from the research repo, so it can be copied as-is into a Hugging Face
Space or a Kaggle notebook. The training notebook uses `save_head` + `write_config` to write the
layout below; the demo app uses `MoleFX.load` to read it back.

Model repo layout (format "molefx-heads", version 1)
----------------------------------------------------
    molefx_config.json            manifest (below)
    adapters/<slug>/              one PEFT LoRA adapter per aspect head, written by
        adapter_config.json       PeftModel.save_pretrained; modules_to_save = classifier + head
        adapter_model.safetensors
    README.md                     model card (`model_card(config)` writes a starting point)

molefx_config.json
    format, format_version
    backbone            HF id or local path of the frozen encoder ("tabularisai/ModernFinBERT")
    backbone_revision   optional commit hash
    max_length          tokenizer truncation length used in training (64)
    labels              ["ABSTAIN", "POSITIVE", "NEGATIVE", "NEUTRAL"]  (index = class id)
    polarity            one line stating the anchor (POSITIVE = ringgit strengthens)
    aspects             list, in head order, of
                          {slug, name, description, adapter: "adapters/<slug>",
                           prior: [4 floats], temperature: float}
                        prior = class shares of the aspect's real training labels (logit
                        adjustment, D13); temperature = fitted on validation for the
                        natural-prior probabilities.
    decision_rule       "balanced" (argmax of raw logits; the rule Macro-F1 was measured with)
    training, metrics   free-form dicts shown in the app (data, split, seeds; test scores)

Decision rules
    balanced  label = argmax f(x); probabilities = softmax(f(x)).
    natural   probabilities = softmax((f(x) + log prior) / temperature); label = argmax of those.
              Closer to real-world class frequencies; use it when counting labels.

A second backend loads the TF-IDF + logistic-regression baseline from a joblib file with the
same manifest, so the app can be tried before the LoRA model exists.
"""
import json
import os

import numpy as np
import pandas as pd

FORMAT = "molefx-heads"
FORMAT_VERSION = 1
LABELS = ["ABSTAIN", "POSITIVE", "NEGATIVE", "NEUTRAL"]
CONFIG_FILE = "molefx_config.json"


# ----------------------------------------------------------------------------- writing (training side)

def save_head(peft_model, out_dir, slug):
    """Save one trained aspect head (a PeftModel) into <out_dir>/adapters/<slug>/."""
    path = os.path.join(out_dir, "adapters", slug)
    peft_model.save_pretrained(path)
    return path


def write_config(out_dir, aspects, backbone="tabularisai/ModernFinBERT", max_length=64,
                 polarity="POSITIVE = the ringgit strengthens (USD/MYR falls); NEGATIVE = the "
                          "ringgit weakens (USD/MYR rises).",
                 decision_rule="balanced", backbone_revision=None, training=None, metrics=None):
    """aspects: list of {slug, name, description, prior: [4], temperature} in head order."""
    for a in aspects:
        assert len(a["prior"]) == 4 and abs(sum(a["prior"]) - 1) < 1e-3, a["slug"]
        a.setdefault("adapter", f"adapters/{a['slug']}")
        a.setdefault("temperature", 1.0)
    cfg = {"format": FORMAT, "format_version": FORMAT_VERSION, "backbone": backbone,
           "backbone_revision": backbone_revision, "max_length": max_length, "labels": LABELS,
           "polarity": polarity, "aspects": aspects, "decision_rule": decision_rule,
           "training": training or {}, "metrics": metrics or {}}
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, CONFIG_FILE), "w") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)
    return cfg


def model_card(cfg):
    """A starting README.md for the Hugging Face repo. Edit before publishing."""
    rows = "\n".join(f"| {a['slug']} | {a['name']} | {a['description']} |" for a in cfg["aspects"])
    m = cfg.get("metrics") or {}
    mlines = "\n".join(f"- {k}: {v}" for k, v in m.items()) or "- (add test metrics)"
    return f"""---
base_model: {cfg['backbone']}
library_name: peft
pipeline_tag: text-classification
language: en
tags: [finance, aspect-based-sentiment, forex, ringgit, lora]
---

# MoLE FX aspect heads

Seven LoRA heads on a frozen `{cfg['backbone']}`. Each head labels a financial headline for one
macroeconomic aspect as ABSTAIN / POSITIVE / NEGATIVE / NEUTRAL. {cfg['polarity']}

| slug | aspect | scope |
|---|---|---|
{rows}

## Use

Load with `molefx.py` from the project repo (`MoleFX.load("<this repo id>")`) or run the demo app
with this repo id. Package format: `{FORMAT}` v{FORMAT_VERSION} (see `molefx_config.json`).

## Training

Weak labels from an LLM-annotator ensemble; heads trained on headlines published 2020-01 to
2023-08, validated on 2023-09..12, tested on 2024-25. Details: `molefx_config.json` → training.

## Metrics

{mlines}

## Limits

Labels are LLM weak labels, not expert annotations. Trained on English news headlines; other
text types (long articles, social media) were not evaluated.
"""


# ----------------------------------------------------------------------------- loading

def _resolve(source, token=None):
    """-> ("lora" | "baseline", local path)."""
    src = str(source).strip()
    if src.endswith(".joblib") and os.path.exists(src):
        return "baseline", src
    if os.path.isdir(src):
        if os.path.exists(os.path.join(src, CONFIG_FILE)):
            return "lora", src
        raise FileNotFoundError(f"{src} has no {CONFIG_FILE}")
    if os.path.exists(src):
        raise ValueError(f"{src} is not a model folder or a .joblib baseline")
    from huggingface_hub import snapshot_download
    path = snapshot_download(src, token=token,
                             allow_patterns=[CONFIG_FILE, "adapters/*", "adapters/**", "README.md"])
    if not os.path.exists(os.path.join(path, CONFIG_FILE)):
        raise FileNotFoundError(f"Hugging Face repo {src} has no {CONFIG_FILE}; is it a MoLE FX model?")
    return "lora", path


def _device(pref=None):
    import torch
    pref = pref or os.environ.get("MOLEFX_DEVICE")
    if pref:
        return pref
    return "cuda" if torch.cuda.is_available() else "cpu"


class MoleFX:
    """One loaded model: `predict` returns per-headline, per-aspect labels and probabilities."""

    def __init__(self, cfg, backend, source):
        self.cfg = cfg
        self.backend = backend
        self.source = source
        self.aspects = cfg["aspects"]
        self.labels = cfg["labels"]

    @classmethod
    def load(cls, source, device=None, token=None):
        kind, path = _resolve(source, token)
        if kind == "baseline":
            import joblib
            obj = joblib.load(path)
            return cls(obj["config"], _BaselineBackend(obj), source)
        with open(os.path.join(path, CONFIG_FILE)) as f:
            cfg = json.load(f)
        if cfg.get("format") != FORMAT or cfg.get("format_version", 0) > FORMAT_VERSION:
            raise ValueError(f"unsupported model format {cfg.get('format')} v{cfg.get('format_version')}")
        return cls(cfg, _LoraBackend(cfg, path, _device(device), token), source)

    def logits(self, headlines, batch_size=32, progress=None):
        """Raw (balanced) logits, shape (n, n_aspects, 4)."""
        return self.backend.logits(list(headlines), batch_size, progress)

    def predict(self, headlines, rule=None, batch_size=32, progress=None):
        """-> (labels int array (n, A), probs float array (n, A, 4))."""
        rule = rule or self.cfg.get("decision_rule", "balanced")
        z = self.logits(headlines, batch_size, progress)
        if rule == "natural":
            prior = np.array([a["prior"] for a in self.aspects], dtype=np.float64)
            temp = np.array([a.get("temperature", 1.0) for a in self.aspects], dtype=np.float64)
            z = (z + np.log(np.clip(prior, 1e-12, None))[None]) / temp[None, :, None]
        z = z - z.max(-1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(-1, keepdims=True)
        return p.argmax(-1), p

    def predict_frame(self, headlines, rule=None, batch_size=32, progress=None):
        """One row per headline: label name + probability of that label, per aspect slug."""
        lab, p = self.predict(headlines, rule, batch_size, progress)
        out = {"headline": list(headlines)}
        for j, a in enumerate(self.aspects):
            out[a["slug"]] = [self.labels[k] for k in lab[:, j]]
            out[f"{a['slug']}_p"] = p[np.arange(len(lab)), j, lab[:, j]].round(3)
        return pd.DataFrame(out)


class _LoraBackend:
    def __init__(self, cfg, path, device, token=None):
        import torch
        from peft import PeftModel
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        from transformers.utils import logging as hf_logging
        # The 3-class backbone classifier is replaced by each adapter's 4-class one; the
        # size-mismatch report transformers prints for that is expected, so keep the console quiet.
        hf_logging.set_verbosity_error()
        self.torch = torch
        self.device = device
        self.max_length = int(cfg.get("max_length", 64))
        rev = cfg.get("backbone_revision")
        self.tok = AutoTokenizer.from_pretrained(cfg["backbone"], revision=rev, token=token)
        base = AutoModelForSequenceClassification.from_pretrained(
            cfg["backbone"], revision=rev, token=token, num_labels=len(cfg["labels"]),
            ignore_mismatched_sizes=True, attn_implementation="sdpa")
        self.slugs = [a["slug"] for a in cfg["aspects"]]
        first, *rest = cfg["aspects"]
        model = PeftModel.from_pretrained(base, os.path.join(path, first["adapter"]),
                                          adapter_name=first["slug"])
        for a in rest:
            model.load_adapter(os.path.join(path, a["adapter"]), adapter_name=a["slug"])
        self.model = model.to(device).eval()

    def logits(self, headlines, batch_size, progress):
        torch = self.torch
        n, A = len(headlines), len(self.slugs)
        out = np.zeros((n, A, 4), dtype=np.float32)
        order = np.argsort([len(h) for h in headlines])  # similar lengths per batch, less padding
        batches = [order[i:i + batch_size] for i in range(0, n, batch_size)]
        steps, done = len(batches) * A, 0
        with torch.inference_mode():
            for j, slug in enumerate(self.slugs):
                # LoRA sits inside the encoder, so each head needs its own forward pass.
                self.model.set_adapter(slug)
                for idx in batches:
                    enc = self.tok([headlines[i] for i in idx], padding=True, truncation=True,
                                   max_length=self.max_length, return_tensors="pt").to(self.device)
                    out[idx, j] = self.model(**enc).logits.float().cpu().numpy()
                    done += 1
                    if progress:
                        progress(done / steps)
        return out


class _BaselineBackend:
    def __init__(self, obj):
        self.vec = obj["vectorizer"]
        self.models = obj["models"]  # slug -> fitted LogisticRegression (classes 0..3)
        self.slugs = [a["slug"] for a in obj["config"]["aspects"]]

    def logits(self, headlines, batch_size, progress):
        X = self.vec.transform(headlines)
        out = np.stack([self.models[s].decision_function(X) for s in self.slugs], axis=1)
        if progress:
            progress(1.0)
        return out.astype(np.float32)


# ----------------------------------------------------------------------------- monthly index (spec §4.2)

def monthly_index(dates, labels, aspects, label_names=LABELS):
    """S_{a,n} = (POS - NEG) / (POS + NEU + NEG) per aspect and month; 0 when no relevant
    headline. Hard counts of predicted labels, as in the spec. -> long DataFrame."""
    d = pd.to_datetime(pd.Series(dates), errors="coerce", utc=True)
    month = d.dt.tz_localize(None).dt.to_period("M").astype(str)
    pos, neg, neu = (label_names.index(x) for x in ("POSITIVE", "NEGATIVE", "NEUTRAL"))
    rows = []
    valid = d.notna().to_numpy()
    for j, a in enumerate(aspects):
        df = pd.DataFrame({"month": month[valid].to_numpy(), "y": np.asarray(labels)[valid, j]})
        for m, g in df.groupby("month"):
            P, N, U = (g.y == pos).sum(), (g.y == neg).sum(), (g.y == neu).sum()
            tot = P + N + U
            rows.append({"month": m, "aspect": a["name"], "S": (P - N) / tot if tot else 0.0,
                         "relevant": int(tot), "positive": int(P), "negative": int(N),
                         "neutral": int(U), "headlines": len(g)})
    return pd.DataFrame(rows)
