#!/usr/bin/env python3
"""Build and execute the concise module-scale WLASL-to-SgSL assignment notebook."""

from __future__ import annotations

import argparse
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient


def md(value: str): return nbf.v4.new_markdown_cell(value.strip())
def code(value: str): return nbf.v4.new_code_cell(value.strip())


def build() -> nbf.NotebookNode:
    notebook = nbf.v4.new_notebook()
    notebook["metadata"]["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    notebook["metadata"]["language_info"] = {"name": "python", "version": "3"}
    notebook["cells"] = [
        md(r"""
# 35-Class WLASL → SgSL Transfer Feasibility Baseline

## Research purpose

This notebook asks whether visual knowledge learned from **American Sign Language (ASL)** transfers directly to **Singapore Sign Language (SgSL)**. A pose-sequence classifier is trained to choose among 35 isolated-word labels using WLASL ASL examples only. The trained model is then frozen and given one meaning-matched SgSL Sign Bank demonstration for each label. This second evaluation is **zero-shot**: no SgSL video is used to fit the model, choose its features, select a checkpoint, or adjust a threshold.

The shared English word is only a semantic class label. For example, both datasets may contain the concept *apple*, while the ASL and SgSL signs for that concept may differ in handshape, location, orientation, or movement. The experiment therefore tests whether an ASL visual classifier recognises the SgSL form of the same meaning; it does not assume that the two sign forms are identical.

The logic has two stages:

1. **Establish source competence:** the model must first recognise held-out WLASL clips from signers excluded from training. Otherwise, failure on SgSL could simply mean that the ASL classifier never learned its own source task.
2. **Measure direct transfer:** after the source model passes the registered adequacy threshold, compare its frozen performance on WLASL and SgSL. A substantial drop supports a follow-up experiment in which WLASL pretraining is adapted using a small amount of genuine SgSL data.

This is a module-scale feasibility baseline, not a translator or a signer-independent SgSL benchmark. The SgSL test contains one official canonical dictionary demonstration per class. It can reveal a preliminary transfer problem, but it cannot estimate performance across ordinary SgSL users, repeated recordings, or continuous signing.
"""),
        md(r"""
## Pre-registered hypotheses and decision rule

The vocabulary size was allowed to fall between 20 and 45 classes because the number of classes that could satisfy every media-quality and signer-disjoint split constraint was not known in advance. Selection used only file integrity, labels, signer metadata, and source-site metadata—never model predictions. The deterministic procedure found 35 jointly feasible classes before training began.

**Top-1 accuracy** counts a prediction as correct only when the highest-scoring class is the true label. **Top-3 accuracy** counts it as correct when the true label appears among the three highest-scoring classes. With 35 balanced classes, uniform random prediction would average 2.86% top-1 and 8.57% top-3.

| Rule | Interpretation |
|---|---|
| WLASL test top-1 < 70% | Source model inadequate; SgSL result is exploratory and feasibility remains inconclusive |
| WLASL ≥ 70% and SgSL ≥ 80% | Strong direct compatibility; adaptation motivation is weakened |
| WLASL ≥ 70%, SgSL < 80%, and gap ≥ 15 points | Meaningful transfer failure; SgSL adaptation is justified |
| WLASL ≥ 70%, SgSL < 80%, and gap < 15 points | Limited evidence |

These thresholds are operational rules chosen for this module experiment, not universal standards for sign-language recognition. The 70% WLASL rule prevents a weak source model from being used as evidence of cross-language failure; the 15-point rule requires a practically visible transfer drop. Only WLASL validation results select the representation, training duration, and checkpoints. WLASL test and SgSL predictions are not consulted until those choices are frozen, which reduces the risk of choosing a model merely because it supports the desired conclusion.
"""),
        md(r"""
## Dataset provenance: what each resource contributes

| Resource | What it supplies | Role here |
|---|---|---|
| [WLASL v0.3](https://dxli94.github.io/WLASL/) | A JSON catalogue of isolated ASL words, including each record's English gloss, video ID, signer ID, original source website, URL and person bounding box | Supplies the authoritative labels and metadata used to construct ASL train, validation and test partitions |
| Kaggle processed WLASL mirror | 11,980 locally available MP4 files whose filenames are WLASL video IDs | Supplies the actual ASL pixels. Each MP4 is joined to the official WLASL JSON by video ID, so the mirror provides media while WLASL provides its meaning and provenance |
| [NTU/SADeaf SgSL Sign Bank](https://blogs.ntu.edu.sg/sgslsignbank/) | Official SgSL dictionary entries, descriptions, variants and demonstration videos | Supplies one authorised primary SgSL demonstration per selected English meaning for the zero-shot target test |
| SignVerse-2M | Pose/keypoint sequences cut from continuous signed segments and paired mainly with subtitle text | Excluded because subtitle sentences do not provide verified start/end boundaries and isolated word labels for the 35 signs required by this classifier |

In WLASL, a **gloss** is the English word used as the class name; it is not a claim that the ASL sign is an English gesture. The Kaggle files are therefore not a separate training dataset with independently invented labels: they are surviving copies of videos indexed by WLASL, and the official WLASL metadata tells the experiment what each numbered file represents.

The model's WLASL visual inputs come only from those matched Kaggle-hosted MP4s, while its SgSL inputs come only from the Sign Bank. Matching an English label aligns the intended **meaning**, not the physical sign form. Whether the physical ASL representation transfers to SgSL is the quantity being measured.
"""),
        code(r"""
from pathlib import Path
import csv, json, os
import numpy as np
import pandas as pd
os.environ.setdefault('MPLCONFIGDIR', str((Path.cwd() / 'baseline/asl_to_signbank_module_v3/.mplconfig').resolve()))
import matplotlib.pyplot as plt
from IPython.display import display, Video, Markdown

ROOT = Path('baseline/asl_to_signbank_module_v3')
META, RESULTS = ROOT/'metadata', ROOT/'results'
source = pd.read_csv(META/'source_manifest.csv')
target = pd.read_csv(META/'target_manifest.csv')
quality = pd.read_csv(META/'media_quality_audit.csv')
selected = pd.read_csv(META/'selected_classes.csv')
selection = json.loads((META/'selection_summary.json').read_text())
metrics = json.loads((RESULTS/'metrics.json').read_text())
verification = json.loads((ROOT/'verification.json').read_text())
video_assets = pd.read_csv(META/'notebook_video_assets.csv')
print('Loaded frozen manifests and saved model results.')
"""),
        md(r"""
## Data funnel and pre-training audit

### Step 1 — Find words available in both resources

The official WLASL v0.3 metadata lists 21,083 historical ASL video records. Many original website links are no longer available, but the local Kaggle WLASL mirror preserves 11,980 of those MP4 files.

We compared the English vocabulary labels in WLASL with the official entry names in the SgSL Sign Bank. Labels were normalised only for matching—for example, “Help (Verb)” became “help”. This produced **775 shared English labels**, called *meaning overlaps*. An overlap means that both resources contain an entry for the same English concept, such as “apple”; it does **not** mean that ASL and SgSL use the same handshape or movement. Testing whether those sign forms transfer is the purpose of this baseline.

### Step 2 — Keep words with enough usable source data

A shared label became one of the **51 initial candidate classes** only when all of the following were verified before training:

1. At least 10 corresponding WLASL MP4 files existed locally and passed the initial readability check.
2. Those WLASL records represented at least 8 annotated signer IDs.
3. They came from at least 4 original source websites, reducing dependence on one recording style.
4. The matching SgSL Sign Bank entry page was live.
5. Its primary Sign Bank demonstration was reachable and downloadable for the authorised project.

Across these 51 words, the local mirror supplied **569 candidate WLASL files**. This was the pool examined before the final class selection and train/validation/test split. The initial check confirmed that a file could be opened; the stricter audit below decoded every frame and therefore found damage that a basic check could miss.

### Step 3 — Remove damaged and repeated files

Every candidate MP4 was opened and decoded frame by frame. We excluded **13 truncated or damaged videos** because incomplete frames would produce unreliable landmarks. We also compared file hashes and short visual fingerprints so the same performance could not appear more than once and leak across splits:

- **21 same-label visual near-duplicates:** keep one representative and exclude the repeated copy.
- **4 same-label exact duplicates:** keep one byte-identical copy.
- **2 exact cross-label conflicts:** quarantine both because identical video bytes had been assigned different word labels.

Visual near-duplicate matching was intentionally applied only between videos carrying the **same label**. Videos from different words often share the same signer and studio background, so comparing perceptual hashes across labels produced false matches. After these checks, **529 of 569 candidate WLASL files remained usable**. The deterministic split algorithm then selected the largest feasible, signer-disjoint vocabulary: 35 classes.
"""),
        code(r"""
funnel = pd.DataFrame({
    'stage': ['WLASL historical metadata instances','local Kaggle WLASL videos (all classes)',
              'unambiguous WLASL–Sign Bank overlaps','metadata-qualified/live-media candidates',
              'candidate local files audited','usable candidate clips after quality/dedup',
              'selected classes','selected WLASL clips','SgSL zero-shot clips'],
    'count': [21083,11980,775,selection['candidate_classes'],selection['candidate_local_clips'],
              selection['usable_after_deduplication'],selection['selected_classes'],len(source),len(target)]
})
display(funnel)
display(quality['quality_status'].value_counts().rename_axis('status').to_frame('clips'))
"""),
        md(r"""
### How to interpret the funnel

The counts refer to different objects and should not be read as though 21,083 videos were gradually reduced to 35 videos. The first two counts are WLASL **records/files across all 2,000 words**. The 775 count is the number of English concepts found in both vocabularies. The 51 count is the subset of concepts with sufficient source diversity and reachable Sign Bank media. The 569 and 529 counts are actual WLASL files belonging to those 51 concepts before and after strict quality control.

Thirteen files failed strict frame-by-frame decoding, 25 repeated same-label files were removed, and two identical files carrying conflicting labels were quarantined. The remaining 529 files were not all automatically eligible for one combined experiment: signer IDs must be allocated globally, so assigning a signer to validation for one word can prevent that signer's clips from being used for training in every other word. Under all joint constraints, 35 was the largest feasible vocabulary. Those 35 classes use 368 WLASL clips in the final train, validation and test partitions; unused qualifying clips remain outside the experiment.
"""),
        md(r"""
## Deterministic vocabulary and split

A mixed-integer program is a constrained optimisation procedure: it searches possible class and signer assignments and returns a solution that obeys all stated rules. Here it first maximised how many classes could be retained and then maximised training support. Seed 42 makes tie-breaking reproducible; it was not chosen after observing accuracy.

The most important rule is **global signer separation**. A signer ID assigned to training cannot appear in validation or test for any class, and the validation and test signer sets are also disjoint. This is stricter than separating signers independently within each word and prevents the model from being rewarded for recognising a familiar person rather than a sign.

For every retained class, the program additionally required:

- at least 8 training clips from at least 6 training signer IDs;
- exactly 1 validation clip and 1 test clip, each from the globally independent signer groups;
- at least 3 original WLASL source websites across validation and test;
- no single website contributing more than half of the held-out clips; and
- every website seen in validation or test also represented in training, so a completely new website is not confused with a new signer.

These requirements interact across classes, which is why 51 individually qualified candidates produced a maximum joint solution of 35 classes. No video features, predictions, or accuracy values were used to choose the vocabulary or split.
"""),
        code(r"""
print(f"Selected vocabulary ({len(selected)} classes):")
print(', '.join(selected.normalized_gloss))
display(selected[['normalized_gloss','usable_clips','usable_signers','usable_sources']].describe().round(2))
split_summary = source.groupby('split').agg(clips=('sample_id','size'), classes=('normalized_gloss','nunique'),
                                             signers=('signer_id','nunique'), sources=('source','nunique'))
display(split_summary)
display(pd.crosstab(source['source'], source['split']))
"""),
        code(r"""
signers = {s:set(source.loc[source.split==s,'signer_id']) for s in ['train','val','test']}
assert not (signers['train'] & signers['val'] or signers['train'] & signers['test'] or signers['val'] & signers['test'])
assert source[source.split=='train'].groupby('normalized_gloss').size().min() >= 8
assert source[source.split=='train'].groupby('normalized_gloss').signer_id.nunique().min() >= 6
assert source[source.split=='val'].groupby('normalized_gloss').size().eq(1).all()
assert source[source.split=='test'].groupby('normalized_gloss').size().eq(1).all()
assert target.groupby('normalized_gloss').size().eq(1).all()
assert (target['split']=='zero_shot_test').all()
print('PASS: signer-disjoint source splits, per-class support, one target/class, and zero SgSL training leakage.')
"""),
        md(r"""
### How to read these splits

- **Training — 298 WLASL clips:** the GRU learns the visual pattern associated with each of the 35 ASL class labels. Every class contributes at least eight clips from at least six training signers.
- **Validation — 35 WLASL clips:** one clip per class from signer IDs that occur nowhere in training or test. Validation accuracy compares feature configurations and determines when training stops. These clips do not update model weights.
- **WLASL held-out test — 35 clips:** one clip per class from a third, globally disjoint signer group. This set is used once after model selection to answer whether the source ASL classifier is competent enough for the transfer comparison.
- **SgSL zero-shot target — 35 clips:** one official Sign Bank demonstration for each of the same 35 English meanings. The trained ASL classifier receives these clips without any SgSL fitting or model selection.

One validation or test clip per class does **not** mean that the model sees only one training example: learning uses 298 clips. It means that each class contributes one independent decision to each held-out score. This preserves a balanced comparison but makes per-class accuracy binary and the overall estimates statistically uncertain. Aggregate confidence intervals are therefore reported, and individual-class results are treated as descriptive examples rather than stable rankings.
"""),
        md(r"""
## Exploratory data analysis: what differs between the domains

The table and duration plots below check the composition of the actual 368 WLASL and 35 Sign Bank clips used by the experiment. Duration, source website, resolution, signer/presenter count, and recording style matter because a classifier can respond to framing and motion timing as well as to the intended sign.

The WLASL source set combines short dictionary-style recordings collected from several websites and includes annotated signer IDs. The Sign Bank target also contains short dictionary demonstrations, but it was recorded using its own presenters, cameras, backgrounds, and editing conventions. Its presenter groups are anonymous visual groupings used only to describe repeated appearances; they are not verified personal identities and must not be interpreted as signer metadata.

Consequently, the Sign Bank set has one canonical example per meaning rather than repeated samples from multiple known SgSL signers. The EDA can describe its coverage, but it cannot establish a signer-independent SgSL test.
"""),
        code(r"""
eda = pd.DataFrame({
    'domain': ['WLASL source','SgSL Sign Bank'],
    'clips': [len(source),len(target)],
    'classes': [source.normalized_gloss.nunique(),target.normalized_gloss.nunique()],
    'median_duration_s': [source.duration_s.astype(float).median(),target.duration_s.astype(float).median()],
    'presenters/signers': [source.signer_id.nunique(),target.presenter_group.nunique()]
})
display(eda.round(2))
display(target.presenter_group.value_counts().rename_axis('anonymous presenter group').to_frame('SgSL classes'))
fig, axes = plt.subplots(1,2,figsize=(10,3.5))
source.duration_s.astype(float).hist(ax=axes[0],bins=20); axes[0].set(title='WLASL duration',xlabel='seconds')
target.duration_s.astype(float).hist(ax=axes[1],bins=15); axes[1].set(title='SgSL Sign Bank duration',xlabel='seconds')
plt.tight_layout(); plt.show()
"""),
        md(r"""
### What the EDA means for interpretation

The two domains are reasonably matched at the **task level** because both show short, isolated dictionary signs, rather than subtitle-aligned sentences. They are not matched at the **recording level**. A change in image scale, camera, crop, clothing, background, frame rate, or presenter distribution is called visual **domain shift**.

For that reason, the measured WLASL-to-SgSL difference is a **cross-language plus cross-dataset transfer gap**. Different ASL and SgSL sign forms are a plausible and central explanation, but this design cannot assign the entire drop causally to language. A stronger later study would record both languages under the same protocol or obtain multiple SgSL signers and settings.
"""),
        md(r"""
### Meaning-matched raw-video example

The two clips below share the English class label *apple* but come from different sign languages and datasets. Their purpose is to make “meaning-matched” concrete: the label is shared, while the handshape, location, and motion should be inspected as separate visual forms. One pair is illustrative and is not itself used to claim that all ASL and SgSL signs differ.

For reliable playback, the displayed copies were converted to the widely supported H.264/YUV420p format and embedded inside the executed notebook. Playback therefore does not depend on the original dataset folders or older source codecs.
"""),
        code(r"""
example = 'apple'
srow = target[target.normalized_gloss==example].iloc[0]
asl_video = video_assets[(video_assets['case']==example)&(video_assets.role=='true_wlasl')].iloc[0].notebook_video
sgsl_video = video_assets[(video_assets['case']==example)&(video_assets.role=='sgsl_target')].iloc[0].notebook_video
display(Markdown(f"**WLASL/ASL — {example}**")); display(Video(asl_video, embed=True, width=360))
display(Markdown(f"**Sign Bank/SgSL — {example}**")); display(Video(sgsl_video, embed=True, width=360))
print('Sign Bank description:', srow.description)
print('Official page:', srow.page_url)
"""),
        md(r"""
## Turning videos into MediaPipe pose sequences

MediaPipe Holistic is a pretrained **landmark extractor**, not the word classifier. For each frame it estimates 33 upper/body pose points and 21 points on each hand: 75 landmarks in total. Every landmark stores horizontal position, vertical position, relative depth, and a detection-confidence value, producing 75 × 4 = 300 raw values per frame. The same fixed extractor and preprocessing rules are applied to WLASL and SgSL so that the classifier receives the same type of input from both domains.

Using landmarks instead of RGB frames makes this an appropriate lightweight baseline: it focuses on body and hand motion, trains on a small dataset, and reduces dependence on colour and background. The trade-off is that MediaPipe can miss fingers, confuse left and right hands, and discard appearance information that an RGB model might use.

Preprocessing performs the following operations:

1. **Missing detections:** zero-confidence landmarks are treated as missing, not as real points at the top-left of the image. Only short gaps of at most five frames that are bounded by valid detections are interpolated; long gaps stay missing.
2. **Spatial normalisation:** detected coordinates are centred on the shoulder midpoint and scaled by shoulder width, reducing differences caused by where a signer stands or how large they appear.
3. **Temporal normalisation:** inactive frames at the beginning and end are trimmed, then every clip is resampled to 64 time steps so the GRU receives a fixed-length sequence.
4. **Optional motion and hand detail:** frame-to-frame velocity describes movement direction and speed. Wrist-relative, palm-scaled coordinates describe handshape while reducing differences in absolute hand position and hand size.

The base representation contains 300 values per time step. Adding velocity produces 525 retained values, while adding both velocity and hand-local geometry produces the selected 651-value representation. The diagnostic below confirms that coordinates remain exactly zero wherever confidence is zero, preventing missing landmarks from becoming artificial motion.
"""),
        code(r"""
full_status = pd.read_csv(META/'landmark_full/landmark_status_all.csv')
bbox_status = pd.read_csv(META/'landmark_bbox20/landmark_status_wlasl.csv')
coverage=[]
for name,frame in [('WLASL full frame',full_status[full_status.language=='ase']),
                   ('SgSL full frame',full_status[full_status.language=='sls']),('WLASL bbox +20%',bbox_status)]:
    coverage.append({'variant':name,'clips':len(frame),
                     'pose':frame.pose_detected_fraction.mean(),'left hand':frame.left_hand_detected_fraction.mean(),
                     'right hand':frame.right_hand_detected_fraction.mean()})
display(pd.DataFrame(coverage).round(3))

from scripts.feasibility_baseline.train_module_v3_gru import preprocess
raw = np.load(source.iloc[0].landmark_file_full)['landmarks']
base, local = preprocess(raw,64)
invalid_nonzero = np.count_nonzero(base[:,:,:3][base[:,:,3]<=0])
print('Raw tensor:',raw.shape,'→ corrected global tensor:',base.shape,'hand-local tensor:',local.shape)
print('Nonzero coordinates at confidence=0 after correction:',invalid_nonzero)
assert invalid_nonzero == 0
"""),
        md(r"""
## Classifier and WLASL-only model selection

## GRU classifier and WLASL-only model selection

A gated recurrent unit (GRU) is used because a sign is a sequence: both the pose at each moment and how it changes over time are informative. “Bidirectional” means the network summarises the sequence in forward and reverse temporal order. Two GRU layers process the 64 time steps; an input projection reduces feature dimensionality, attention and max pooling combine information across time, dropout limits overfitting, and the final layer outputs one score for each of the 35 ASL classes.

Training uses class-weighted cross-entropy so classes with slightly fewer training clips are not ignored, AdamW to update parameters, and modest training-only augmentation (temporal cropping, reflection, coordinate noise, and landmark dropout) to reduce memorisation. Early stopping saves the epoch with the best WLASL validation result instead of automatically using the last epoch.

The **ablation study** below is a controlled comparison of four inputs while keeping the classifier family fixed: coordinates alone; coordinates plus velocity; coordinates plus velocity and hand-local geometry; and the same rich representation after cropping WLASL around its official person bounding box with 20% extra context. All four were compared once using seed 42 and WLASL validation only. The best configuration was frozen and trained with two additional random seeds, 7 and 1337, to check whether its result was dependent on one initialisation. No WLASL test or SgSL accuracy was used for model selection.
"""),
        code(r"""
ablation = pd.read_csv(RESULTS/'validation_ablation.csv')
display(ablation[['config','input_size','best_epoch','validation_top1','validation_top3','validation_macro_f1']].style.format({
    'validation_top1':'{:.1%}','validation_top3':'{:.1%}','validation_macro_f1':'{:.1%}'}))
print('Selected:',metrics['selected_configuration'])
display(pd.read_csv(RESULTS/'final_seed_runs.csv')[['seed','best_epoch','validation_top1','validation_top3','validation_macro_f1']])
"""),
        md(r"""
### Why the richer representation was selected

Coordinates alone reached 71.4% validation top-1. Adding velocity alone did not improve top-1, so motion differences were not sufficient by themselves on this split. Adding wrist-relative, palm-scaled hand geometry increased validation top-1 to 91.4%, suggesting that explicit relationships among the hand landmarks supplied information not captured by shoulder-normalised body coordinates.

The best validation result, 94.3%, came from the same rich representation after applying each WLASL video's official person bounding box with 20% padding. The padding keeps context around the arms and hands while reducing irrelevant margins in differently framed source videos. Sign Bank has no equivalent WLASL bounding-box annotation, so its full frames are processed as supplied; this remaining crop difference is acknowledged as a dataset-domain limitation.

Because validation contains only one clip per class, small differences between configurations are uncertain. The table is used for a transparent module-scale selection, not as proof that this representation is universally superior. The rich padded-crop configuration was frozen before viewing WLASL test or SgSL performance.
"""),
        code(r"""
fig,ax=plt.subplots(figsize=(8,4))
for seed in metrics['final_seeds']:
    history=pd.read_csv(RESULTS/f"history_{metrics['selected_configuration']}_seed_{seed}.csv")
    ax.plot(history.epoch,history.val_top1,label=f'seed {seed}')
ax.set(title='Selected configuration: WLASL validation learning curves',xlabel='epoch',ylabel='top-1',ylim=(0,1.03))
ax.axhline(.70,color='black',linestyle='--',linewidth=1,label='70% reference'); ax.legend(); plt.show()
"""),
        md(r"""
## Held-out results

The final prediction is an **ensemble**: class scores from the models trained with seeds 7, 42, and 1337 are averaged, then the highest-scoring class is selected. Averaging reduces dependence on one random weight initialisation; it does not add any SgSL training.

Evaluation follows the registered order. First, the ensemble predicts the 35 held-out WLASL clips from signer IDs absent from training and validation. Only if top-1 reaches the 70% source gate is the frozen model's SgSL score interpreted as transfer evidence. This ordering distinguishes “the model cannot recognise ASL” from “the model recognises ASL but does not transfer equally well to SgSL.”

Alongside top-1 and top-3, **macro-F1** computes F1 separately for each class and averages them so every word has equal weight. A Wilson 95% interval expresses sampling uncertainty around each accuracy estimate. Because there is only one test clip per class, all these values describe this small balanced test set rather than a population-level benchmark.
"""),
        code(r"""
w,s=metrics['wlasl_test'],metrics['sgsl_zero_shot']
display(Markdown(f'''
## Main feasibility result

- **WLASL held-out test: {w['top1']:.1%} top-1 ({w['correct']}/{w['total']} correct)**
- **SgSL zero-shot test: {s['top1']:.1%} top-1 ({s['correct']}/{s['total']} correct)**
- **Absolute transfer drop: {metrics['decision']['gap_percentage_points']:.2f} percentage points**

The WLASL score passes the registered 70% source-model gate. The SgSL score is below 80% and the drop exceeds 15 points, so the registered result supports continuing to SgSL adaptation.
'''))
"""),
        code(r"""
table=pd.DataFrame([
    {'domain':'WLASL held-out test','correct':f"{w['correct']}/{w['total']}",'top-1':w['top1'],'top-3':w['top3'],'macro-F1':w['macro_f1'],
     'top-1 Wilson 95%':f"[{w['wilson95'][0]:.1%}, {w['wilson95'][1]:.1%}]"},
    {'domain':'SgSL zero-shot target','correct':f"{s['correct']}/{s['total']}",'top-1':s['top1'],'top-3':s['top3'],'macro-F1':s['macro_f1'],
     'top-1 Wilson 95%':f"[{s['wilson95'][0]:.1%}, {s['wilson95'][1]:.1%}]"}
])
display(table.style.format({'top-1':'{:.1%}','top-3':'{:.1%}','macro-F1':'{:.1%}'}))
gap=metrics['class_bootstrap_gap']
print(f"Source gate passed: {metrics['source_gate']['passed']}")
print(f"Top-1 gap: {metrics['decision']['gap_percentage_points']:.2f} percentage points")
print(f"Class-bootstrap 95% gap interval: [{gap['ci95'][0]:.1%}, {gap['ci95'][1]:.1%}]")
"""),
        md(r"""
### What the percentages mean

The model correctly classified 28 of 35 unseen WLASL clips: **80.0% top-1**, which passes the registered 70% source-adequacy gate. When the identical frozen ensemble received the 35 meaning-matched SgSL demonstrations, it correctly classified 17: **48.6% top-1**. The absolute difference is 31.4 percentage points. SgSL top-3 is 74.3%, meaning that the correct English class was among the model's three highest-scoring ASL labels for 26 of 35 SgSL clips even when its first choice was wrong.

The Wilson intervals are wide because each domain contains only 35 test decisions. The class-bootstrap analysis repeatedly resamples the 35 semantic classes and recomputes the paired WLASL-minus-SgSL difference. Its 95% interval is 11.4 to 48.6 percentage points, which remains above zero for this dataset. This supports a systematic observed transfer drop across the selected classes, while still not proving that language difference alone caused it.
"""),
        code(r"""
per_class=pd.read_csv(RESULTS/'per_class_results.csv')
display(per_class.sort_values(['sgsl_correct','wlasl_test_correct','class']).head(15))
fig,ax=plt.subplots(figsize=(11,4))
x=np.arange(len(per_class)); ax.scatter(x,per_class.wlasl_test_accuracy,label='WLASL test',marker='o')
ax.scatter(x,per_class.sgsl_accuracy,label='SgSL zero-shot',marker='x')
ax.set_xticks(x); ax.set_xticklabels(per_class['class'],rotation=75,ha='right'); ax.set_ylim(-.05,1.05)
ax.set(ylabel='per-class accuracy',title='One test example per class: descriptive, not a stable class ranking'); ax.legend(); plt.tight_layout(); plt.show()
"""),
        md(r"""
### Reading the class-level results

Each point can only be 0 or 1 because each class has one held-out WLASL clip and one SgSL clip. The class plot is therefore useful for locating examples to inspect, but it must not be interpreted as a reliable estimate that one word is intrinsically “easy” or “hard.”

The confusion matrices below place true classes on rows and predicted classes on columns. A correct prediction lies on the diagonal; an off-diagonal cell shows which wrong class was chosen. With one example in each row, the matrices visualise the pattern of decisions rather than stable confusion rates. They help select representative errors for qualitative comparison but do not replace the aggregate confidence intervals.
"""),
        code(r"""
names=metrics['classes']
cm_w=np.loadtxt(RESULTS/'wlasl_confusion_matrix.csv',delimiter=',',dtype=int)
cm_s=np.loadtxt(RESULTS/'sgsl_confusion_matrix.csv',delimiter=',',dtype=int)
fig,axes=plt.subplots(1,2,figsize=(14,5.5))
for ax,matrix,title in zip(axes,[cm_w,cm_s],['WLASL held-out confusion','SgSL zero-shot confusion']):
    ax.imshow(matrix,cmap='Blues',vmin=0,vmax=max(1,matrix.max()))
    ax.set(title=title,xlabel='predicted class',ylabel='true class')
    ax.set_xticks(range(len(names))); ax.set_yticks(range(len(names)))
    ax.set_xticklabels(names,rotation=90,fontsize=5); ax.set_yticklabels(names,fontsize=5)
plt.tight_layout(); plt.show()
"""),
        md(r"""
### Representative SgSL transfer errors

Each example shows three clips:

1. **True-label WLASL reference:** one ASL training example carrying the intended class label.
2. **SgSL clip actually tested:** the frozen Sign Bank demonstration given to the classifier.
3. **Predicted-label WLASL reference:** one ASL training example carrying the label selected by the model.

This arrangement lets the reader compare an ASL example of the intended class, the exact SgSL target, and an ASL example of the predicted class. The references are illustrative clips from multi-example training classes; they are not unique prototypes stored by the GRU. Visual similarity may help explain a decision, but it does not prove that the two signs are linguistically related.

The displayed “confidence” is the ensemble's softmax score for its selected class. It is useful for comparing model scores but has not been calibrated as a real-world probability of correctness.
"""),
        code(r"""
pred=pd.read_csv(RESULTS/'sgsl_zero_shot_predictions.csv')
failed=pred[pred.correct==0].head(2)
for _,error in failed.iterrows():
    case_assets=video_assets[video_assets['case']==error.true_class].set_index('role')
    display(Markdown(f"### `{error.true_class}` — predicted as `{error.predicted_class}`"))
    display(Markdown(f"**1. WLASL true-label reference: `{error.true_class}`**"))
    display(Video(case_assets.loc['true_wlasl','notebook_video'],embed=True,width=360))
    display(Markdown(f"**2. SgSL zero-shot clip tested: `{error.true_class}`**"))
    display(Video(case_assets.loc['sgsl_target','notebook_video'],embed=True,width=360))
    display(Markdown(f"**3. WLASL predicted-label reference: `{error.predicted_class}`**"))
    display(Video(case_assets.loc['predicted_wlasl','notebook_video'],embed=True,width=360))
    print(f"The frozen ASL classifier assigned the SgSL '{error.true_class}' clip to '{error.predicted_class}' with confidence {error.confidence:.1%}.")
"""),
        md(r"""
## Interpretation, validity and ethics

### What the result supports

The ASL-trained pose model performs adequately on a held-out WLASL signer group but substantially worse on the meaning-matched Sign Bank set. Under the rules written before training, the 31.4-point drop is sufficient evidence to proceed with a small **WLASL pretraining → low-resource SgSL adaptation** experiment. The next project stage would add genuine SgSL training examples and ask whether adaptation reduces this gap; this notebook does not perform that stage.

### What the result does not establish

- **It is not causal proof of language difference.** Language changes together with dataset source, camera, clothing, background, crop, compression, frame quality, and presenter distribution. The result is consistent with differing ASL/SgSL sign forms, but those recording-domain factors may also contribute.
- **It is not signer-independent SgSL accuracy.** The target has one canonical demonstration per meaning and no verified signer identities. It cannot measure variation among SgSL users or performance on a new signer.
- **It is not a stable per-word ranking.** One target decision per class makes a word either 0% or 100% accurate in the class table. More genuine recordings are needed before comparing individual word difficulty.
- **It is not a complete sign-language translator.** The task chooses among 35 known isolated labels. It does not segment continuous signing, recognise unseen words, model grammar, or produce sentences.
- **It is not a state-of-the-art architecture comparison.** MediaPipe can miss or swap hands, and landmarks omit texture and fine finger appearance. The GRU is intentionally a conventional, interpretable module-scale baseline.

### Ethics, licensing, and community framing

WLASL/Kaggle media is used under its academic/computational-use conditions and the restrictions of its original sources. The professor reported NTU authorisation for local school-project collection from the Sign Bank. Embedded comparison clips are intended for the authorised private school submission only and must be removed from a public repository unless redistribution permission is confirmed; see [NTU terms](https://www.ntu.edu.sg/legal/terms-of-use).

The observed gap motivates SgSL-specific data and modelling. It must not be framed as evidence that SgSL is an ASL variant, that ASL labels can replace SgSL expertise, or that a small dictionary classifier is ready to serve the Deaf community. Any later data collection should involve informed consent and, where possible, SgSL users or qualified signers in label validation.
"""),
        md(r"""
## Conclusion generated from the registered rule

The cell below applies the stored metrics to the pre-registered rule mechanically. Keeping the conclusion conditional on measured WLASL adequacy prevents a poor ASL model from being presented as evidence that SgSL is different. It also leaves open the opposite outcome: strong zero-shot SgSL performance would have weakened the need for an adaptation project.
"""),
        code(r"""
messages={
 'inconclusive_source_model_inadequate':'The WLASL source model failed the 70% gate, so SgSL results are exploratory and this baseline cannot answer project viability.',
 'direct_compatibility_strong':'Both WLASL adequacy and at least 80% SgSL compatibility were met; direct transfer is strong and the adaptation motivation is weakened.',
 'sgsl_adaptation_justified':'The source model is adequate, SgSL is below 80%, and the transfer gap is at least 15 points. Proceeding to a small low-resource SgSL adaptation experiment is justified.',
 'limited_evidence':'The source model is adequate but the WLASL–SgSL gap is below 15 points, so evidence for adaptation is limited.'}
outcome=metrics['decision']['outcome']
print('REGISTERED OUTCOME:',outcome)
print(messages[outcome])
print(f"WLASL top-1={w['top1']:.1%}; SgSL top-1={s['top1']:.1%}; gap={metrics['decision']['gap_percentage_points']:.2f} points.")
print(f"All automated acceptance checks passed: {verification['passed']}")
"""),
        md(r"""
## Reproduction

The standalone submission includes the frozen MediaPipe tensors, manifests, checkpoints, prediction files, and report assets needed to reproduce the **feature-level modelling and evaluation**. It does not include the 368 raw WLASL MP4s or the complete 11,980-video Kaggle mirror, so it cannot recreate the WLASL landmarks directly from pixels without obtaining that restricted external media.

After creating a virtual environment and installing requirements.txt, run the following commands from the repository root:

```powershell
.\.venv\Scripts\python.exe scripts\feasibility_baseline\train_module_v3_gru.py
.\.venv\Scripts\python.exe scripts\feasibility_baseline\verify_module_v3.py
.\.venv\Scripts\python.exe scripts\feasibility_baseline\build_module_v3_notebook.py --execute
```

The first command detects the supplied matching checkpoints and recomputes predictions and metrics from the included landmark tensors. This is the exact checkpoint-based reproduction path. The second command verifies class coverage, signer separation, absence of SgSL training leakage, landmark integrity, saved metrics, and notebook assets. The final command rebuilds and executes this report from the verified files.

To train all registered runs again from new random initialisations, add **--force-retrain** to the training command. That operation overwrites checkpoint files and may show tiny numerical differences across hardware or library builds even with fixed seeds, so it should be run in a separate clone when exact submitted artefacts must be preserved.

The 35 raw SgSL target videos are not tracked in the team Git handoff. Raw-data acquisition, WLASL pixel-level quality auditing, and raw-video landmark re-extraction remain separate because source and participant media cannot be redistributed as ordinary project code. The frozen tensors still support model-level reproduction; REPRODUCIBILITY.md documents this boundary precisely.
"""),
    ]
    return notebook


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("baseline/asl_to_signbank_module_v3/SgSL_Module_Feasibility_Baseline.ipynb"))
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(); notebook = build(); args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.execute:
        NotebookClient(notebook, timeout=900, kernel_name="python3",
                       resources={"metadata": {"path": str(Path.cwd())}}).execute()
    nbf.write(notebook, args.output)
    print(f"Wrote {args.output} ({'executed' if args.execute else 'not executed'})")
    return 0


if __name__ == "__main__": raise SystemExit(main())
