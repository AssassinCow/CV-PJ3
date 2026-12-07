import json
import re
from pathlib import Path
import shutil
import statistics
import subprocess
import sys


ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
import robust_v3 as experiment
from robust_v3_data import CONDITIONS, HOLDOUT, SELECTION
from src.data import file_sha256


def tex_escape(text):
    return str(text).replace("_",r"\_\allowbreak{}").replace("%",r"\%").replace("/",r"/\allowbreak{}")


def recipe_label(config):
    labels={"npr":"NPR","freqnet":"FreqNet","swin_t":"Swin-T","raw":"RGB","q95":"Q95","q75":"Q75",
            "none":"none","jpeg":"JPEG","scale":"scale","jpeg_scale":"JPEG+scale","batch":"BN","group32":"GN32",
            "bce":"BCE","js":"JS","rank_random":"random rank","rank_matched":"matched rank",
            "js_rank_random":"JS+random rank","js_rank_matched":"JS+matched rank"}
    names=[]
    for key in ("model","entry","augmentation","norm","loss"):
        value=config[key]
        names.append(("LN" if config["model"]=="swin_t" else "BN") if key=="norm" and value=="default" else labels.get(value,value))
    return "/".join(names)


def table_rows(summary):
    runs={item["run_id"]:item for item in summary["development_runs"]}
    ablations=[]
    seen=set()
    for phase_name in ("phaseA","phaseB"):
        for run_name in summary["phases"][phase_name]["runs"]:
            if run_name in seen:
                continue
            seen.add(run_name)
            item=runs[run_name]
            label="/".join(recipe_label(item).split("/")[1:4])
            ablations.append(f"{label} & {100*item['robust_accuracy']:.2f} & {100*item['identity_accuracy']:.2f} & {100*item['worst_accuracy']:.2f}"+r" \\")
    architecture=[]
    for run_name in summary["phases"]["phaseC"]["pilot_winners"]:
        item=runs[run_name]
        architecture.append(f"{tex_escape(recipe_label(item))} & {100*item['robust_accuracy']:.2f} & {100*item['identity_accuracy']:.2f}"+r" \\")
    groups={}
    for item in summary["development_runs"]:
        key=tuple(item[field] for field in ("model","entry","augmentation","norm","loss"))
        groups.setdefault(key,[]).append(item)
    cohorts=[]
    mechanisms=[]
    baseline=[runs[name] for name in summary["freeze"]["ordinary_baseline"]]
    parent=baseline[0]
    parent_by_seed={item["seed"]:item for item in baseline}
    for key,items in sorted(groups.items()):
        items.sort(key=lambda item:item["seed"])
        if len(items)==3:
            scores=[100*item["robust_accuracy"] for item in items]
            cohorts.append(f"{tex_escape(recipe_label(items[0]))} & {statistics.mean(scores):.2f} $\\pm$ {statistics.stdev(scores):.2f}"+r" \\")
        if items[0]["loss"]=="bce" or any(items[0][field]!=parent[field] for field in ("model","entry","augmentation","norm")):
            continue
        deltas=[100*(item["robust_accuracy"]-parent_by_seed[item["seed"]]["robust_accuracy"]) for item in items]
        delta17=next(100*(item["robust_accuracy"]-parent_by_seed[17]["robust_accuracy"]) for item in items if item["seed"]==17)
        mean=f"{statistics.mean(deltas):+.2f}" if len(items)==3 else "--"
        directions=f"{sum(value>0 for value in deltas)}/3" if len(items)==3 else "--"
        loss=recipe_label(items[0]).split("/")[-1]
        mechanisms.append(f"{loss} & {len(items)} & {delta17:+.2f} & {mean} & {directions}"+r" \\")
    return {"ABLATION_ROWS":"\n".join(ablations),"ARCHITECTURE_ROWS":"\n".join(architecture),
            "COHORT_ROWS":"\n".join(cohorts),"MECHANISM_ROWS":"\n".join(mechanisms)}


def mechanism_prose(summary):
    phases=summary["phases"]
    sentences=[]
    consistency=phases.get("phaseD",{})
    if consistency.get("skipped"):
        sentences.append("Consistency was skipped because the selected baseline used identical views.")
    elif consistency:
        retained=consistency.get("retained",False)
        verdict=consistency.get("verdict",{})
        if "mean_difference_pp" in verdict:
            values=", ".join(f"{value:+.2f}" for value in verdict["differences_pp"])
            sentences.append(f"Consistency changed the primary score by {verdict['mean_difference_pp']:+.2f} percentage points on average over three seeds (paired changes: {values}). It was "+("retained." if retained else "not retained because it failed the confirmation rule."))
        else:
            sentences.append("The seed-17 consistency pilot did not improve the baseline, so no multi-seed benefit is claimed for that objective.")
    ranking=phases.get("phaseE",{})
    if ranking:
        verdict=ranking.get("verdict",{})
        if "matched_vs_random" in verdict:
            matched=verdict["matched_vs_random"]
            sentences.append(f"Matched ranking changed the score by {matched['mean_difference_pp']:+.2f} percentage points relative to random ranking; "+("it passed this control." if matched["passed"] else "it failed this control."))
            for key,label in (("random_vs_bce","Random ranking"),("matched_vs_bce","Matched ranking")):
                result=verdict[key]
                sentences.append(f"{label} changed the score by {result['mean_difference_pp']:+.2f} percentage points relative to BCE and "+("passed" if result["passed"] else "failed")+" the three-seed gate.")
        else:
            sentences.append("Neither ranking pilot improved the seed-17 BCE baseline; neither received a stable-gain claim.")
    for key,label in (("combination","Combining the supported objectives"),("transfer","Transferring the supported objective to the other backbone")):
        if key in phases:
            passed=phases[key].get("verdict",{}).get("passed",False)
            sentences.append(label+" "+("passed" if passed else "failed")+" its predeclared improvement gate.")
    return tex_escape(" ".join(sentences))


def ablation_prose(summary):
    runs={item["run_id"]:item for item in summary["development_runs"]}
    entry_runs=[runs[name] for name in summary["phases"]["phaseA"]["runs"]]
    raw=next(item for item in entry_runs if item["entry"]=="raw")
    chosen=next(item for item in entry_runs if item["entry"]==summary["phases"]["phaseA"]["selected_entry"])
    sentences=[f"The direct RGB baseline obtained {100*raw['identity_accuracy']:.2f} percent identity accuracy but only {100*raw['robust_accuracy']:.2f} percent on the six-condition mean.",
               f"The selected {chosen['entry'].upper()} entry reached {100*chosen['robust_accuracy']:.2f} percent mean accuracy without augmentation."]
    controls=[runs[name] for name in summary["phases"]["phaseB"]["runs"]]
    group=next((item for item in controls if item["norm"]=="group32"),None)
    if group:
        batch=next(item for item in controls if item["augmentation"]==group["augmentation"] and item["norm"]!=group["norm"])
        delta=100*(group["robust_accuracy"]-batch["robust_accuracy"])
        sentences.append(f"Within its selected augmentation recipe, changing normalization to GN32 changed the score by {delta:+.2f} percentage points in this seed.")
    sentences.append("These results show why identity accuracy alone would choose a different pipeline; they do not prove that prior encoding history has been removed.")
    return tex_escape(" ".join(sentences))


def generate_paper(summary):
    root=ROOT/"report/robust_v3"
    root.mkdir(parents=True,exist_ok=True)
    template=ROOT/"report/cvpr2027_template"
    provenance=experiment.load_json(template/"provenance.json")
    for item in provenance["files"]:
        if item["name"] in {"cvpr.sty","ieeenat_fullname.bst"}:
            payload=(template/item["name"]).read_bytes()
            experiment.require(file_sha256(template/item["name"])==item["sha256"],"Official style changed")
            experiment.atomic_bytes(root/item["name"],payload)
    experiment.atomic_bytes(root/"references.bib",(ROOT/"report/references_verified.bib").read_bytes())
    audit=summary["audit"]["evaluations"]
    evaluation_table=[]
    for split in ("dev","audit"):
        scope=audit[f"{split}_selection"]
        for condition in CONDITIONS:
            evaluation_table.append(f"{split}/{tex_escape(condition)} & {100*scope['baseline'][condition]['accuracy']:.2f} & {100*scope['selected'][condition]['accuracy']:.2f}" + r" \\")
    boundary_table=[]
    for condition in HOLDOUT:
        scope=audit["audit_holdout"]
        boundary_table.append(f"{tex_escape(condition)} & {100*scope['baseline'][condition]['accuracy']:.2f} & {100*scope['selected'][condition]['accuracy']:.2f}" + r" \\")
    selected=summary["freeze"]["selected_recipes"]
    selected_text="; ".join(recipe_label(item["config"])+f", final epoch {item['final_epoch']}" for item in selected)
    selected_audit=audit["audit_selection"]["selected"]
    audit_score=100*sum(selected_audit[condition]["accuracy"] for condition in SELECTION)/len(SELECTION)
    worst_condition=min(SELECTION,key=lambda condition:selected_audit[condition]["accuracy"])
    worst=selected_audit[worst_condition]
    audit_detail=tex_escape(f"The least accurate primary audit condition was {worst_condition}, with {100*worst['accuracy']:.2f} percent accuracy, AUC {worst['auc']:.4f}, real recall {100*worst['real_recall']:.2f} percent and generated recall {100*worst['fake_recall']:.2f} percent. AUC measures ordering whereas accuracy uses the frozen threshold. Their difference can reflect threshold sensitivity as well as discrimination changes; we do not fit an audit-specific threshold.")
    rows=table_rows(summary)
    analysis=experiment.load_json(ROOT/"research/robust_v3/paired_analysis.json")
    interval=analysis["complete_system_paired_results"]["audit_selection"]["group_interval"]
    audit_delta=f"{interval['delta_pp']:+.2f}"
    interval_text=f"[{interval['percentile95_pp'][0]:+.2f}, {interval['percentile95_pp'][1]:+.2f}]"
    diagnostic_path=ROOT/"research/robust_v3/test_prediction_diagnostics.json"
    test_diagnostic="Test labels are unavailable, so no test accuracy is reported."
    if diagnostic_path.exists():
        diagnostic=experiment.load_json(diagnostic_path)
        prediction=diagnostic["frozen_ensemble"]
        agreement=diagnostic["two_architecture_prediction_agreement"]
        test_diagnostic=tex_escape(f"The frozen test predictions contain {prediction['real_predictions']} real and {prediction['ai_predictions']} generated labels. The two architecture ensembles agree on only {100*agreement:.1f} percent of test decisions, demonstrating substantial sensitivity to the unlabelled test distribution. These counts are not accuracy evidence: test labels and class prevalence are unknown. We retain the frozen threshold and weights rather than fitting a class balance to these outputs.")
    from robust_v3_figures import generate_summary_figure
    figure_path=generate_summary_figure(summary)
    experiment.atomic_bytes(root/figure_path.name,figure_path.read_bytes())
    text=r"""\documentclass[10pt,twocolumn,letterpaper]{article}
\usepackage[pagenumbers]{cvpr}
\usepackage[T1]{fontenc}
\usepackage{graphicx,booktabs,amsmath,amssymb}
\usepackage[breaklinks,colorlinks,allcolors=blue]{hyperref}
\def\confName{CVPR}
\def\confYear{2027}
\title{AI-Generated Image Detection from Scratch under Compression and Scale Changes}
\author{Computer Vision Course Project Team}
\begin{document}
\maketitle
\begin{abstract}
We investigate AI-generated image detection without pretrained weights or external image data. High accuracy on an original development split concealed large failures after ordinary image processing. We compare fixed encoding entries, compression and scale augmentation, normalization, mature detector architectures, and controlled training objectives. The primary metric averages image-level accuracy over six predeclared processing conditions. Model, preprocessing, threshold, checkpoint and ensemble choices are frozen before an audit evaluation. The selected system obtains AUDIT_SCORE\% mean audit accuracy, a change of AUDIT_DELTA percentage points from the confirmed BCE baseline. Failed controls are retained in the analysis. This experiment measures processing robustness within the provided data sources; it does not establish generalization to unseen generators.
\end{abstract}

\section{Problem and motivation}
The task is binary classification of real and AI-generated images under a course prohibition on pretrained models. The labelled pool contains 8,000 images, equally divided between classes. We retain fixed training, development and audit splits of 5,600, 1,200 and 1,200 original images. Raw development accuracy previously exceeded 99\%, while ordinary JPEG processing caused near-chance accuracy. These observations motivate evaluation of complete input and model pipelines rather than relying on one favourable input condition.

The labelled sources are confounded: real images are JPEG and generated images are PNG, and generated images are square. A common new encoding cannot erase earlier compression history. A user-authorized read-only inspection also found a different encoding and dimension distribution in the unlabelled test set. We disclose this inspection and do not use test pixels or groups to fit models, statistics, thresholds, weights or class priors.

The task is the AI Generated Image Detection Benchmark.\footnote{\url{https://www.kaggle.com/competitions/ai-generated-image-detection-benchmark}} Its 1,000 unlabelled test files all have a JPEG suffix, but decoding identified 965 JPEG, 30 PNG and five WebP files; 918 were non-square. Of the JPEG files, 960 used standard Q75 or a nearly identical quantization table. These observations identify a processing mismatch, not class labels. We never route predictions by these groups. The fixed entry is selected using development performance under the registered score.

The practical question is whether a competitive detector can learn from the available labels while reducing dependence on these processing differences. Local pixel relations may retain synthesis evidence without first recognizing the depicted object, while global attention may capture relationships among distant regions. Neither mechanism guarantees generalization. We test both types of complete detector and keep the stronger supported configuration, rather than assembling all available branches into one network.

\section{Models and related methods}
NPR uses neighbourhood relationships associated with up-sampling operations~\cite{tan2023rethinking}. FreqNet learns frequency-aware representations~\cite{tan2024frequencyaware}. Swin uses hierarchical shifted-window attention~\cite{liu2021Swin}. All three are initialized randomly. The first two use native 128-pixel patches and deduplicated centre/corner evaluation views; Swin uses an image resized to 256 pixels. Architecture comparisons therefore concern complete model and input recipes, not isolated backbone effects.

Group normalization~\cite{Wu_2018_ECCV} is evaluated as a single-factor alternative to BatchNorm in NPR. Prediction consistency is a mature robustness technique, including consistency-based approaches such as AugMix~\cite{hendrycks2020augmix}; we do not claim to invent consistency, pairwise ranking or assignment algorithms. Our contribution is the controlled evaluation of these choices under the project's no-pretraining and data restrictions, including their limitations.

\section{Controlled pipeline}
\paragraph{Inputs.} We compare direct RGB decoding with full-image JPEG95 and JPEG75 entries. External processing always precedes the fixed entry, followed by the model's geometry and fixed RGB normalization. Encoding uses Pillow 4:2:0, with optimization and progressive coding disabled. Resizing uses bilinear interpolation and restores the original dimensions before cropping.

\paragraph{Two views.} Each balanced batch contains 32 original images and 64 views. For each image, the anchor is $v_0=T(x)$ and the second view is $v_1=T(J_q(R_s(x)))$. Cropping and flipping use shared randomness across these views. Compression and scale allocations have identical quotas for the two classes. Without augmentation the two views are identical. This compute-matched control prevents attributing gains from extra views to a new loss.

\paragraph{Supervision.} Both views receive the original label:
\begin{equation}
 L_{\mathrm{BCE}}=\tfrac12[\ell(z_0,y)+\ell(z_1,y)].
\end{equation}
When tested, prediction consistency adds the Jensen--Shannon divergence of the two Bernoulli predictions. Its weight is zero for five epochs, increases linearly to 0.5 over ten epochs, and remains fixed. For $p_i=\sigma(z_i)$ and $m=(p_0+p_1)/2$, the additional term is
\begin{equation}
 L_{\mathrm{JS}}=\tfrac12\!\sum_{i=0}^1 D_{\mathrm{KL}}\!\left(\operatorname{Bern}(p_i)\|\operatorname{Bern}(m)\right).
\end{equation}
Ranking is tested separately with random or coarse-structure-matched real/fake pairs. For a matched generated/real pair $(f,r)$ and the mean view logit $\bar z$, its term is
\begin{equation}
 L_{\mathrm{rank}}=\log(1+\exp[-(\bar z_f-\bar z_r)]).
\end{equation}
Its weight is 0.1, with no added margin. Structure matching uses 224 low-pass colour/gradient descriptors standardized on training data and one-to-one assignment within each batch. This is a coarse appearance control, not a semantic equivalence guarantee. A matched-ranking claim requires improvement over both ordinary BCE and random ranking.

\paragraph{Staging.} We first select an entry and evaluate the compression-by-scale factorial controls, then a normalization control and mature model recipes. The top two architecture recipes receive seeds 17, 29 and 43. Supported consistency, ranking, combination and transfer candidates are confirmed under the predeclared rules. The final selected recipe is SELECTED_RECIPE. Components that fail their controls are not retained merely to make a larger system.

\section{Experimental protocol}
The optimization schedule has 150 epochs. AdamW uses learning rate $3\!\times\!10^{-4}$ and weight decay $10^{-4}$ for NPR/FreqNet, and $10^{-4}$ and 0.05 for the repaired Swin recipe. Warmup lasts five or ten epochs respectively, followed by cosine decay to $10^{-6}$. Gradients are clipped at 10. NPR/Swin use bfloat16 autocast; FreqNet preserves its float32 frequency operations.

The six primary conditions are JPEG95, JPEG85, JPEG75, resize075, resize075 followed by JPEG95, and resize075 followed by JPEG75. For the condition set $\mathcal C$ and $N$ original images, the primary score is
\begin{equation}
 S=\frac{1}{|\mathcal C|}\sum_{c\in\mathcal C}\frac1N\sum_{j=1}^N\mathbf1[\hat y_j^{(c)}=y_j].
\end{equation}
Each condition counts every original image once and receives equal weight, independently of observed test frequencies. The untreated condition, each class recall, BCE, AUC and the worst condition are retained. Every five epochs, the highest $S$ checkpoint is selected, ties using lower mean BCE and then the earlier epoch. The threshold is always logit zero. Epoch150 is evaluated separately.

A seed-17 pilot must improve its parent before confirmation runs are allocated. A confirmed objective must have a positive paired mean score change across seeds 17, 29 and 43 and at least two positive seed directions. This is an experiment-allocation and retention rule, not a significance test. We disclose the screening step and do not treat a selected pilot as an unbiased estimate of gain.

The implementation checks independent encoding references, processing order, class quotas, Windows-worker parity, sampling fingerprints, finite gradients, tiny-set fitting, exact checkpoint recovery and best/last replay. Evaluations cannot update parameters or BatchNorm buffers. The official test data are excluded from training and development loaders.

\section{Results and analysis}
\begin{figure*}[t]
\centering
\includegraphics[width=\textwidth]{frozen_accuracy.pdf}
\caption{Frozen ensemble accuracy on development (left) and audit (right) original images. Q denotes JPEG quality, and S.75 denotes downscale by 0.75 followed by restoration before the fixed entry. Each condition scores 1,200 original images once; variants of an image are correlated. Points are fixed-model accuracies, with no independent-sample uncertainty implied.}
\label{fig:processing}
\end{figure*}

\paragraph{Encoding and augmentation controls.} The first ablation asks whether the original split score survives ordinary processing. Table~\ref{tab:ablation} compares fixed entries and class-balanced compression/scale augmentation with one seed. Its normalization comparison changes BatchNorm to GN32 within the selected NPR recipe. The exact values describe this fixed split and seed; multi-seed confirmation follows for the selected complete systems.

ABLATION_PROSE

\begin{table}[t]
\centering\small
\begin{tabular}{lrrr}\toprule
Entry/augmentation/norm & Mean & Identity & Worst\\\midrule
ABLATION_ROWS
\bottomrule\end{tabular}
\caption{NPR development ablations, seed 17, accuracy (\%). No-augmentation controls duplicate the view to match the 64-tensor forward computation.}\label{tab:ablation}
\end{table}

\paragraph{Complete detector comparison.} Table~\ref{tab:architecture} shows the architecture-screening winners before the objective experiments. Swin's global input and NPR/FreqNet's local inputs differ. Consequently, these values cannot isolate attention versus convolution or establish that any model family is universally superior.

\begin{table}[t]
\centering\scriptsize
\begin{tabular}{p{.60\linewidth}rr}\toprule
Architecture recipe (seed 17) & Mean & Identity\\\midrule
ARCHITECTURE_ROWS
\bottomrule\end{tabular}
\caption{Best screened BCE recipe for each architecture. Values are development accuracy (\%); screening winners are not a stable ranking.}\label{tab:architecture}
\end{table}

\begin{table}[t]
\centering\scriptsize
\begin{tabular}{p{.65\linewidth}r}\toprule
Confirmed recipe & Mean $\pm$ SD\\\midrule
COHORT_ROWS
\bottomrule\end{tabular}
\caption{Three-seed primary development score (\%). SD is the sample standard deviation across training seeds on the same images, not a confidence interval over independent datasets.}\label{tab:seeds}
\end{table}

MECHANISM_VERDICTS

\begin{table}[t]
\centering\scriptsize
\begin{tabular}{lrrrr}\toprule
Objective & Seeds & $\Delta_{17}$ & Mean $\Delta$ & Positive\\\midrule
MECHANISM_ROWS
\bottomrule\end{tabular}
\caption{Paired score changes from the selected architecture's BCE parent (percentage points). A dash denotes an unconfirmed single-seed pilot. Matched ranking additionally requires improvement over random ranking.}\label{tab:mechanisms}
\end{table}

\paragraph{Frozen system and audit.} We average probabilities over seeds and, only when it improves development score, equally average the two architecture ensembles. The decision is made before the audit. Table~\ref{tab:frozen} evaluates the frozen systems. A paired group bootstrap gives an audit mean-score difference of AUDIT_DELTA percentage points with a 95\% percentile interval AUDIT_INTERVAL. Its 5,000 resamples keep all processing variants of each manifest group together. This interval is conditional on trained and selected models, excludes retraining and selection uncertainty, and has no multiple-comparison correction.

\begin{table}[t]
\centering\scriptsize
\begin{tabular}{lrr}\toprule
Split/processing & BCE baseline & Selected\\\midrule
EVALUATION_ROWS
\bottomrule\end{tabular}
\caption{Frozen probability ensembles, accuracy (\%). Baseline means the selected architecture's confirmed BCE ensemble. Selected may contain one or two architecture ensembles. These are scores of actual averaged predictions.}\label{tab:frozen}
\end{table}

\begin{table}[t]
\centering\scriptsize
\begin{tabular}{lrr}\toprule
Audit boundary processing & Baseline & Selected\\\midrule
BOUNDARY_ROWS
\bottomrule\end{tabular}
\caption{Boundary conditions excluded from checkpoint selection. Their results are observed only after the development decision is frozen.}
\end{table}

AUDIT_DETAIL

All attempted runs, per-condition predictions, checkpoint identities and failed infrastructure attempts are retained. Three seeds share the same images, so they are not treated as three independent datasets. When one condition improves and another regresses, we report the tradeoff. A model can learn encoding or source history despite a unified tensor shape; a high score alone does not identify the features responsible for discrimination.

\section{Final training and limitations}
After freezing the development decision, final models use all 8,000 labelled images. Each recipe stops at the median of its three development-best epochs while preserving the 150-epoch learning-rate horizon. Predictions average probabilities equally over seeds, and over two architecture ensembles only if that fixed comparison won on development. The generated CSV follows the official test identifier order; it is not an automatically submitted or measured leaderboard result.

TEST_DIAGNOSTIC

The audit uses the same overall labelled sources and cannot demonstrate unseen-generator performance. Earlier exploratory use of development data remains a selection limitation. Compression, geometry and semantic content are not causally separable with the available labels. There are no claims that recompression restores information, that a quantization-table cluster is a class, or that the existing mathematical losses are novel. The evidence supports only the comparisons actually completed under this protocol.

\section{LLM assistance disclosure}
Codex assisted with experiment implementation, diagnosis, logging, planning and report drafting. Numerical results are imported from saved experiment artifacts. The course project team must verify this report and take responsibility for its content. Course-specific disclosure requirements supersede conference submission requirements.

{\small
\bibliographystyle{ieeenat_fullname}
\bibliography{references}
}
\end{document}
"""
    replacements={"AUDIT_SCORE":f"{audit_score:.2f}","SELECTED_RECIPE":tex_escape(selected_text),
                  "EVALUATION_ROWS":"\n".join(evaluation_table),"BOUNDARY_ROWS":"\n".join(boundary_table),
                  "MECHANISM_VERDICTS":mechanism_prose(summary),"ABLATION_PROSE":ablation_prose(summary),
                  "AUDIT_DELTA":audit_delta,"AUDIT_INTERVAL":interval_text,"AUDIT_DETAIL":audit_detail,
                  "TEST_DIAGNOSTIC":test_diagnostic,**rows}
    for token,value in replacements.items():
        text=text.replace(token,value)
    experiment.atomic_bytes(root/"main.tex",text.encode("utf-8"))
    compile_status={"source_generated":True,"template_provenance":str(template/"provenance.json"),"paper_language":"English",
                    "author_line":"Course team placeholder; replace with real group names before submission",
                    "max_body_pages_course":8,"status":"compiler_unavailable",
                    "script_sha256":file_sha256(Path(__file__)),"freeze_sha256":file_sha256(experiment.FREEZE),
                    "results_sha256":file_sha256(ROOT/"research/robust_v3/final_report.json")}
    if diagnostic_path.exists():
        compile_status["test_diagnostics_sha256"]=file_sha256(diagnostic_path)
    compiler=shutil.which("tectonic")
    if compiler:
        with (root/"compile.log").open("w",encoding="utf-8") as log:
            result=subprocess.run([compiler,"--keep-logs","--outdir",str(root),str(root/"main.tex")],cwd=root,
                                   stdout=log,stderr=subprocess.STDOUT,timeout=600)
        compile_status["returncode"]=result.returncode
        compile_status["status"]="compiled" if result.returncode==0 else "compile_failed"
        if result.returncode==0 and shutil.which("pdfinfo"):
            info=subprocess.run([shutil.which("pdfinfo"),str(root/"main.pdf")],capture_output=True,text=True,timeout=30)
            matched=re.search(r"Pages:\s+(\d+)",info.stdout)
            compile_status["total_pages"]=int(matched.group(1)) if matched else None
            compile_status["body_page_limit_requires_visual_check"]=True
        if result.returncode==0 and shutil.which("pdftoppm"):
            for old_page in root.glob("page-*.png"):
                old_page.unlink()
            rendering=subprocess.run([shutil.which("pdftoppm"),"-scale-to","1400","-png",str(root/"main.pdf"),str(root/"page")],
                                     stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=120)
            compile_status["page_renders"]=len(list(root.glob("page-*.png")))
            compile_status["render_returncode"]=rendering.returncode
    experiment.atomic_json(root/"compile_status.json",compile_status)
    print(json.dumps({"paper":str(root/"main.tex"),"compile":compile_status}),flush=True)
    experiment.require(compile_status["status"]=="compiled","Course PDF was not compiled; inspect report/robust_v3/compile_status.json and compile.log")


if __name__=="__main__":
    generate_paper(experiment.load_json(ROOT/"research/robust_v3/final_report.json"))
