import csv
import io
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
import robust_v3 as experiment
from robust_v3_data import CONDITIONS
from src.data import file_sha256


COLORS=("#0072B2","#D55E00","#009E73","#CC79A7","#E69F00","#56B4E9","#333333")
MARKERS=("o","s","^","D","v","P","x")


def generate_summary_figure(summary):
    output=ROOT/"analysis/robust_v3_figures"
    output.mkdir(parents=True,exist_ok=True)
    ordered=("identity","jpeg95","jpeg85","jpeg75","resize075","resize075_jpeg95","resize075_jpeg75")
    labels=("Identity","Q95","Q85","Q75","S.75","S.75+Q95","S.75+Q75")
    with plt.rc_context({"font.size":8,"axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42}):
        figure,axes=plt.subplots(1,2,figsize=(6.875,2.6),sharey=True,layout="constrained")
        for axis,split in zip(axes,("dev","audit")):
            metrics=summary["audit"]["evaluations"][f"{split}_selection"]
            positions=np.arange(len(ordered))
            for method,offset,color,marker,label in (("baseline",-.12,COLORS[0],"o","Confirmed BCE baseline"),
                                                    ("selected",.12,COLORS[1],"s","Selected frozen system")):
                axis.scatter(positions+offset,[100*metrics[method][condition]["accuracy"] for condition in ordered],
                             color=color,marker=marker,s=22,label=label)
            axis.set(xticks=positions,xticklabels=labels,ylim=(0,100),xlim=(-.6,len(ordered)-.4),ylabel="Accuracy (%)")
            axis.tick_params(axis="x",labelrotation=45,labelsize=7)
            axis.grid(axis="y",alpha=.2)
        handles,legend_labels=axes[0].get_legend_handles_labels()
        figure.legend(handles,legend_labels,loc="outside upper center",ncol=2,frameon=False)
        prefix=output/"frozen_accuracy"
        figure.savefig(prefix.with_suffix(".pdf"))
        figure.savefig(prefix.with_suffix(".png"),dpi=300)
        plt.close(figure)
    experiment.atomic_json(prefix.with_suffix(".json"),{
        "script_sha256":file_sha256(Path(__file__)),"source_sha256":file_sha256(ROOT/"research/robust_v3/audit_results.json"),
        "order":list(ordered),"left_panel":"Development","right_panel":"Audit",
        "transform":"100 times saved per-original-image ensemble accuracy; categorical offsets only",
        "uncertainty":"Fixed ensemble point estimates; no independent-sample error bars; paired intervals reported separately",
        "files":{suffix:file_sha256(prefix.with_suffix(suffix)) for suffix in (".pdf",".png")},
        "alt_text":"Two point plots compare frozen BCE and selected ensembles over seven image conditions; left is development, right is audit."
    })
    return prefix.with_suffix(".pdf")


def generate_figures():
    output=ROOT/"analysis/robust_v3_figures"
    output.mkdir(parents=True,exist_ok=True)
    manifest={"script_sha256":file_sha256(Path(__file__)),"matplotlib":matplotlib.__version__,
              "transforms":"No smoothing; percentages are100x saved fractions; dev sampled every5epochs",
              "uncertainty":"Single training trajectories; no error bars or independent-sample claims",
              "destination":"Experiment logs; publication formatting pending final template verification","figures":[]}
    with plt.rc_context({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42,"savefig.dpi":180}):
        for directory in sorted((ROOT/"runs").glob("V3_*")):
            path=directory/"metrics.jsonl"
            if not path.exists():
                continue
            rows=[]
            for line in path.read_text(encoding="utf-8").splitlines():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
            if not rows:
                continue
            evaluated=[row for row in rows if row["dev"] is not None]
            config=experiment.load_json(directory/"config.json")
            figure,axes=plt.subplots(2,2,figsize=(11,7),layout="constrained")
            epochs=[row["epoch"] for row in rows]
            evaluation_epochs=[row["epoch"] for row in evaluated]
            axes[0,0].plot(epochs,[row["train_bce"] for row in rows],color=COLORS[0],label="Train BCE")
            if evaluated:
                axes[0,0].plot(evaluation_epochs,[row["selection"]["robust_bce"] for row in evaluated],"s--",markersize=3,color=COLORS[1],label="Dev six-condition BCE")
            axes[0,0].set(ylabel="Binary cross entropy",ylim=(0,None),title="Classification objective")
            axes[0,0].legend(fontsize=7)
            axes[0,1].plot(epochs,[100*row["train_accuracy"] for row in rows],color=COLORS[0],label="Train original-image accuracy")
            if evaluated:
                axes[0,1].plot(evaluation_epochs,[100*row["selection"]["robust_accuracy"] for row in evaluated],"s--",markersize=3,color=COLORS[1],label="Dev robust mean")
                axes[0,1].plot(evaluation_epochs,[100*row["selection"]["identity_accuracy"] for row in evaluated],"^:",markersize=3,color=COLORS[2],label="Dev identity")
            axes[0,1].set(ylabel="Accuracy (%)",ylim=(0,100),title="Fixed evaluation protocol")
            axes[0,1].legend(fontsize=7)
            for condition,color,marker in zip(CONDITIONS,COLORS,MARKERS):
                axes[1,0].plot(evaluation_epochs,[100*row["dev"][condition]["accuracy"] for row in evaluated],
                               color=color,marker=marker,markersize=3,linewidth=.9,label=condition)
            axes[1,0].set(ylabel="Accuracy (%)",ylim=(0,100),title="Every condition retained")
            axes[1,0].legend(fontsize=6,ncol=2)
            axes[1,1].plot(epochs,[row["train_loss"] for row in rows],color=COLORS[0],label="Total train loss")
            axes[1,1].plot(epochs,[row["js_weight"]*row["train_js"] for row in rows],"--",color=COLORS[1],label="Weighted JS")
            axes[1,1].plot(epochs,[.1*row["train_rank"] for row in rows],":",color=COLORS[2],label="Weighted ranking")
            axes[1,1].set(ylabel="Loss contribution",ylim=(0,None),title="Regularization components")
            axes[1,1].legend(fontsize=7)
            for axis in axes.flat:
                axis.set(xlabel="Epoch",xlim=(1,config["epochs"]))
                axis.grid(alpha=.18)
            figure.suptitle(directory.name,fontsize=10)
            prefix=output/directory.name
            figure.savefig(prefix.with_suffix(".png"),dpi=180)
            figure.savefig(prefix.with_suffix(".pdf"))
            plt.close(figure)
            columns=["epoch","train_bce","train_loss","train_accuracy","robust_accuracy","identity_accuracy",*[f"accuracy_{condition}" for condition in CONDITIONS]]
            table=[]
            for row in rows:
                item={key:row[key] for key in columns[:4]}
                item.update(robust_accuracy=row["selection"]["robust_accuracy"] if row["selection"] else "",
                            identity_accuracy=row["selection"]["identity_accuracy"] if row["selection"] else "")
                item.update({f"accuracy_{condition}":row["dev"][condition]["accuracy"] if row["dev"] else "" for condition in CONDITIONS})
                table.append(item)
            stream=io.StringIO(newline="")
            writer=csv.DictWriter(stream,fieldnames=columns)
            writer.writeheader()
            writer.writerows(table)
            experiment.atomic_bytes(prefix.with_suffix(".csv"),stream.getvalue().encode("utf-8"))
            manifest["figures"].append({"run_id":directory.name,"source_metrics_sha256":file_sha256(path),"epochs":len(rows),
                                       "files":{suffix:file_sha256(prefix.with_suffix(suffix)) for suffix in (".png",".pdf",".csv")},
                                       "alt_text":"Four panels show unsmoothed training BCE, train and development accuracy, all seven development conditions, and weighted loss components over epochs."})
    experiment.atomic_json(output/"manifest.json",manifest)
    print(json.dumps({"figures_generated":len(manifest["figures"]),"output":str(output)}),flush=True)


if __name__=="__main__":
    generate_figures()
