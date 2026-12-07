import csv
import json
from pathlib import Path
import sys

import numpy as np


ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
import robust_v3 as experiment
from src.data import file_sha256


def describe(probabilities):
    return {"images":len(probabilities),"real_predictions":int(np.sum(probabilities<.5)),
            "ai_predictions":int(np.sum(probabilities>=.5)),"probability_mean":float(np.mean(probabilities)),
            "probability_quantiles":{str(value):float(np.quantile(probabilities,value)) for value in (0,.1,.25,.5,.75,.9,1)}}


def main():
    state=ROOT/"research/robust_v3"
    models=experiment.load_json(state/"final_models.json")
    details=[]
    groups=[]
    identifiers=None
    for group in models["groups"]:
        values=[]
        for name in group:
            path=state/"submission/per_model"/f"{name}.csv"
            with path.open(encoding="utf-8",newline="") as handle:
                rows=list(csv.DictReader(handle))
            current=[row["image_id"] for row in rows]
            if identifiers is None:
                identifiers=current
            experiment.require(current==identifiers,"Diagnostic IDs differ")
            probability=np.exp(-np.logaddexp(0,-np.asarray([float(row["logit"]) for row in rows])))
            details.append({"run_id":name,"predictions_sha256":file_sha256(path),**describe(probability)})
            values.append(probability)
        groups.append(np.mean(values,axis=0))
    ensemble=np.mean(groups,axis=0)
    result={"time":experiment.now(),"per_model":details,"architecture_groups":[describe(value) for value in groups],
            "frozen_ensemble":describe(ensemble),"threshold_probability":.5,
            "two_architecture_prediction_agreement":float(np.mean((groups[0]>=.5)==(groups[1]>=.5))) if len(groups)==2 else None,
            "test_labels_used":False,"test_pixels_read":False,"any_fitting_or_selection":False,
            "interpretation":"Counts describe predictions only. Test class prevalence and accuracy are unknown. Architecture disagreement is observable distribution sensitivity, not evidence to recalibrate or impose class balance.",
            "script_sha256":file_sha256(Path(__file__))}
    experiment.atomic_json(state/"test_prediction_diagnostics.json",result)
    lines=["# 冻结方案的测试预测分布", "", "本诊断只读取已保存的模型预测CSV，不读取测试像素或标签，不改变入口、阈值、权重或提交文件。", "",
           "| 模型 | 判真实 | 判AI | AI概率均值 |", "|---|---:|---:|---:|"]
    for item in details:
        lines.append(f"| {item['run_id']} | {item['real_predictions']} | {item['ai_predictions']} | {item['probability_mean']:.6f} |")
    for index,item in enumerate(result["architecture_groups"]):
        lines.append(f"| 架构组{index+1}等权集成 | {item['real_predictions']} | {item['ai_predictions']} | {item['probability_mean']:.6f} |")
    item=result["frozen_ensemble"]
    lines.append(f"| 冻结最终集成 | {item['real_predictions']} | {item['ai_predictions']} | {item['probability_mean']:.6f} |")
    if len(groups)==2:
        lines += ["",f"两个架构组的二分类预测一致率为{100*result['two_architecture_prediction_agreement']:.2f}%。"]
    lines += ["", "NPR和Swin对测试图存在明显方向分歧。该现象提示本地处理稳健性评估仍不足以刻画实际测试分布；当前没有测试标签，不能据此计算准确率、判断哪一类预测正确，或假设真实标签各占500张。保持已冻结的0.5阈值和等权概率集成，不按类别数量反向拟合。", "",
              "最终提交尚未上传Kaggle。审查86.46%属于同标注来源内的六条件指标，不代表测试成绩。原始逐模型概率、检查点身份及提交SHA256均保留。"]
    experiment.atomic_bytes(state/"test_prediction_diagnostics.md",("\n".join(lines)+"\n").encode("utf-8"))
    print(json.dumps({"frozen_ensemble":result["frozen_ensemble"],"architecture_agreement":result["two_architecture_prediction_agreement"]}),flush=True)


if __name__=="__main__":
    main()
