import argparse
import csv
import io
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch


ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/"scripts"))

import robust_v3 as experiment
from robust_v3_data import CONDITIONS, HOLDOUT
from src import train as legacy
from src.data import file_sha256


STATE=ROOT/"research/robust_v3"
require=experiment.require
load_json=experiment.load_json


def frozen_identity():
    frozen=load_json(experiment.FREEZE)
    require(frozen["dependencies"]==experiment.dependencies(),"Frozen implementation differs")
    for name,checksum in frozen["helper_hashes"].items():
        require(file_sha256(ROOT/name)==checksum,"Frozen finalization helper differs")
    return frozen


def write_csv(path,rows):
    stream=io.StringIO(newline="")
    writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    experiment.atomic_bytes(path,stream.getvalue().encode("utf-8"))


def generate_submission():
    frozen=frozen_identity()
    require((STATE/"audit_results.json").exists(),"Final audit receipt missing")
    require(load_json(STATE/"audit_results.json")["frozen_sha256"]==file_sha256(experiment.FREEZE),"Audit freeze differs")
    final_models=load_json(STATE/"final_models.json")
    require(final_models["frozen_sha256"]==file_sha256(experiment.FREEZE),"Final model identity differs")
    output=STATE/"submission"
    if (output/"receipt.json").exists():
        receipt=load_json(output/"receipt.json")
        require(receipt["submission_sha256"]==file_sha256(output/"submission.csv"),"Submission modified")
        return
    with (ROOT/"data/sample_submission.csv").open(encoding="utf-8-sig",newline="") as handle:
        template=list(csv.DictReader(handle))
    identifiers=[row["image_id"] for row in template]
    require(len(identifiers)==len(set(identifiers))==1000,"Submission template differs")
    require(all(Path(identifier).name==identifier for identifier in identifiers),"Unsafe test ID")
    rows=[{"image_id":identifier,"image_path":f"dataset/test/{identifier}","split":"test"} for identifier in identifiers]
    experiment.reject_other_gpu_jobs()
    with experiment.run_lock(ROOT/"research/gpu_operation"):
        experiment.reject_other_gpu_jobs()
        group_probabilities=[]
        model_receipts={}
        for group in final_models["groups"]:
            probabilities=[]
            for run_name in group:
                directory=ROOT/"runs"/run_name
                config=experiment.validate_config(load_json(directory/"config.json"))
                require(config["purpose"]=="final" and load_json(directory/"result.json")["state"]=="completed","Incomplete final model")
                prediction_path=output/"per_model"/f"{run_name}.csv"
                checkpoint_path=directory/"final.pt"
                checksum=file_sha256(checkpoint_path)
                if prediction_path.exists():
                    require(load_json(prediction_path.with_suffix(".json"))["checkpoint_sha256"]==checksum,"Prediction checkpoint differs")
                    predictions=experiment.read_predictions(prediction_path)
                else:
                    experiment.setup(config["seed"])
                    checkpoint=torch.load(checkpoint_path,map_location="cpu",weights_only=False)
                    require(checkpoint["config"]==config and checkpoint["config_sha256"]==experiment.digest(config),"Final checkpoint differs")
                    model=experiment.build(config).to("cuda")
                    model.load_state_dict(checkpoint["model"])
                    loader,_=experiment.evaluation_loader(rows,config,("identity",),"test")
                    metrics,predictions=experiment.evaluate_model(model,loader,config)
                    require(not metrics,"Test labels must not be scored")
                    prediction_path.parent.mkdir(parents=True,exist_ok=True)
                    legacy.write_predictions(prediction_path,predictions)
                    experiment.immutable_json(prediction_path.with_suffix(".json"),{"checkpoint_sha256":checksum,
                                              "config_sha256":experiment.digest(config),"time":experiment.now()})
                    del model,checkpoint,loader
                    torch.cuda.empty_cache()
                require([row["image_id"] for row in predictions]==identifiers,"Test prediction order differs")
                require(file_sha256(checkpoint_path)==checksum,"Final checkpoint modified")
                probabilities.append(np.exp(-np.logaddexp(0,-np.asarray([row["logit"] for row in predictions]))))
                model_receipts[run_name]={"checkpoint_sha256":checksum,"predictions_sha256":file_sha256(prediction_path)}
                print(json.dumps({"event":"test_prediction","run_id":run_name,"images":len(predictions)}),flush=True)
            group_probabilities.append(np.mean(probabilities,axis=0))
        probability=np.mean(group_probabilities,axis=0)
        require(np.isfinite(probability).all(),"Nonfinite final probability")
        submission=[{"image_id":identifier,"label":int(value>=.5)} for identifier,value in zip(identifiers,probability)]
        write_csv(output/"submission.csv",submission)
        write_csv(output/"probabilities.csv",[{"image_id":identifier,"probability_ai":float(value)} for identifier,value in zip(identifiers,probability)])
        experiment.immutable_json(output/"receipt.json",{"time":experiment.now(),"frozen_sha256":file_sha256(experiment.FREEZE),
                                  "models":model_receipts,"images":1000,"template_sha256":file_sha256(ROOT/"data/sample_submission.csv"),
                                  "submission_sha256":file_sha256(output/"submission.csv"),"threshold_probability":.5,
                                  "test_based_fitting":False,"kaggle_submitted":False})


def generate_report():
    frozen=frozen_identity()
    from robust_v3_figures import generate_figures
    generate_figures()
    from robust_v3_analysis import generate_analysis
    if not (STATE/"paired_analysis.json").exists():
        generate_analysis()
    results=[]
    for directory in sorted((ROOT/"runs").glob("V3_*")):
        if not (directory/"result.json").exists():
            continue
        config=experiment.validate_config(load_json(directory/"config.json"))
        result=load_json(directory/"result.json")
        best=result["best"]
        environment=load_json(directory/"environment.json")
        item={"run_id":directory.name,"model":config["model"],"entry":config["entry"],"augmentation":config["augmentation"],
              "norm":config["norm"],"loss":config["loss"],"seed":config["seed"],"best_epoch":best["epoch"],
              "robust_accuracy":best["robust_accuracy"],"robust_bce":best["robust_bce"],"worst_accuracy":best["worst_accuracy"],
              "identity_accuracy":best["identity_accuracy"],"minutes":result["wall_seconds"]/60,
              "parameters":environment["parameters"]}
        for condition in CONDITIONS:
            item[f"accuracy_{condition}"]=best["conditions"][condition]["accuracy"]
        results.append(item)
    write_csv(STATE/"all_runs.csv",results)
    audit=load_json(STATE/"audit_results.json")
    phases={path.stem:load_json(path) for path in STATE.glob("phase*.json")}
    phases.update({path.stem:load_json(path) for path in (STATE/"combination.json",STATE/"transfer.json") if path.exists()})
    summary={"time":experiment.now(),"protocol_sha256":file_sha256(experiment.PROTOCOL),"freeze":frozen,
             "development_runs":results,"phases":phases,"audit":audit,
             "research_training_minutes":sum(item["minutes"] for item in results),
             "submission":load_json(STATE/"submission/receipt.json"),"not_a_leaderboard_result":True}
    if not (STATE/"final_report.json").exists():
        experiment.immutable_json(STATE/"final_report.json",summary)
    lines=["# PJ3稳健检测完整实验报告", "", "全部模型随机初始化，不使用外部图像。测试元数据已做过只读检查；未以测试像素拟合权重、归一化、阈值或集成。", "",
           "## 固定评价口径", "", "主指标为JPEG95/JPEG85/JPEG75/resize075/resize075→JPEG95/resize075→JPEG75六条件Accuracy等权均值。无额外处理单列。每张原图每条件只计一次，阈值logit0；每5轮选模，平分取更低平均BCE，再平分取较早轮。", "",
           "历史99%使用原图选模，与本轮协议不同，不能混排为同一消融对照。NPR/FreqNet使用native128去重五裁块平均logit；Swin使用global256单视图，骨干比较是完整系统比较。", "",
           "## 正式开发实验", "", "| 模型/入口/增强/归一化/损失 | Seed | 稳健Accuracy | 正常Accuracy | 最差条件 | 最佳轮 |", "|---|---:|---:|---:|---:|---:|"]
    for item in results:
        label="/".join(str(item[key]) for key in ("model","entry","augmentation","norm","loss"))
        lines.append(f"| {label} | {item['seed']} | {100*item['robust_accuracy']:.4f}% | {100*item['identity_accuracy']:.4f}% | {100*item['worst_accuracy']:.4f}% | {item['best_epoch']} |")
    lines += ["", "## 预先登记的机制判断", ""]
    for name in ("phaseD","phaseE","combination","transfer"):
        if name in phases:
            lines.append(f"- {name}："+json.dumps(phases[name].get("verdict",phases[name].get("reason",{})),ensure_ascii=False))
    lines += ["", "所有计划执行及失败事件见research/queues/robust_v3/events.jsonl；未确认的单seed结果不作稳定增益主张。三seed共享同一开发图集，不是3600张独立图。", "",
              "## 冻结后的完整系统评估", "", "最终候选按开发结果冻结，未根据audit调整入口、阈值、权重或停止轮数。下表是固定集成方案的实际逐图分数，不是三个seed分数的简单平均。", "",
              "| 划分/套件/条件 | 普通基线 | 最终候选 |", "|---|---:|---:|"]
    for scope,value in audit["evaluations"].items():
        for condition in value["selected"]:
            lines.append(f"| {scope}/{condition} | {100*value['baseline'][condition]['accuracy']:.4f}% | {100*value['selected'][condition]['accuracy']:.4f}% |")
    lines += ["", "## 最终训练与交付", ""]
    for item in frozen["selected_recipes"]:
        config=item["config"]
        lines.append("- 配方："+"/".join(experiment.recipe_key(config))+f"；全8000张有标签图，三个seed，各训练至冻结的第{item['final_epoch']}轮，保留150轮学习率调度。")
    lines += ["", "submission/submission.csv包含1000个唯一测试ID和二分类标签；概率及每模型预测独立保存。尚未自动上传Kaggle，因此没有榜单分数。", "",
              "代码、哈希配置、source_snapshot、每epoch日志、best/last、最终final.pt和评估收据均保留。all_runs.csv含所有逐条件开发分数。", "",
              f"开发正式训练合计{summary['research_training_minutes']:.2f}分钟；健康检查、独立重评及最终训练另见各日志。", "",
              "## 证据边界", "", "共同编码不能清除先前压缩历史。来源和生成器标识不足，audit仍来自同一标注池；处理稳健性不等于未见生成器泛化。测试编码群与真假标签关系未知，没有按编码、尺寸或文件名分流。JS一致性、排序和Hungarian均有成熟先例，不能仅凭使用这些组件主张首创。"]
    experiment.atomic_bytes(STATE/"final_report.md",("\n".join(lines)+"\n").encode("utf-8"))
    manifest={"time":experiment.now(),"files":{str(path.relative_to(ROOT)):file_sha256(path) for path in
               [experiment.PROTOCOL,experiment.FREEZE,STATE/"final_models.json",STATE/"submission/submission.csv",STATE/"final_report.md",STATE/"all_runs.csv"]}}
    if not (STATE/"delivery_manifest.json").exists():
        experiment.immutable_json(STATE/"delivery_manifest.json",manifest)
    from robust_v3_paper import generate_paper
    generate_paper(summary)
    print(json.dumps({"event":"final_report","path":str(STATE/"final_report.md")}),flush=True)


def main():
    parser=argparse.ArgumentParser(description="Frozen final inference and report generation")
    parser.add_argument("command",choices=("predict","report"))
    arguments=parser.parse_args()
    if arguments.command=="predict":
        generate_submission()
    else:
        generate_report()


if __name__=="__main__":
    main()
