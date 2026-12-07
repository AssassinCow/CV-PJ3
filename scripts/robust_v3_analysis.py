import csv
import json
from pathlib import Path
import sys

import numpy as np


ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
import robust_v3 as experiment
from robust_v3_data import CONDITIONS, HOLDOUT, SELECTION
from src import train as legacy
from src.data import file_sha256


def sample_statistics(values):
    return {"values":values,"mean":float(np.mean(values)),"sample_sd":float(np.std(values,ddof=1)) if len(values)>1 else None,
            "n_seeds":len(values),"unit":"training_seed_on_same_fixed_images"}


def transitions(first,second):
    old={row["image_id"]:row for row in first}
    new={row["image_id"]:row for row in second}
    experiment.require(old.keys()==new.keys(),"Transition IDs differ")
    fixed,regressed,flips=[],[],[]
    for identifier,row in old.items():
        candidate=new[identifier]
        experiment.require(row["label"]==candidate["label"] and row["group_id"]==candidate["group_id"],"Paired metadata differs")
        old_correct=row["prediction"]==row["label"]
        new_correct=candidate["prediction"]==candidate["label"]
        if old_correct and not new_correct:
            regressed.append(identifier)
        if new_correct and not old_correct:
            fixed.append(identifier)
        if candidate["prediction"]!=row["prediction"]:
            flips.append(identifier)
    return {"fixed_count":len(fixed),"regressed_count":len(regressed),"net_correct":len(fixed)-len(regressed),
            "flip_count":len(flips),"flip_rate":len(flips)/len(old),"fixed_ids":fixed,"regressed_ids":regressed}


def paired_group_interval(first,second,conditions=SELECTION):
    first_map={(row["condition"],row["image_id"]):row for row in first if row["condition"] in conditions}
    second_map={(row["condition"],row["image_id"]):row for row in second if row["condition"] in conditions}
    experiment.require(first_map.keys()==second_map.keys(),"Interval IDs/conditions differ")
    groups={}
    for key,old in first_map.items():
        new=second_map[key]
        group=groups.setdefault(old["group_id"],[0,0])
        group[0]+=int(new["prediction"]==new["label"])-int(old["prediction"]==old["label"])
        group[1]+=1
    values=np.asarray(list(groups.values()),dtype=np.float64)
    random=np.random.default_rng(20261121)
    estimates=[]
    for start in range(0,5000,100):
        selection=random.integers(0,len(values),size=(100,len(values)))
        chosen=values[selection].sum(axis=1)
        estimates.extend((100*chosen[:,0]/chosen[:,1]).tolist())
    return {"delta_pp":float(100*values[:,0].sum()/values[:,1].sum()),
            "percentile95_pp":[float(value) for value in np.quantile(estimates,[.025,.975])],
            "bootstrap_replicates":5000,"random_seed":20261121,"resampling_unit":"manifest_group_id; all conditions of an image stay together",
            "independent_groups":len(values),"conditions":list(conditions),
            "limitations":"Conditional on frozen trained models and current sources; excludes retraining/model-selection uncertainty; no multiple-comparison correction"}


def generate_analysis():
    state=ROOT/"research/robust_v3"
    experiment.require(experiment.FREEZE.exists() and (state/"audit_results.json").exists(),"Analysis requires frozen completed audit")
    families={}
    inputs={}
    for directory in sorted((ROOT/"runs").glob("V3_*")):
        if not (directory/"result.json").exists():
            continue
        config=experiment.validate_config(experiment.load_json(directory/"config.json"))
        result=experiment.load_json(directory/"result.json")
        key="/".join(experiment.recipe_key(config))
        families.setdefault(key,[]).append((config,result,directory))
        inputs[str((directory/"predictions_dev.csv").relative_to(ROOT))]=file_sha256(directory/"predictions_dev.csv")
    cohorts={}
    for key,items in families.items():
        items.sort(key=lambda item:item[0]["seed"])
        cohorts[key]={"seeds":[item[0]["seed"] for item in items],
                      "robust_accuracy":sample_statistics([item[1]["best"]["robust_accuracy"] for item in items]),
                      "identity_accuracy":sample_statistics([item[1]["best"]["identity_accuracy"] for item in items]),
                      "conditions":{condition:{metric:sample_statistics([item[1]["best"]["conditions"][condition][metric] for item in items])
                                                for metric in experiment.METRICS} for condition in CONDITIONS}}
    paired={}
    for split in ("dev","audit"):
        for suite,conditions in (("selection",CONDITIONS),("holdout",HOLDOUT)):
            directory=state/"ensemble_evaluations"/split/suite
            first=experiment.read_predictions(directory/"baseline.csv")
            second=experiment.read_predictions(directory/"selected.csv")
            name=f"{split}_{suite}"
            paired[name]={"conditions":{condition:transitions([row for row in first if row["condition"]==condition],
                                                              [row for row in second if row["condition"]==condition]) for condition in conditions},
                          "group_interval":paired_group_interval(first,second,SELECTION if suite=="selection" else HOLDOUT)}
            for label in ("baseline","selected"):
                path=directory/f"{label}.csv"
                inputs[str(path.relative_to(ROOT))]=file_sha256(path)
    result={"time":experiment.now(),"cohorts":cohorts,"complete_system_paired_results":paired,"input_sha256":inputs,
            "script_sha256":file_sha256(Path(__file__)),"method":"Seed SD and paired original-image/group transitions; group bootstrap keeps processing variants together"}
    experiment.immutable_json(state/"paired_analysis.json",result)
    lines=["# 三种子与逐图配对分析", "", "样本标准差描述训练种子变化；单seed的SD为缺失，不设为零。同1200图不同条件/种子不当作独立新增样本。", "",
           "| 配方 | 种子数 | 稳健Accuracy均值 | 样本SD(pp) | 正常Accuracy均值 |", "|---|---:|---:|---:|---:|"]
    for key,item in cohorts.items():
        deviation=item["robust_accuracy"]["sample_sd"]
        deviation_text="未确认" if deviation is None else f"{100*deviation:.4f}"
        lines.append(f"| {key} | {len(item['seeds'])} | {100*item['robust_accuracy']['mean']:.4f}% | {deviation_text} | {100*item['identity_accuracy']['mean']:.4f}% |")
    lines += ["", "## 冻结完整系统的成组配对区间", "", "同图各处理条件一起重采样，5000次，固定随机种子20261121。区间条件于已经训练和选定的模型，不含重新训练/选模不确定性；未做多重比较校正。", "",
              "| 数据/套件 | 准确率差(pp) | 配对bootstrap95%区间(pp) |", "|---|---:|---:|"]
    for name,item in paired.items():
        interval=item["group_interval"]
        lines.append(f"| {name} | {interval['delta_pp']:+.4f} | [{interval['percentile95_pp'][0]:+.4f}, {interval['percentile95_pp'][1]:+.4f}] |")
    lines += ["", "## 逐条件修正与回退", "", "| 数据/条件 | 旧错新对 | 旧对新错 | 净修正 | 翻转率 |", "|---|---:|---:|---:|---:|"]
    for name,item in paired.items():
        for condition,transition in item["conditions"].items():
            lines.append(f"| {name}/{condition} | {transition['fixed_count']} | {transition['regressed_count']} | {transition['net_correct']:+d} | {100*transition['flip_rate']:.2f}% |")
    lines += ["", "逐图ID与输入SHA256见paired_analysis.json。来源相关性超出manifest分组的部分仍不能由此区间覆盖。"]
    experiment.atomic_bytes(state/"paired_analysis.md",("\n".join(lines)+"\n").encode("utf-8"))
    return result


if __name__=="__main__":
    generate_analysis()
