import copy
import json
from pathlib import Path
import sys
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/"scripts"))

import baseline_v4 as core
import baseline_v4_study as study
from baseline_v4_data import require
from baseline_v4_reporting import export_findings
from canonical95 import run_lock
from src.data import file_sha256


TARGET=core.STATE/"npr_only_followup"


def summarize(decision,confirmation):
    runs=[]
    for path in sorted((ROOT/"runs").glob("V4_*/result.json")):
        result=core.load_json(path)
        config=core.load_json(path.parent/"config.json")
        if config["diagnostic"]:
            continue
        runs.append({"run_id":config["run_id"],"recipe":config["recipe"],"scope":config["scope"],"seed":config["seed"],
                     "selected_step":result["selected_step"],"accuracy":result["selected_metrics"]["accuracy"],"bce":result["selected_metrics"]["bce"],
                     "minutes":result["wall_seconds"]/60})
    summary={"time":core.now(),"decision":decision,"confirmation":confirmation,"runs":runs,
             "stop_reason":"offline_gates_passed" if confirmation["passed"] else "offline_confirmation_failed",
             "scope_completed":True,"innovation_deferred":"content-conditioned detail statistics",
             "test_prediction_generated":(core.STATE/"submission/receipt.json").exists(),"historically_observed_pool":True,
             "scope_amendment":"user requested skipping further Swin training; NPR-only candidate locked before confirmation",
             "original_pilot":"pilot_decision.json","interrupted_attempt":"runs/V4_main_S0_s29/last.pt"}
    core.write_csv(core.STATE/"runs.csv",runs)
    core.atomic_json(core.STATE/"summary.json",summary)
    export_findings(summary)
    lines=["# v4诊断与NPR确认结果", "", "用户要求先跳过Swin后，停止剩余Swin训练/融合确认，已有模型与中断检查点完整保留。原始筛选结果见 pilot_decision.json，修订后的单NPR选择见 npr_only_followup/decision.json。", "", "## 主选择集", "", "| NPR方案 | 原图Accuracy | BCE |", "|---|---:|---:|"]
    for item in sorted(decision["candidates"],key=study.rank_key):
        metrics=item["metrics"]["identity"]
        lines.append(f"| {item['spec']['name']} | {100*metrics['accuracy']:.3f}% | {metrics['bce']:.6f} |")
    lines.extend(["", "## 冻结后的确认", "", f"候选：{decision['selected']['spec']['name']}。停止原因：{summary['stop_reason']}。", "", "| 主confirm原图 | Accuracy | BCE | 真图召回 | AI召回 |", "|---|---:|---:|---:|---:|"])
    for name in ("baseline","candidate"):
        metrics=confirmation["main"][name]["identity"]
        lines.append(f"| {name} | {100*metrics['accuracy']:.3f}% | {metrics['bce']:.6f} | {100*metrics['real_recall']:.3f}% | {100*metrics['fake_recall']:.3f}% |")
    lines.extend(["", "| 确认门槛 | 结果 |", "|---|---|"])
    for key,passed in confirmation["gates"].items():
        lines.append(f"| {key} | {'通过' if passed else '未通过'} |")
    lines.extend(["", "| 尺寸/导出代理折 | 原图Balanced Accuracy差值（百分点） |", "|---|---:|"])
    for fold in confirmation["proxy_folds"]:
        lines.append(f"| {fold['scope']} | {fold['identity_bacc_delta_pp']:+.3f} |")
    intervals=confirmation["main"]["paired_identity"]
    lines.extend(["", f"主确认集配对变化：{intervals['delta_pp']:+.3f}点；5000次组级分层bootstrap 95%区间 {intervals['percentile95_pp']}。该区间条件于已经选定的模型，不包含训练和筛选不确定性。", "", "所有8000张标注图历史已接触。四折仅seed17，代表假图尺寸/导出群留出，不是已知生成器或外部来源测试。原始数据、v3源代码/权重及论文均保留。本轮没有预训练、外部图像、测试拟合或自动上传。", "", "内部取块与四角取块使用相同权重，因而这里的差异是固定五视图预算下的取块位置效应；不能因此声称解决了未知生成器检测。N1增强组合和多尺度方案的负结果保留在参数效应表。", "", "全部门槛通过才生成测试CSV；任一失败即停止，不追试确认集。诊断结论见 diagnosis/诊断结论.md 与 diagnosis/visual_review.md；训练曲线、逐图预测、全部30个评估点检查点和中断记录均可复查。"])
    core.atomic_bytes(core.STATE/"结果报告.md",("\n".join(lines)+"\n").encode("utf-8"))
    handoff=core.load_json(core.STATE/"handoff.json")
    handoff["interrupted_swin"]={"run_id":"V4_main_S0_s29","preserved":True,"resume_planned":False,"reason":"user instruction to skip Swin"}
    core.atomic_json(core.STATE/"handoff.json",handoff)
    return summary


def main():
    require(core.load_json(core.STATE/"protocol.json")==core.PROTOCOL,"Original fixed evaluation protocol changed")
    for name in ("selfcheck","health"):
        checked=core.load_json(core.STATE/"checks"/f"{name}.json")
        require(checked["passed"] and checked["dependencies"]==core.dependencies(),f"Stale {name}")
    require(core.load_json(core.STATE/"diagnosis/visual_review.json")["reviewed_images"]==200,"Visual review incomplete")
    require(core.load_json(core.STATE/"diagnosis/gpu_diagnostics.json")["dependencies"]==core.dependencies(),"GPU diagnosis stale")
    require((core.STATE/"swin_skip_receipt.json").exists(),"Missing explicit Swin skip receipt")
    source=file_sha256(Path(__file__))
    with run_lock(core.STATE/"queue"):
        try:
            if (TARGET/"decision.json").exists():
                decision=core.load_json(TARGET/"decision.json")
                require(decision["followup_source_sha256"]==source and decision["dependencies"]==core.dependencies(),"Followup identity changed")
            else:
                require(not (core.STATE/"candidate_freeze.json").exists(),"Cannot change candidate after confirmation freeze")
                original=core.load_json(core.STATE/"pilot_decision.json")
                decision=copy.deepcopy(original)
                decision["candidates"]=[item for item in original["candidates"] if all(group["recipe"]!="S0" for group in item["spec"]["groups"])]
                decision["selected"]=min(decision["candidates"],key=study.rank_key)
                decision["reason"]="explicit_user_requested_skip_swin_before_confirmation"
                decision["followup_source_sha256"]=source
                decision["original_decision_sha256"]=file_sha256(core.STATE/"pilot_decision.json")
                decision["time"]=core.now()
                decision["passed_pilot"]=decision["selected"]["metrics"]["identity"]["accuracy"]>decision["baseline"]["metrics"]["identity"]["accuracy"]
                core.immutable_json(TARGET/"decision.json",decision)
            require(decision["passed_pilot"],"NPR-only candidate did not improve pilot identity")
            study.event({"event":"user_scope_amendment","skipped":"further Swin training and fusion","candidate":decision["selected"]["spec"]["name"],"source_sha256":source})
            frozen=study.freeze_candidate(decision)
            if not (TARGET/"freeze_receipt.json").exists():
                identities={}
                for seed in (17,29,43):
                    run_id=f"V4_main_N0_s{seed}"
                    result=core.load_json(ROOT/"runs"/run_id/"result.json")
                    identities[run_id]={"selected_step":result["selected_step"],"checkpoint_sha256":result["checkpoint_sha256"]}
                core.immutable_json(TARGET/"freeze_receipt.json",{"time":core.now(),"decision_sha256":file_sha256(TARGET/"decision.json"),"candidate_freeze_sha256":file_sha256(core.STATE/"candidate_freeze.json"),"source_sha256":source,"main_models":identities,"no_outer_scores_seen_before_freeze":True})
            confirmation=study.confirm(frozen)
            if confirmation["passed"]:
                study.predict()
            summary=summarize(decision,confirmation)
            core.atomic_json(core.STATE/"queue/status.json",{"state":"completed","time":core.now(),"stop_reason":summary["stop_reason"],"scope":"NPR-only user amendment"})
            study.event({"event":"all_completed","stop_reason":summary["stop_reason"],"scope":"NPR-only"})
            print(json.dumps({"completed":True,"stop_reason":summary["stop_reason"]}),flush=True)
        except BaseException as error:
            core.atomic_json(core.STATE/"queue/status.json",{"state":"failed","time":core.now(),"error":repr(error),"traceback":traceback.format_exc(),"entrypoint":"npr_followup_v4.py"})
            raise


if __name__=="__main__":
    main()
