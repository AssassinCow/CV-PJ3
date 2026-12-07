import hashlib
import json
from pathlib import Path
import sys
import zipfile


ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
import robust_v3 as experiment


def checksum(path):
    digest=hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda:handle.read(1024*1024),b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_package():
    state=ROOT/"research/robust_v3"
    checked=experiment.load_json(state/"delivery_check.json")
    experiment.require(checked["passed"],"Delivery verification missing")
    experiment.require(checked["pdf_sha256"]==checksum(ROOT/"report/robust_v3/main.pdf"),"Verified PDF changed")
    reviewed=experiment.load_json(ROOT/"report/robust_v3/visual_review.json")
    experiment.require(reviewed["pdf_sha256"]==checked["pdf_sha256"],"Visual review refers to another PDF")
    experiment.require(checked["submission_sha256"]==checksum(state/"submission/submission.csv"),"Verified submission changed")
    files=set()

    def include(path):
        path=ROOT/path
        experiment.require(path.is_file(),f"Missing package input {path}")
        files.add(path)

    for name in experiment.dependencies():
        include(Path(name))
    for pattern in ("scripts/robust_v3*.py","src/models/upstream/*","src/models/*.md","configs/robust_v3/*.json",
                    "splits/*.json","analysis/robust_v3_figures/*","research/robust_v3/*.json","research/robust_v3/*.md",
                    "research/robust_v3/*.csv","research/robust_v3/submission/*.csv","research/robust_v3/submission/*.json",
                    "research/robust_v3/submission/per_model/*","research/queues/robust_v3/*.log","research/queues/robust_v3/*.jsonl",
                    "report/robust_v3/*","report/cvpr2027_template/*"):
        for path in ROOT.glob(pattern):
            if path.is_file() and not path.name.startswith("compile_probe"):
                files.add(path)
    for directory in (ROOT/"analysis/robust_v3",state/"checks",state/"ensemble_evaluations"):
        for path in directory.rglob("*"):
            if path.is_file() and path.suffix in {".json",".csv",".md"}:
                files.add(path)
    for pattern in ("runs/V3_*","runs/F3_*"):
        for directory in ROOT.glob(pattern):
            for path in directory.rglob("*"):
                if path.is_file() and path.suffix in {".json",".jsonl",".csv",".py",".md"} and "__pycache__" not in path.parts:
                    files.add(path)
    final_models=experiment.load_json(state/"final_models.json")
    for group in final_models["groups"]:
        for run_name in group:
            include(Path("runs")/run_name/"final.pt")
    for name in ("README.md","release/robust_v3/README_提交说明.md","report/references_verified.bib","report/citation_sources.json",
                 "data/README.md","data/sample_submission.csv","research/contract.md","research/data_provenance_recheck.md",
                 "research/test_encoding_verification_20261121.md","scripts/evaluate_dev.py","configs/npr_base_s17.json",
                 "实验规划/PJ3完整稳健实验方案_v3_20261121.md"):
        include(Path(name))
    entries={str(path.relative_to(ROOT)).replace("\\","/"):{"sha256":checksum(path),"bytes":path.stat().st_size} for path in sorted(files)}
    manifest={"time":experiment.now(),"files":entries,"training_images_included":False,"test_images_included":False,
              "final_checkpoints":sum(len(group) for group in final_models["groups"]),"script_sha256":checksum(Path(__file__)),
              "historical_development_checkpoints_included":False,"verified_pdf_sha256":checked["pdf_sha256"],
              "verified_submission_sha256":checked["submission_sha256"]}
    output=ROOT/"release/robust_v3"
    output.mkdir(parents=True,exist_ok=True)
    destination=output/"PJ3_v3_code_logs_checkpoints.zip"
    experiment.require(not destination.exists(),"Release archive already exists; preserve existing release")
    temporary=destination.with_suffix(".partial")
    experiment.require(not temporary.exists(),"Partial release exists; inspect before rebuilding")
    with zipfile.ZipFile(temporary,"x",compression=zipfile.ZIP_DEFLATED,compresslevel=1,allowZip64=True) as archive:
        for name in entries:
            archive.write(ROOT/name,name)
        archive.writestr("PACKAGE_MANIFEST.json",json.dumps(manifest,ensure_ascii=False,indent=2).encode("utf-8"))
    with zipfile.ZipFile(temporary) as archive:
        experiment.require(archive.testzip() is None,"ZIP CRC verification failed")
        experiment.require(set(archive.namelist())==set(entries)|{"PACKAGE_MANIFEST.json"},"ZIP file coverage differs")
        for name,item in entries.items():
            digest=hashlib.sha256()
            with archive.open(name) as handle:
                for chunk in iter(lambda:handle.read(1024*1024),b""):
                    digest.update(chunk)
            experiment.require(digest.hexdigest()==item["sha256"],f"Archived file hash differs {name}")
    temporary.replace(destination)
    experiment.atomic_json(output/"package_receipt.json",{
        "time":experiment.now(),"archive":str(destination.relative_to(ROOT)),"archive_sha256":checksum(destination),
        "archive_bytes":destination.stat().st_size,"files":len(entries),"final_checkpoints":manifest["final_checkpoints"],
        "all_archive_members_sha256_verified":True,"crc_verified":True,"script_sha256":manifest["script_sha256"],
        "pdf_sha256":checked["pdf_sha256"],"submission_sha256":checked["submission_sha256"],"uploaded":False
    })
    print(json.dumps({"archive":str(destination),"files":len(entries),"mebibytes":destination.stat().st_size/2**20,"verified":True}),flush=True)


if __name__=="__main__":
    build_package()
