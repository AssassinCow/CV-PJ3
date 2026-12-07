import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BASES = ["npr", "freqnet", "convnext", "swin"]


def save_config(path, config):
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != config:
            raise ValueError(f"Refusing to overwrite different configuration: {path}")
    else:
        path.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return str(path.relative_to(ROOT))


def completed_config(path):
    config = json.loads(path.read_text(encoding="utf-8"))
    result_path = ROOT / "runs" / config["run_id"] / "result.json"
    if not result_path.exists():
        raise ValueError(f"Parent has not completed: {config['run_id']}")
    result = json.loads(result_path.read_text(encoding="utf-8"))
    if result["state"] != "completed":
        raise ValueError(f"Parent result is incomplete: {config['run_id']}")
    return config


def main():
    parser = argparse.ArgumentParser(description="Prepare isolated, explicitly named experiment configs; never trains.")
    parser.add_argument("stage", choices=["jpeg", "jpeg_all", "repeat", "pairing"])
    parser.add_argument("--parent", type=Path)
    arguments = parser.parse_args()
    outputs = []
    if arguments.stage == "jpeg":
        for index, name in enumerate(BASES, start=1):
            config = json.loads((ROOT / "configs" / f"{name}_base_s17.json").read_text(encoding="utf-8"))
            config["run_id"] = f"B{index + 4:02d}_{name}_jpeg_s17"
            config["jpeg_probability"] = 0.3
            outputs.append(save_config(ROOT / "configs" / f"{name}_jpeg_s17.json", config))
    else:
        if arguments.parent is None:
            parser.error("repeat and pairing require an explicitly selected completed --parent config")
        parent_path = arguments.parent if arguments.parent.is_absolute() else ROOT / arguments.parent
        parent = completed_config(parent_path)
        if parent.get("pairing", "none") != "none" or parent["seed"] != 17:
            raise ValueError("Parent must be the selected seed17 BCE baseline")
        if arguments.stage == "jpeg_all":
            config = {**parent, "jpeg_probability": 1.0,
                      "run_id": parent["run_id"].removesuffix("_s17") + "_jpeg_all_s17"}
            outputs.append(save_config(ROOT / "configs" / (parent_path.stem.removesuffix("_s17") + "_jpeg_all_s17.json"), config))
        elif arguments.stage == "repeat":
            for seed in (29, 43):
                config = {**parent, "seed": seed, "run_id": parent["run_id"].removesuffix("_s17") + f"_s{seed}"}
                outputs.append(save_config(ROOT / "configs" / (parent_path.stem.removesuffix("_s17") + f"_s{seed}.json"), config))
        else:
            for seed in (17, 29, 43):
                for pairing in ("random", "matched"):
                    config = {**parent, "seed": seed, "pairing": pairing, "pair_weight": 0.1, "pair_margin": 0.0,
                              "run_id": parent["run_id"].removesuffix("_s17") + f"_{pairing}_s{seed}"}
                    filename = parent_path.stem.removesuffix("_s17") + f"_{pairing}_s{seed}.json"
                    outputs.append(save_config(ROOT / "configs" / filename, config))
    print(json.dumps({"stage": arguments.stage, "configs": outputs, "training_started": False}, indent=2))


if __name__ == "__main__":
    main()
