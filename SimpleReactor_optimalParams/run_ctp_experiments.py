"""运行 CTP 的 PINN、DE-PINN、TL-PINN 与 ATL-DEPINN 对比实验。"""

import argparse
import csv
import importlib.util
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

import SimpleReactor_Model as pretrain_model
import SimpleReactor_Model_retrain as retrain_model


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = Path(__file__).resolve().parent / "experiment_results_moments_v2"
DATA_DIR = RESULTS_DIR / "datasets"
CHECKPOINT_DIR = RESULTS_DIR / "checkpoints"

GRADE_PARAMETERS = {
    "C1": np.array([0.85, 0.50, 0.50, 0.0010, 0.90]),
    "C2": np.array([0.92, 0.45, 0.50, 0.0010, 0.82]),
    "C3": np.array([0.94, 0.43, 0.40, 0.0012, 0.81]),
}

TARGET_WEIGHTS = [
    1e8, 1e9, 1e2, 1e8, 1e8, 1e2, 1e-6, 1e7, 1e2, 1e-4,
    1e10, 1e2, 1e-6, 1e9, 1e3, 1e-4,
]
PRETRAIN_WEIGHTS = TARGET_WEIGHTS
PARAMETER_INITIALIZATION = np.array([0.7, 0.4, 0.4, 0.0005, 0.8])
LAYERS = [1, 100, 100, 100, 100, 100, 13]


def configure_results_dir(directory_name):
    """切换实验输出目录，避免不同实验方案相互覆盖。"""
    global RESULTS_DIR, DATA_DIR, CHECKPOINT_DIR
    RESULTS_DIR = Path(__file__).resolve().parent / directory_name
    DATA_DIR = RESULTS_DIR / "datasets"
    CHECKPOINT_DIR = RESULTS_DIR / "checkpoints"


def import_simulator():
    """加载原有 CSTR 仿真器，避免复制 13 维动力学方程。"""
    module_path = PROJECT_ROOT / "SimpleReactor_Model" / "SimpleReactor_Model.py"
    spec = importlib.util.spec_from_file_location("ctp_simulator", module_path)
    simulator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(simulator)
    return simulator


def generate_grade_datasets():
    """生成三个工况的轨迹、时间和真实参数。"""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    simulator = import_simulator()
    for grade, parameters in GRADE_PARAMETERS.items():
        path = DATA_DIR / f"{grade}.npz"
        simulator.generate_dataset(path, parameters)


def load_grade(grade):
    """读取一个工况并将时间缩放到 PINN 的训练尺度。"""
    data = np.load(DATA_DIR / f"{grade}.npz")
    return {
        "time": data["time"].astype(np.float32) / 100.0,
        "state": data["state"].astype(np.float32),
        "params": data["params"].astype(np.float32),
    }


def set_seed(seed):
    """固定观测抽样和网络初始化。"""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_observations(data, ratio, seed, noise_level):
    """按时间顺序抽样目标域观测，并可注入相对高斯噪声。"""
    rng = np.random.default_rng(seed)
    count = max(2, int(len(data["time"]) * ratio))
    indices = np.sort(rng.choice(len(data["time"]), count, replace=False))
    observation = data["state"][indices].copy()
    if noise_level > 0.0:
        scale = np.maximum(np.abs(observation[:, 7:10]).mean(axis=0), 1e-12)
        observation[:, 7:10] += rng.normal(
            0.0,
            noise_level * scale,
            size=observation[:, 7:10].shape,
        )
    return observation, data["time"][indices]


def mmd2(source_features, target_features, scale, bandwidth):
    """使用现有的多尺度高斯核 MMD² 实现比较两个工况。"""
    sys.path.insert(0, str(PROJECT_ROOT / "MMD_basis"))
    from MMD_basis_label import MMD_loss

    source_tensor = torch.from_numpy(source_features / scale).float()
    target_tensor = torch.from_numpy(target_features / scale).float()
    loss = MMD_loss(kernel_mul=2.0, kernel_num=5)
    loss.fix_sigma = bandwidth
    return loss(source_tensor, target_tensor).item()


def save_checkpoint(model, path):
    """保存可用于目标域微调的源域模型。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.dnn, path)


def train_source(grade, seed, epochs, device):
    """在源工况上预训练并保存 checkpoint。"""
    set_seed(seed)
    data = load_grade(grade)
    observation, observation_time = select_observations(data, 0.30, seed, 0.0)
    model = pretrain_model.PINN_Model(
        data["state"],
        data["time"],
        observation,
        observation_time,
        data["state"][0],
        data["time"][0],
        PARAMETER_INITIALIZATION.copy(),
        device,
        LAYERS,
        epochs,
        PRETRAIN_WEIGHTS,
        1e-3,
    )
    summary = model.train()
    path = CHECKPOINT_DIR / f"{grade}_seed{seed}_epoch{epochs}.pth"
    save_checkpoint(model, path)
    return path, summary


def evaluate(model, data):
    """计算动力学参数和分子量指标的误差。"""
    prediction = model.net_y(model.t_train).detach().cpu().numpy()
    truth = data["state"]
    parameters = model.params.detach().cpu().numpy()
    parameter_error = np.abs(parameters - data["params"]) / np.abs(data["params"])

    def quality(state):
        x0 = np.maximum(np.abs(state[:, 7]), 1e-12)
        x1 = np.maximum(np.abs(state[:, 8]), 1e-12)
        mn = state[:, 8] / x0
        mw = state[:, 9] / x1
        return np.column_stack([mn, mw, mw / np.maximum(np.abs(mn), 1e-12)])

    quality_rmse = np.sqrt(np.mean((quality(prediction) - quality(truth)) ** 2, axis=0))
    return {
        "parameter_mape": float(parameter_error.mean() * 100.0),
        "mn_rmse": float(quality_rmse[0]),
        "mw_rmse": float(quality_rmse[1]),
        "pdi_rmse": float(quality_rmse[2]),
    }


def train_target(method, target_grade, checkpoint, ratio, seed, noise_level, epochs, device):
    """按指定基线方法训练或微调目标工况。"""
    data = load_grade(target_grade)
    set_seed(seed)
    observation, observation_time = select_observations(data, ratio, seed, noise_level)
    use_gradient = method in {"DE_PINN", "ATL_DEPINN", "ATL_C1", "ATL_C2", "ATL_MMD"}
    gradient_weight = 1.0 if use_gradient else 0.0

    if checkpoint is None:
        set_seed(seed)
        model = pretrain_model.PINN_Model(
            data["state"],
            data["time"],
            observation,
            observation_time,
            data["state"][0],
            data["time"][0],
            PARAMETER_INITIALIZATION.copy(),
            device,
            LAYERS,
            epochs,
            TARGET_WEIGHTS,
            1e-5,
            gradient_weight=gradient_weight,
        )
    else:
        model = retrain_model.PINN_Model(
            data["state"],
            data["time"],
            observation,
            observation_time,
            data["state"][0],
            data["time"][0],
            device,
            epochs,
            TARGET_WEIGHTS,
            1e-5,
            checkpoint,
            gradient_weight=gradient_weight,
        )
    summary = model.train()
    return {**summary, **evaluate(model, data)}


def evaluate_source_checkpoint(grade, checkpoint, seed, device):
    """记录源 checkpoint 的参数误差、观测损失和物理残差。"""
    data = load_grade(grade)
    observation, observation_time = select_observations(data, 0.30, seed, 0.0)
    evaluator = pretrain_model.PINN_Model(
        data["state"],
        data["time"],
        observation,
        observation_time,
        data["state"][0],
        data["time"][0],
        PARAMETER_INITIALIZATION.copy(),
        device,
        LAYERS,
        1,
        TARGET_WEIGHTS,
        1e-5,
    )
    evaluator.dnn = torch.load(checkpoint, map_location=device, weights_only=False).to(device)
    evaluator.params = evaluator.dnn.params
    prediction = evaluator.net_y(evaluator.t_train)
    ode_loss = evaluator.ode_system(evaluator.t_train, prediction, evaluator.params).item()
    observation_loss = evaluator.loss_obs().item()
    parameter_error = (
        (evaluator.params.detach().cpu().numpy() - data["params"]).__abs__() /
        data["params"].__abs__()
    ).mean() * 100.0
    return {
        "source_grade": grade,
        "checkpoint": str(checkpoint),
        "parameter_mape": float(parameter_error),
        "observation_loss": float(observation_loss),
        "ode_loss": float(ode_loss),
    }


def choose_sources(target_grade, target_observation):
    """根据目标域可观测矩量的 MMD² 对候选源工况进行排序。"""
    target_features = target_observation[:, 7:10]
    source_features = {}
    for grade in GRADE_PARAMETERS:
        if grade == target_grade:
            continue
        state = load_grade(grade)["state"]
        sample_indices = np.linspace(0, len(state) - 1, len(target_features), dtype=int)
        source_features[grade] = state[sample_indices, 7:10]
    scale = np.maximum(
        np.vstack([target_features, *source_features.values()]).std(axis=0, keepdims=True),
        1e-12,
    )
    reference = np.vstack([target_features, *source_features.values()]) / scale
    squared_distance = ((reference[:, None, :] - reference[None, :, :]) ** 2).sum(axis=2)
    bandwidth = float(squared_distance.sum() / (len(reference) ** 2 - len(reference)))
    distances = {
        grade: mmd2(features, target_features, scale, bandwidth)
        for grade, features in source_features.items()
    }
    ranked = sorted(distances, key=distances.get)
    return distances, ranked[0], ranked[-1]


def write_summary(rows):
    """按方法、样本比例和噪声水平汇总均值与标准差。"""
    metrics = [
        "parameter_mape",
        "mn_rmse",
        "mw_rmse",
        "pdi_rmse",
        "elapsed_seconds",
    ]
    groups = {}
    for row in rows:
        key = (
            row["method"],
            float(row["observation_ratio"]),
            float(row["noise_level"]),
        )
        groups.setdefault(key, []).append(row)
    summary = []
    for (method, ratio, noise_level), group in groups.items():
        result = {
            "method": method,
            "observation_ratio": ratio,
            "noise_level": noise_level,
            "runs": len(group),
        }
        for metric in metrics:
            values = np.asarray([float(row[metric]) for row in group])
            result[f"{metric}_mean"] = float(values.mean())
            result[f"{metric}_std"] = float(values.std(ddof=0))
        summary.append(result)
    with (RESULTS_DIR / "summary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=summary[0].keys())
        writer.writeheader()
        writer.writerows(summary)
    return summary


def write_rows(rows, path):
    """将已完成的实验行即时写入文件，便于长任务查看进度。"""
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def read_progress(path):
    """读取已完成的实验行，用于中断后的续跑。"""
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def result_key(method, seed, ratio, noise_level):
    """生成唯一的实验设置标识。"""
    return method, str(seed), str(ratio), str(noise_level)


def plot_results(summary, distances):
    """生成样本量、MMD 选源和噪声鲁棒性三张结果图。"""
    figures_dir = RESULTS_DIR / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    clean = [row for row in summary if row["noise_level"] == 0.0]
    for method in sorted({row["method"] for row in clean}):
        rows = sorted(
            [row for row in clean if row["method"] == method],
            key=lambda row: row["observation_ratio"],
        )
        plt.errorbar(
            [row["observation_ratio"] for row in rows],
            [row["parameter_mape_mean"] for row in rows],
            yerr=[row["parameter_mape_std"] for row in rows],
            marker="o",
            label=method,
        )
    plt.xlabel("Target observation ratio")
    plt.ylabel("Parameter MAPE (%)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(figures_dir / "sample_ratio_parameter_mape.png", dpi=300)
    plt.close()

    candidate_methods = [
        "TL_MMD_min", "TL_MMD_max", "TL_MMD_random", "ATL_DEPINN",
        "TL_C1", "TL_C2", "ATL_C1", "ATL_C2", "ATL_MMD",
    ]
    rows = [
        row for row in clean
        if row["method"] in candidate_methods and row["observation_ratio"] == 0.30
    ]
    if rows:
        labels = [row["method"] for row in rows]
        values = [row["parameter_mape_mean"] for row in rows]
        plt.bar(labels, values)
        plt.ylabel("Parameter MAPE (%)")
        plt.xticks(rotation=25, ha="right")
        plt.tight_layout()
        plt.savefig(figures_dir / "mmd_source_selection.png", dpi=300)
        plt.close()

    for method in ["PINN", "DE_PINN", "ATL_DEPINN"]:
        rows = sorted(
            [
                row for row in summary
                if row["method"] == method and row["observation_ratio"] == 0.30
            ],
            key=lambda row: row["noise_level"],
        )
        if rows:
            plt.errorbar(
                [row["noise_level"] for row in rows],
                [row["parameter_mape_mean"] for row in rows],
                yerr=[row["parameter_mape_std"] for row in rows],
                marker="o",
                label=method,
            )
    plt.xlabel("Relative Gaussian noise level")
    plt.ylabel("Parameter MAPE (%)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(figures_dir / "noise_robustness.png", dpi=300)
    plt.close()

    with (RESULTS_DIR / "mmd_distances.json").open("w", encoding="utf-8") as file:
        json.dump(distances, file, ensure_ascii=False, indent=2)


def run_matrix(seeds, ratios, noise_levels, pretrain_epochs, target_epochs, methods=None,
               reuse_source_seed=None, fair=False):
    """运行基线、选源、小样本和噪声矩阵。"""
    generate_grade_datasets()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    target_grade = "C3"
    mmd_records = []
    progress_path = RESULTS_DIR / "progress.csv"
    rows = read_progress(progress_path) if fair else []
    completed = {
        result_key(
            row["method"],
            row["seed"],
            row["observation_ratio"],
            row["noise_level"],
        )
        for row in rows
    }
    shared_checkpoints = None
    source_quality = []

    if reuse_source_seed is not None:
        shared_checkpoints = {}
        for grade in GRADE_PARAMETERS:
            if grade == target_grade:
                continue
            path = CHECKPOINT_DIR / (
                f"{grade}_seed{reuse_source_seed}_epoch{pretrain_epochs}.pth"
            )
            if not path.exists():
                path, _ = train_source(
                    grade,
                    reuse_source_seed,
                    pretrain_epochs,
                    device,
                )
            shared_checkpoints[grade] = path
            source_quality.append(
                evaluate_source_checkpoint(grade, path, reuse_source_seed, device)
            )

        with (RESULTS_DIR / "source_quality.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=source_quality[0].keys())
            writer.writeheader()
            writer.writerows(source_quality)

    for seed in seeds:
        checkpoints = shared_checkpoints or {
            grade: train_source(grade, seed, pretrain_epochs, device)[0]
            for grade in GRADE_PARAMETERS
            if grade != target_grade
        }
        fixed_source = "C1"
        for ratio in ratios:
            for noise_level in noise_levels:
                target_data = load_grade(target_grade)
                target_observation, _ = select_observations(
                    target_data,
                    ratio,
                    seed,
                    noise_level,
                )
                distances, nearest_source, farthest_source = choose_sources(
                    target_grade,
                    target_observation,
                )
                mmd_records.append({
                    "seed": seed,
                    "observation_ratio": ratio,
                    "noise_level": noise_level,
                    **distances,
                })
                if fair:
                    experiments = [
                        ("PINN", None, None),
                        ("DE_PINN", None, None),
                        ("TL_C1", "C1", checkpoints["C1"]),
                        ("TL_C2", "C2", checkpoints["C2"]),
                        ("ATL_C1", "C1", checkpoints["C1"]),
                        ("ATL_C2", "C2", checkpoints["C2"]),
                        ("ATL_MMD", nearest_source, checkpoints[nearest_source]),
                    ]
                else:
                    experiments = [
                        ("PINN", None, None),
                        ("DE_PINN", None, None),
                        ("TL_PINN_fixed", fixed_source, checkpoints[fixed_source]),
                        ("TL_MMD_min", nearest_source, checkpoints[nearest_source]),
                        ("TL_MMD_max", farthest_source, checkpoints[farthest_source]),
                        (
                            "TL_MMD_random",
                            list(checkpoints)[seed % len(checkpoints)],
                            checkpoints[list(checkpoints)[seed % len(checkpoints)]],
                        ),
                        ("ATL_DEPINN", nearest_source, checkpoints[nearest_source]),
                    ]
                if methods is not None:
                    experiments = [
                        experiment for experiment in experiments
                        if experiment[0] in methods
                    ]
                for method, source_grade, checkpoint in experiments:
                    key = result_key(method, seed, ratio, noise_level)
                    if key in completed:
                        continue
                    result = train_target(
                        method,
                        target_grade,
                        checkpoint,
                        ratio,
                        seed,
                        noise_level,
                        target_epochs,
                        device,
                    )
                    rows.append({
                        "method": method,
                        "source_grade": source_grade or "",
                        "target_grade": target_grade,
                        "seed": seed,
                        "observation_ratio": ratio,
                        "noise_level": noise_level,
                        **result,
                    })
                    completed.add(key)
                    write_rows(rows, progress_path)

    with (RESULTS_DIR / "mmd_distances.json").open("w", encoding="utf-8") as file:
        json.dump(mmd_records, file, ensure_ascii=False, indent=2)
    write_rows(rows, RESULTS_DIR / "results.csv")
    summary = write_summary(rows)
    plot_results(summary, mmd_records)
    return rows, mmd_records


def main():
    parser = argparse.ArgumentParser(description="运行 CTP PINN 补充实验")
    parser.add_argument("--smoke", action="store_true", help="运行完整方法矩阵的快速连通性验证")
    parser.add_argument("--minimal", action="store_true", help="运行论文修订所需的最小实验方案")
    parser.add_argument("--fair", action="store_true", help="运行公平迁移与小样本验证实验")
    args = parser.parse_args()
    if sum([args.smoke, args.minimal, args.fair]) > 1:
        parser.error("--smoke、--minimal 与 --fair 不能同时使用")
    if args.smoke:
        configuration = {
            "seeds": [886],
            "ratios": [0.30],
            "noise_levels": [0.0],
            "pretrain_epochs": 2,
            "target_epochs": 2,
        }
    elif args.minimal:
        configuration = {
            "seeds": [11, 22, 33],
            "ratios": [0.10],
            "noise_levels": [0.0],
            "pretrain_epochs": 5000,
            "target_epochs": 5000,
            "methods": ["PINN", "DE_PINN", "TL_PINN_fixed", "ATL_DEPINN"],
            "reuse_source_seed": 11,
        }
    elif args.fair:
        configure_results_dir("fair_experiment_results_moments_v2")
        configuration = {
            "seeds": [11, 22, 33],
            "ratios": [0.05, 0.10, 0.20, 0.30],
            "noise_levels": [0.0],
            "pretrain_epochs": 5000,
            "target_epochs": 5000,
            "reuse_source_seed": 11,
            "fair": True,
        }
    else:
        configuration = {
            "seeds": [11, 22, 33, 44, 55],
            "ratios": [0.05, 0.10, 0.20, 0.30],
            "noise_levels": [0.0, 0.01, 0.03, 0.05],
            "pretrain_epochs": 10000,
            "target_epochs": 100000,
        }
    rows, distances = run_matrix(**configuration)
    print(f"完成 {len(rows)} 组实验，MMD²: {distances}")


if __name__ == "__main__":
    main()
