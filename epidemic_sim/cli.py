"""
命令行接口 (CLI)
Command Line Interface

子命令:
    run    - 运行单次仿真
    sweep  - 参数扫描
    plot   - 从保存的数据绘图

使用方法:
    python -m epidemic_sim.cli run -c config.yaml
    python -m epidemic_sim.cli sweep -c sweep_config.yaml
    python -m epidemic_sim.cli plot --data result.json --type compartments
"""

import argparse
import json
import os
import sys
from typing import Dict, Any
import numpy as np

from .config import load_config, validate_config
from .compartment_models import create_model
from .network_sim import create_graph, AGENT_MODELS, NetworkSimulator
from .interventions import create_combined_intervention
from .sweep import run_sweep
from .visualization import plot_compartments, plot_phase, plot_sweep
from . import __version__


def run_compartment_simulation(config: Dict[str, Any]) -> Dict[str, Any]:
    """运行仓室模型仿真"""
    model_type = config.get("model", "SIR")
    params = config.get("params", {})
    N = config.get("N", 1000.0)
    I0 = config.get("I0", 1.0)
    t_span = tuple(config.get("t_span", [0, 100]))
    dt = config.get("dt", 0.1)
    method = config.get("method", "rk4")

    intervention = None
    if "interventions" in config and config["interventions"]:
        iv_list = [dict(iv) for iv in config["interventions"]]
        intervention = create_combined_intervention(iv_list)

    model = create_model(model_type, params=params, N=N)
    result = model.simulate(
        t_span=t_span,
        dt=dt,
        method=method,
        I0=I0,
        intervention=intervention,
    )

    return result


def run_network_simulation(config: Dict[str, Any]) -> Dict[str, Any]:
    """运行网络仿真"""
    model_type = config.get("model", "SIR")
    graph_type = config.get("graph_type", "random")
    n_agents = config.get("n_agents", 100)
    params = config.get("params", {})
    initial_infected = config.get("initial_infected", 1)
    t_span = tuple(config.get("t_span", [0, 100]))
    dt = config.get("dt", 0.1)
    seed = config.get("seed", None)
    graph_kwargs = config.get("graph_kwargs", {})
    record_snapshots = config.get("record_snapshots", False)
    snapshot_interval = config.get("snapshot_interval", 10)

    graph = create_graph(graph_type, n=n_agents, seed=seed, **graph_kwargs)

    model_cls = AGENT_MODELS.get(model_type.upper())
    if model_cls is None:
        raise ValueError(f"未知的个体模型: {model_type}")

    model = model_cls(graph, params=params, seed=seed)

    intervention = None
    if "interventions" in config and config["interventions"]:
        iv_list = [dict(iv) for iv in config["interventions"]]
        intervention = create_combined_intervention(iv_list)

    sim = NetworkSimulator(
        model,
        intervention=intervention,
        record_snapshots=record_snapshots,
        snapshot_interval=snapshot_interval,
    )

    result = sim.simulate(
        t_span=t_span,
        dt=dt,
        initial_infected=initial_infected,
    )

    return result


def run_simulation(config: Dict[str, Any]) -> Dict[str, Any]:
    """统一入口：根据配置运行仿真"""
    sim_type = config.get("simulation_type", "compartment")

    if sim_type == "compartment":
        return run_compartment_simulation(config)
    elif sim_type == "network":
        return run_network_simulation(config)
    else:
        raise ValueError(f"未知的仿真类型: {sim_type}")


def _result_to_serializable(result: Dict[str, Any]) -> Dict[str, Any]:
    """将结果转换为可序列化的格式（numpy -> list）"""
    out = {}
    for k, v in result.items():
        if isinstance(v, dict):
            out[k] = _result_to_serializable(v)
        elif hasattr(v, "tolist"):
            out[k] = v.tolist()
        elif isinstance(v, list) and len(v) > 0 and hasattr(v[0], "tolist"):
            out[k] = [x.tolist() for x in v]
        elif isinstance(v, tuple):
            out[k] = list(v)
        else:
            out[k] = v
    return out


def _save_result(result: Dict[str, Any], output_path: str) -> None:
    """保存仿真结果到 JSON 文件"""
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    serializable = _result_to_serializable(result)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(serializable, f, indent=2, ensure_ascii=False, default=str)


def cmd_run(args):
    """run 子命令处理"""
    config = load_config(args.config)
    validate_config(config, mode="run")

    result = run_simulation(config)

    # 输出指标
    print("\n=== 仿真结果指标 ===")
    metrics = result.get("metrics", {})
    for k, v in metrics.items():
        if isinstance(v, float):
            print(f"  {k}: {v:.4f}")
        else:
            print(f"  {k}: {v}")

    # 输出目录
    output_dir = args.output_dir or config.get("output", {}).get("output_dir", "./results")
    os.makedirs(output_dir, exist_ok=True)

    # 保存数据
    save_data = args.save_data if args.save_data is not None else config.get("output", {}).get("save_data", True)
    if save_data:
        data_path = os.path.join(output_dir, "result.json")
        _save_result(result, data_path)
        print(f"\n结果数据已保存到: {data_path}")

    # 绘图
    do_plot = args.plot if args.plot is not None else config.get("output", {}).get("plot", True)
    if do_plot:
        plot_path = os.path.join(output_dir, "compartments.png")
        plot_compartments(result, save_path=plot_path)
        print(f"仓室曲线图已保存到: {plot_path}")

        # 如果是 SIR 等含 S 和 I 的模型，也画相图
        comps = result.get("compartments", [])
        if "S" in comps and "I" in comps:
            phase_path = os.path.join(output_dir, "phase.png")
            plot_phase(result, save_path=phase_path)
            print(f"相图已保存到: {phase_path}")

    return result


def cmd_sweep(args):
    """sweep 子命令处理"""
    config = load_config(args.config)
    validate_config(config, mode="sweep")

    sweep_result = run_sweep(config)

    # 输出汇总
    print("\n=== 参数扫描结果 ===")
    print(f"  参数: {sweep_result['param_names']}")
    print(f"  网格形状: {sweep_result['grid_shape']}")

    metrics = sweep_result.get("metrics", {})
    for m, vals in metrics.items():
        vals_arr = [v for v in vals if v is not None]
        if vals_arr:
            print(f"  {m}: min={min(vals_arr):.4f}, max={max(vals_arr):.4f}")

    # 输出目录
    output_dir = args.output_dir or config.get("output", {}).get("output_dir", "./results")
    os.makedirs(output_dir, exist_ok=True)

    # 保存数据
    data_path = os.path.join(output_dir, "sweep_result.json")
    _save_result(sweep_result, data_path)
    print(f"\n扫描结果已保存到: {data_path}")

    # 绘图
    do_plot = args.plot if args.plot is not None else config.get("output", {}).get("plot", True)
    if do_plot:
        plot_path = os.path.join(output_dir, "sweep.png")
        try:
            plot_sweep(sweep_result, save_path=plot_path)
            print(f"扫描图已保存到: {plot_path}")
        except Exception as e:
            print(f"绘图失败: {e}")

    return sweep_result


def cmd_plot(args):
    """plot 子命令处理"""
    # 加载数据
    with open(args.data, "r", encoding="utf-8") as f:
        data = json.load(f)

    # 恢复 numpy 数组
    if "t" in data:
        data["t"] = np.array(data["t"])
    if "y" in data:
        data["y"] = np.array(data["y"])
    if "param_values" in data:
        data["param_values"] = [np.array(v) for v in data["param_values"]]
    if "metrics" in data and isinstance(data["metrics"], dict):
        for k, v in data["metrics"].items():
            if isinstance(v, list):
                data["metrics"][k] = np.array(v)

    plot_type = args.type or "compartments"

    output_dir = args.output_dir or os.path.dirname(args.data) or "."
    os.makedirs(output_dir, exist_ok=True)

    if plot_type == "compartments":
        out_path = os.path.join(output_dir, "compartments.png")
        plot_compartments(data, save_path=out_path)
        print(f"仓室曲线图已保存到: {out_path}")
    elif plot_type == "phase":
        out_path = os.path.join(output_dir, "phase.png")
        x_comp = args.x_comp or "S"
        y_comp = args.y_comp or "I"
        plot_phase(data, x_comp=x_comp, y_comp=y_comp, save_path=out_path)
        print(f"相图已保存到: {out_path}")
    elif plot_type == "sweep":
        out_path = os.path.join(output_dir, "sweep.png")
        plot_sweep(data, save_path=out_path)
        print(f"参数扫描图已保存到: {out_path}")
    else:
        print(f"未知的绘图类型: {plot_type}")
        sys.exit(1)


def main():
    """主入口函数"""
    parser = argparse.ArgumentParser(
        prog="epidemic-sim",
        description="传染病传播仿真教学工具",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  运行单次仿真:
    python -m epidemic_sim.cli run -c examples/sir_basic.yaml

  参数扫描:
    python -m epidemic_sim.cli sweep -c examples/sweep_r0.yaml

  从已保存数据绘图:
    python -m epidemic_sim.cli plot --data results/result.json --type compartments
        """,
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")

    subparsers = parser.add_subparsers(dest="command", help="子命令")

    # run 子命令
    run_parser = subparsers.add_parser("run", help="运行单次仿真")
    run_parser.add_argument("-c", "--config", required=True, help="配置文件路径 (YAML/JSON)")
    run_parser.add_argument("-o", "--output-dir", help="输出目录")
    run_parser.add_argument("--plot", action="store_true", default=None, help="是否绘图")
    run_parser.add_argument("--no-plot", action="store_false", dest="plot", help="不绘图")
    run_parser.add_argument("--save-data", action="store_true", default=None, help="保存数据")
    run_parser.add_argument("--no-save-data", action="store_false", dest="save_data", help="不保存数据")
    run_parser.set_defaults(func=cmd_run)

    # sweep 子命令
    sweep_parser = subparsers.add_parser("sweep", help="参数扫描")
    sweep_parser.add_argument("-c", "--config", required=True, help="配置文件路径 (YAML/JSON)")
    sweep_parser.add_argument("-o", "--output-dir", help="输出目录")
    sweep_parser.add_argument("--plot", action="store_true", default=None, help="是否绘图")
    sweep_parser.add_argument("--no-plot", action="store_false", dest="plot", help="不绘图")
    sweep_parser.set_defaults(func=cmd_sweep)

    # plot 子命令
    plot_parser = subparsers.add_parser("plot", help="从保存的数据绘图")
    plot_parser.add_argument("--data", required=True, help="数据文件 (JSON)")
    plot_parser.add_argument("-t", "--type", choices=["compartments", "phase", "sweep"],
                             default="compartments", help="绘图类型")
    plot_parser.add_argument("--x-comp", help="相图 x 轴仓室 (默认: S)")
    plot_parser.add_argument("--y-comp", help="相图 y 轴仓室 (默认: I)")
    plot_parser.add_argument("-o", "--output-dir", help="输出目录")
    plot_parser.set_defaults(func=cmd_plot)

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(1)

    args.func(args)


if __name__ == "__main__":
    main()
