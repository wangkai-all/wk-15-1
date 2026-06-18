"""
参数扫描模块
Parameter Sweep

对模型参数进行扫描，观察不同参数组合下的仿真结果差异。

支持：
    - 单参数扫描（线型）
    - 多参数扫描（网格）
    - 随机仿真的多次重复取平均
    - 输出各参数点的关键指标（峰值、总感染等）

扩展点：
    自定义扫描逻辑可继承 SweepBase 或直接使用 run_sweep 函数
"""

from typing import Dict, List, Callable, Any, Tuple, Optional
from itertools import product
import numpy as np
from .compartment_models import create_model, CompartmentModelBase
from .network_sim import create_graph, AGENT_MODELS, NetworkSimulator
from .interventions import create_combined_intervention


def _generate_param_values(
    param_name: str,
    sweep_spec: Dict[str, Any]
) -> np.ndarray:
    """
    根据扫描规格生成参数值序列

    支持三种指定方式：
        1. {"values": [v1, v2, ...]} - 直接列出值
        2. {"range": [start, end], "num": N} - 等间距
        3. {"start": v0, "end": v1, "step": s} - 固定步长
    """
    if "values" in sweep_spec:
        return np.array(sweep_spec["values"])
    elif "range" in sweep_spec:
        start, end = sweep_spec["range"]
        num = sweep_spec.get("num", 10)
        return np.linspace(start, end, num)
    elif "start" in sweep_spec and "end" in sweep_spec:
        start = sweep_spec["start"]
        end = sweep_spec["end"]
        step = sweep_spec.get("step", (end - start) / 10)
        return np.arange(start, end + step / 2, step)
    else:
        raise ValueError(f"Invalid sweep spec for {param_name}: {sweep_spec}")


def run_compartment_sweep(
    model_type: str,
    base_params: Dict[str, Any],
    sweep_params: Dict[str, Dict[str, Any]],
    t_span: Tuple[float, float],
    dt: float = 0.1,
    method: str = "rk4",
    N: float = 1000.0,
    I0: float = 1.0,
    intervention_config: List[Dict[str, Any]] = None,
    metrics: List[str] = None,
) -> Dict[str, Any]:
    """
    对仓室模型进行参数扫描

    Args:
        model_type: 模型类型 (SIR/SIRD/SEIR/SEIRS)
        base_params: 基础参数字典
        sweep_params: 扫描参数规格 {param_name: {range/values/...}}
        t_span: 时间区间
        dt: 时间步长
        method: 积分方法
        N: 总人口
        I0: 初始感染
        intervention_config: 干预配置列表（可选）
        metrics: 要提取的指标列表，None 表示全部

    Returns:
        dict with keys:
            - param_names: 扫描的参数名列表
            - param_values: 每个参数的取值列表
            - results: 每个参数组合的仿真结果
            - metrics: 每个参数组合的指标值 dict of lists
            - grid_shape: 参数网格形状
    """
    param_names = list(sweep_params.keys())
    param_values_list = [_generate_param_values(name, spec) for name, spec in sweep_params.items()]
    grid_shape = tuple(len(v) for v in param_values_list)

    intervention = None
    if intervention_config:
        intervention = create_combined_intervention(intervention_config)

    results = []
    metric_values = {}

    for combo in product(*param_values_list):
        params = dict(base_params)
        for name, val in zip(param_names, combo):
            params[name] = float(val)

        model = create_model(model_type, params=params, N=N)
        sim_result = model.simulate(
            t_span=t_span,
            dt=dt,
            method=method,
            I0=I0,
            intervention=intervention,
        )

        results.append(sim_result)

        if metrics is None:
            metric_names = list(sim_result["metrics"].keys())
        else:
            metric_names = metrics

        for m in metric_names:
            if m not in metric_values:
                metric_values[m] = []
            metric_values[m].append(sim_result["metrics"].get(m, None))

    return {
        "param_names": param_names,
        "param_values": param_values_list,
        "results": results,
        "metrics": metric_values,
        "grid_shape": grid_shape,
        "model_type": model_type,
        "simulation_type": "compartment",
    }


def run_network_sweep(
    model_type: str,
    graph_type: str,
    n_agents: int,
    base_params: Dict[str, Any],
    sweep_params: Dict[str, Dict[str, Any]],
    t_span: Tuple[float, float],
    dt: float = 0.1,
    initial_infected: int = 1,
    n_repeats: int = 1,
    graph_kwargs: Dict[str, Any] = None,
    intervention_config: List[Dict[str, Any]] = None,
    seed: int = None,
    metrics: List[str] = None,
) -> Dict[str, Any]:
    """
    对网络仿真进行参数扫描

    Args:
        model_type: 模型类型
        graph_type: 网络类型
        n_agents: 节点数
        base_params: 基础参数
        sweep_params: 扫描参数规格
        t_span: 时间区间
        dt: 时间步长
        initial_infected: 初始感染人数
        n_repeats: 每个参数点重复次数（取平均）
        graph_kwargs: 网络生成参数
        intervention_config: 干预配置
        seed: 随机种子
        metrics: 要提取的指标列表

    Returns:
        扫描结果字典
    """
    param_names = list(sweep_params.keys())
    param_values_list = [_generate_param_values(name, spec) for name, spec in sweep_params.items()]
    grid_shape = tuple(len(v) for v in param_values_list)

    graph_kwargs = graph_kwargs or {}
    results = []
    metric_values = {}

    rng = np.random.default_rng(seed)

    for combo in product(*param_values_list):
        params = dict(base_params)
        for name, val in zip(param_names, combo):
            params[name] = float(val)

        repeat_results = []
        repeat_metrics = {}

        for r in range(n_repeats):
            sim_seed = int(rng.integers(0, 2**31 - 1))
            graph = create_graph(graph_type, n=n_agents, seed=sim_seed, **graph_kwargs)

            model_cls = AGENT_MODELS.get(model_type.upper())
            if model_cls is None:
                raise ValueError(f"Unknown agent model: {model_type}")

            model = model_cls(graph, params=params, seed=sim_seed)

            intervention = None
            if intervention_config:
                intervention = create_combined_intervention([dict(c) for c in intervention_config])

            sim = NetworkSimulator(model, intervention=intervention)
            sim_result = sim.simulate(
                t_span=t_span,
                dt=dt,
                initial_infected=initial_infected,
            )

            repeat_results.append(sim_result)

            for m, v in sim_result["metrics"].items():
                if m not in repeat_metrics:
                    repeat_metrics[m] = []
                repeat_metrics[m].append(v)

        # 汇总重复结果
        avg_metrics = {m: np.mean(vs) for m, vs in repeat_metrics.items()}
        std_metrics = {f"{m}_std": np.std(vs) for m, vs in repeat_metrics.items()}

        if metrics is None:
            metric_names = list(avg_metrics.keys())
        else:
            metric_names = metrics

        for m in metric_names:
            if m not in metric_values:
                metric_values[m] = []
            metric_values[m].append(avg_metrics.get(m, None))
        for m_std in std_metrics:
            if m_std not in metric_values:
                metric_values[m_std] = []
            metric_values[m_std].append(std_metrics[m_std])

        results.append({
            "repeats": repeat_results,
            "avg_metrics": avg_metrics,
            "std_metrics": std_metrics,
        })

    return {
        "param_names": param_names,
        "param_values": param_values_list,
        "results": results,
        "metrics": metric_values,
        "grid_shape": grid_shape,
        "n_repeats": n_repeats,
        "model_type": model_type,
        "simulation_type": "network",
        "graph_type": graph_type,
    }


def run_sweep(config: Dict[str, Any]) -> Dict[str, Any]:
    """
    统一入口：根据配置运行参数扫描

    Args:
        config: 扫描配置字典

    Returns:
        扫描结果
    """
    sim_type = config.get("simulation_type", "compartment")
    model_type = config.get("model", "SIR")
    sweep_params = config.get("sweep_params", {})
    base_params = config.get("params", {})
    t_span = tuple(config.get("t_span", [0, 100]))
    dt = config.get("dt", 0.1)
    intervention_config = config.get("interventions", None)
    metrics = config.get("metrics", None)

    if sim_type == "compartment":
        return run_compartment_sweep(
            model_type=model_type,
            base_params=base_params,
            sweep_params=sweep_params,
            t_span=t_span,
            dt=dt,
            method=config.get("method", "rk4"),
            N=config.get("N", 1000.0),
            I0=config.get("I0", 1.0),
            intervention_config=intervention_config,
            metrics=metrics,
        )
    elif sim_type == "network":
        return run_network_sweep(
            model_type=model_type,
            graph_type=config.get("graph_type", "random"),
            n_agents=config.get("n_agents", 100),
            base_params=base_params,
            sweep_params=sweep_params,
            t_span=t_span,
            dt=dt,
            initial_infected=config.get("initial_infected", 1),
            n_repeats=config.get("n_repeats", 1),
            graph_kwargs=config.get("graph_kwargs", {}),
            intervention_config=intervention_config,
            seed=config.get("seed", None),
            metrics=metrics,
        )
    else:
        raise ValueError(f"Unknown simulation type: {sim_type}")
