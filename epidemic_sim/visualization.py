"""
可视化模块
Visualization

提供多种可视化方式：
    - 仓室曲线图 (各仓室人数随时间变化)
    - 相图 (S-I 相平面轨迹)
    - 网络传播快照图
    - 参数扫描结果对比图

所有绘图函数均支持：
    - 显示到屏幕 (show=True)
    - 保存到文件 (save_path=...)
"""

from typing import Dict, List, Any, Optional, Tuple
import numpy as np


def _setup_matplotlib():
    """延迟导入 matplotlib，避免无图形环境时失败"""
    import matplotlib
    matplotlib.use("Agg")  # 使用非交互式后端
    import matplotlib.pyplot as plt
    return plt


COMPARTMENT_COLORS = {
    "S": "#1f77b4",  # 蓝 - 易感
    "E": "#ff7f0e",  # 橙 - 潜伏
    "I": "#d62728",  # 红 - 感染
    "R": "#2ca02c",  # 绿 - 康复
    "D": "#7f7f7f",  # 灰 - 死亡
    "V": "#9467bd",  # 紫 - 接种
}


def plot_compartments(
    result: Dict[str, Any],
    title: str = None,
    show: bool = False,
    save_path: str = None,
    figsize: Tuple[float, float] = (10, 6),
    compartments: List[str] = None,
    normalize: bool = False,
) -> Any:
    """
    绘制仓室曲线

    Args:
        result: 仿真结果字典
        title: 图表标题
        show: 是否显示
        save_path: 保存路径（可选）
        figsize: 图尺寸
        compartments: 要绘制的仓室列表，None 表示全部
        normalize: 是否归一化到总人口

    Returns:
        matplotlib figure 对象
    """
    plt = _setup_matplotlib()

    t = result["t"]
    y = result["y"]
    comps = result["compartments"]
    N = result.get("N", y.sum(axis=1).max())

    if compartments is None:
        compartments = comps

    fig, ax = plt.subplots(figsize=figsize)

    for comp in compartments:
        if comp not in comps:
            continue
        idx = comps.index(comp)
        data = y[:, idx]
        if normalize:
            data = data / N
        ax.plot(t, data, label=comp, color=COMPARTMENT_COLORS.get(comp, None), linewidth=2)

    ax.set_xlabel("Time (days)", fontsize=12)
    ax.set_ylabel("Population" if not normalize else "Proportion", fontsize=12)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)

    if title is None:
        model_name = result.get("model", "")
        sim_type = result.get("simulation_type", "compartment")
        title = f"{sim_type} - {model_name} Model"
    ax.set_title(title, fontsize=14)

    # 标注峰值
    metrics = result.get("metrics", {})
    if "peak_infected" in metrics and "peak_time" in metrics:
        peak_val = metrics["peak_infected"]
        peak_t = metrics["peak_time"]
        if normalize and "N" in result:
            peak_val = peak_val / result["N"]
        ax.scatter([peak_t], [peak_val], color="red", s=80, zorder=5,
                   label=f"Peak: {peak_val:.2f} @ t={peak_t:.1f}")
        ax.legend()

    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    if show:
        plt.show()

    return fig


def plot_phase(
    result: Dict[str, Any],
    x_comp: str = "S",
    y_comp: str = "I",
    title: str = None,
    show: bool = False,
    save_path: str = None,
    figsize: Tuple[float, float] = (8, 6),
    normalize: bool = False,
) -> Any:
    """
    绘制相图 (S-I 相平面)

    Args:
        result: 仿真结果
        x_comp: x 轴仓室
        y_comp: y 轴仓室
        title: 标题
        show: 是否显示
        save_path: 保存路径
        figsize: 图尺寸
        normalize: 是否归一化

    Returns:
        matplotlib figure
    """
    plt = _setup_matplotlib()

    y_data = result["y"]
    comps = result["compartments"]
    N = result.get("N", y_data.sum(axis=1).max())

    if x_comp not in comps or y_comp not in comps:
        raise ValueError(f"仓室 {x_comp} 或 {y_comp} 不存在于结果中")

    x_idx = comps.index(x_comp)
    y_idx = comps.index(y_comp)

    x_vals = y_data[:, x_idx]
    y_vals = y_data[:, y_idx]

    if normalize:
        x_vals = x_vals / N
        y_vals = y_vals / N

    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(x_vals, y_vals, "b-", linewidth=1.5, label="Trajectory")
    ax.scatter([x_vals[0]], [y_vals[0]], color="green", s=80, zorder=5, label="Start")
    ax.scatter([x_vals[-1]], [y_vals[-1]], color="red", s=80, zorder=5, label="End")

    ax.set_xlabel(f"{x_comp} population" if not normalize else f"{x_comp} proportion", fontsize=12)
    ax.set_ylabel(f"{y_comp} population" if not normalize else f"{y_comp} proportion", fontsize=12)
    ax.grid(True, alpha=0.3)
    ax.legend()

    if title is None:
        title = f"Phase portrait: {x_comp} - {y_comp}"
    ax.set_title(title, fontsize=14)

    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    if show:
        plt.show()

    return fig


def plot_network_state(
    graph,
    states: np.ndarray,
    title: str = None,
    show: bool = False,
    save_path: str = None,
    figsize: Tuple[float, float] = (10, 10),
    pos: Dict = None,
) -> Any:
    """
    绘制网络状态快照

    Args:
        graph: NetworkX 图
        states: 状态数组
        title: 标题
        show: 是否显示
        save_path: 保存路径
        figsize: 图尺寸
        pos: 节点位置字典（可选，默认用 spring_layout）

    Returns:
        matplotlib figure
    """
    plt = _setup_matplotlib()
    import networkx as nx

    fig, ax = plt.subplots(figsize=figsize)

    if pos is None:
        pos = nx.spring_layout(graph, seed=42)

    state_colors = [COMPARTMENT_COLORS.get(s, "#cccccc") for s in states]

    nx.draw_networkx_nodes(graph, pos, node_color=state_colors, node_size=50, ax=ax)
    nx.draw_networkx_edges(graph, pos, alpha=0.3, ax=ax)

    # 图例
    from matplotlib.lines import Line2D
    legend_elements = []
    for state in np.unique(states):
        legend_elements.append(
            Line2D([0], [0], marker="o", color="w",
                   markerfacecolor=COMPARTMENT_COLORS.get(state, "#ccc"),
                   markersize=10, label=state)
        )
    ax.legend(handles=legend_elements, loc="upper right")

    if title:
        ax.set_title(title, fontsize=14)
    ax.set_axis_off()

    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    if show:
        plt.show()

    return fig


def plot_sweep(
    sweep_result: Dict[str, Any],
    x_param: str = None,
    metrics: List[str] = None,
    title: str = None,
    show: bool = False,
    save_path: str = None,
    figsize: Tuple[float, float] = (10, 6),
    log_scale: bool = False,
) -> Any:
    """
    绘制参数扫描结果

    支持 1D 和 2D 扫描：
    - 1D: 普通折线图
    - 2D: 热力图

    Args:
        sweep_result: 扫描结果
        x_param: x 轴参数名（1D 时默认第一个参数）
        metrics: 要绘制的指标列表
        title: 标题
        show: 是否显示
        save_path: 保存路径
        figsize: 图尺寸
        log_scale: y 轴是否对数刻度

    Returns:
        matplotlib figure
    """
    plt = _setup_matplotlib()

    param_names = sweep_result["param_names"]
    param_values = sweep_result["param_values"]
    sweep_metrics = sweep_result["metrics"]
    n_dims = len(param_names)

    if metrics is None:
        metrics = [m for m in sweep_metrics.keys() if not m.endswith("_std")]

    if n_dims == 1:
        # 1D 扫描：折线图
        if x_param is None:
            x_param = param_names[0]
        x_idx = param_names.index(x_param)
        x_vals = param_values[x_idx]

        fig, ax = plt.subplots(figsize=figsize)

        for metric in metrics:
            if metric not in sweep_metrics:
                continue
            y_vals = sweep_metrics[metric]
            ax.plot(x_vals, y_vals, "o-", linewidth=2, markersize=6, label=metric)

            # 误差带（如果有 std）
            std_key = f"{metric}_std"
            if std_key in sweep_metrics:
                y_std = sweep_metrics[std_key]
                y_arr = np.array(y_vals)
                y_std_arr = np.array(y_std)
                ax.fill_between(x_vals, y_arr - y_std_arr, y_arr + y_std_arr, alpha=0.2)

        ax.set_xlabel(x_param, fontsize=12)
        ax.set_ylabel("Metric value", fontsize=12)
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3)

        if log_scale:
            ax.set_yscale("log")

        if title is None:
            title = f"Parameter sweep: {x_param}"
        ax.set_title(title, fontsize=14)

    elif n_dims == 2:
        # 2D 扫描：热力图
        metric = metrics[0] if metrics else list(sweep_metrics.keys())[0]
        if metric not in sweep_metrics:
            raise ValueError(f"Metric {metric} not found in sweep results")

        values = np.array(sweep_metrics[metric]).reshape(sweep_result["grid_shape"])

        fig, ax = plt.subplots(figsize=figsize)
        im = ax.imshow(values, aspect="auto", origin="lower", cmap="viridis")

        ax.set_xticks(range(len(param_values[1])))
        ax.set_xticklabels([f"{v:.2f}" for v in param_values[1]])
        ax.set_yticks(range(len(param_values[0])))
        ax.set_yticklabels([f"{v:.2f}" for v in param_values[0]])

        ax.set_xlabel(param_names[1], fontsize=12)
        ax.set_ylabel(param_names[0], fontsize=12)

        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label(metric, fontsize=12)

        if title is None:
            title = f"Parameter sweep heatmap: {metric}"
        ax.set_title(title, fontsize=14)

    else:
        raise ValueError(f"Cannot visualize {n_dims}-D sweep results, max 2 dimensions supported")

    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    if show:
        plt.show()

    return fig


def plot_multiple_compartments(
    results: List[Dict[str, Any]],
    labels: List[str] = None,
    compartment: str = "I",
    title: str = None,
    show: bool = False,
    save_path: str = None,
    figsize: Tuple[float, float] = (10, 6),
    normalize: bool = False,
) -> Any:
    """
    在同一张图中对比多条曲线

    Args:
        results: 仿真结果列表
        labels: 每条曲线的标签
        compartment: 对比哪个仓室
        title: 标题
        show: 是否显示
        save_path: 保存路径
        figsize: 图尺寸
        normalize: 是否归一化

    Returns:
        matplotlib figure
    """
    plt = _setup_matplotlib()

    if labels is None:
        labels = [f"仿真 {i+1}" for i in range(len(results))]

    fig, ax = plt.subplots(figsize=figsize)

    for i, result in enumerate(results):
        t = result["t"]
        comps = result["compartments"]
        if compartment not in comps:
            continue
        idx = comps.index(compartment)
        y = result["y"][:, idx]
        N = result.get("N", result["y"].sum(axis=1).max())
        if normalize:
            y = y / N
        ax.plot(t, y, linewidth=2, label=labels[i])

    ax.set_xlabel("Time (days)", fontsize=12)
    ax.set_ylabel(f"{compartment} population" if not normalize else f"{compartment} proportion", fontsize=12)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)

    if title is None:
        title = f"{compartment} comparison"
    ax.set_title(title, fontsize=14)

    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    if show:
        plt.show()

    return fig
