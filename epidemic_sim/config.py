"""
配置加载模块
Configuration

支持 YAML 和 JSON 格式的实验配置文件。

配置结构：
    simulation_type: compartment | network
    model: SIR | SIRD | SEIR | SEIRS
    params: {...}          # 模型参数
    t_span: [start, end]   # 时间区间
    dt: 0.1                # 时间步长

    # 仓室模型专属
    method: rk4 | euler
    N: 1000
    I0: 1

    # 网络模型专属
    graph_type: random | small_world | scale_free | grid | fully_connected
    n_agents: 100
    graph_kwargs: {...}
    initial_infected: 1
    seed: 42
    n_repeats: 1

    # 干预措施
    interventions:
      - type: social_distancing
        start_time: 30
        end_time: 60
        intensity: 0.7
        ...

    # 参数扫描（sweep 命令用）
    sweep_params:
      param_name:
        range: [0.1, 0.5]
        num: 20
        # 或 values: [0.1, 0.2, 0.3]
        # 或 start/end/step

    # 输出
    output:
      plot: true
      save_data: true
      output_dir: ./results
"""

from typing import Dict, Any
import json
import os


def load_config(config_path: str) -> Dict[str, Any]:
    """
    加载配置文件

    支持 .yaml, .yml, .json 格式

    Args:
        config_path: 配置文件路径

    Returns:
        配置字典
    """
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"配置文件不存在: {config_path}")

    ext = os.path.splitext(config_path)[1].lower()

    if ext in (".yaml", ".yml"):
        return _load_yaml(config_path)
    elif ext == ".json":
        return _load_json(config_path)
    else:
        raise ValueError(f"不支持的配置格式: {ext}，支持 .yaml/.yml/.json")


def _load_yaml(config_path: str) -> Dict[str, Any]:
    """加载 YAML 配置"""
    try:
        import yaml
    except ImportError:
        raise ImportError("需要 PyYAML 库，请运行: pip install pyyaml")

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    if config is None:
        config = {}

    return config


def _load_json(config_path: str) -> Dict[str, Any]:
    """加载 JSON 配置"""
    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_config(config: Dict[str, Any], output_path: str) -> None:
    """
    保存配置到文件

    Args:
        config: 配置字典
        output_path: 输出路径
    """
    ext = os.path.splitext(output_path)[1].lower()

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    if ext in (".yaml", ".yml"):
        try:
            import yaml
        except ImportError:
            raise ImportError("需要 PyYAML 库，请运行: pip install pyyaml")
        with open(output_path, "w", encoding="utf-8") as f:
            yaml.dump(config, f, default_flow_style=False, allow_unicode=True)
    elif ext == ".json":
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2, ensure_ascii=False)
    else:
        raise ValueError(f"不支持的配置格式: {ext}")


def validate_config(config: Dict[str, Any], mode: str = "run") -> None:
    """
    验证配置是否有效

    Args:
        config: 配置字典
        mode: 运行模式 ("run" | "sweep")

    Raises:
        ValueError: 配置无效时抛出
    """
    required = []
    if mode == "run":
        required = ["model", "t_span"]
    elif mode == "sweep":
        required = ["model", "t_span", "sweep_params"]

    for key in required:
        if key not in config:
            raise ValueError(f"配置缺少必填字段: {key}")

    sim_type = config.get("simulation_type", "compartment")
    if sim_type not in ("compartment", "network"):
        raise ValueError(f"simulation_type 必须是 compartment 或 network，得到: {sim_type}")

    if mode == "sweep":
        sweep_params = config.get("sweep_params", {})
        if not sweep_params:
            raise ValueError("sweep_params 不能为空")

    model = config.get("model", "SIR")
    valid_models = ["SIR", "SIRD", "SEIR", "SEIRS"]
    if model.upper() not in valid_models:
        raise ValueError(f"model 必须是 {valid_models} 之一，得到: {model}")
