# 扩展指南与数值稳定性说明
# Extension Guide & Numerical Stability

## 一、数值稳定性假设

### 1.1 仓室模型 (ODE)

#### Euler 显式法
- **阶数**: 一阶方法，全局截断误差 O(dt)
- **稳定性**: 条件稳定
  - 对于测试方程 dy/dt = λ y，稳定域: |1 + λ*dt| ≤ 1
  - 即要求 |λ*dt| ≤ 2
- **针对 SIR 模型**:
  - 最大特征值量级约为 β (感染率)
  - 实用建议: dt ≤ 0.5 / β (留安全余量)
  - 例: β=0.3 时，建议 dt ≤ 1.5 天 (教学演示可用 0.1~1.0)
- **非负性**: 每步后裁剪 y ≥ 0，防止数值振荡导致负人数

#### RK4 (四阶龙格-库塔)
- **阶数**: 四阶方法，全局截断误差 O(dt⁴)
- **稳定性**: 条件稳定，稳定域比 Euler 大
  - 对于测试方程，稳定域: |λ*dt| ≤ 2.78
- **针对 SIR 模型**:
  - 比 Euler 稳定得多，通常 dt=0.1~1.0 天都可
  - 精度更高，适合需要精确结果的场景
- **适用场景**: 默认推荐，兼顾精度与稳定性

### 1.2 网络/个体仿真
- **时间步长 dt 的选择**:
  - 本质是离散时间 Markov 链近似
  - 要求: 每个时间步内事件概率远小于 1
  - 经验法则: β * dt < 0.1，γ * dt < 0.1
  - 如果 dt 太大，可能出现"超概率"问题
- **随机稳定性**:
  - 随机性本身不会导致数值不稳定
  - 但小网络可能出现灭绝随机波动
  - 可通过多次重复 (n_repeats) 取平均来平滑结果

### 1.3 通用建议
- 稳态检测: 当感染者为 0 时可提前终止
- 质量守恒: 定期检查总人口变化 (数值误差应很小)
- 自适应步长: 目前未实现，如需可扩展


## 二、扩展点

### 2.1 新增一种仓室模型

**步骤**:

1. **继承基类** `CompartmentModelBase`

```python
from epidemic_sim.compartment_models import CompartmentModelBase, register_model
import numpy as np

class SISModel(CompartmentModelBase):
    """SIS 模型 (康复后可再次感染)"""

    name = "SIS"
    compartment_names = ["S", "I"]

    @classmethod
    def default_params(cls):
        return {"beta": 0.3, "gamma": 0.1}

    def ode(self, t, y, params):
        S, I = y
        beta = params["beta"]
        gamma = params["gamma"]
        N = S + I
        if N <= 0:
            return np.zeros(2)
        dS = -beta * S * I / N + gamma * I
        dI = beta * S * I / N - gamma * I
        return np.array([dS, dI])

    def initial_state(self, I0=1.0, **kwargs):
        S0 = self.N - I0
        return np.array([S0, I0])

# 注册模型
register_model("SIS", SISModel)
```

2. **必须实现的方法**:
   - `ode(t, y, params)`: ODE 右端函数
   - `initial_state(I0, **kwargs)`: 构造初始状态向量
   - `default_params()`: 默认参数
   - `compartment_names`: 仓室名称列表
   - `name`: 模型名称

3. **可覆盖的方法**:
   - `_compute_metrics(result)`: 自定义指标计算

### 2.2 新增一种网络个体模型

**步骤**:

```python
from epidemic_sim.network_sim import AgentModelBase, register_agent_model
import numpy as np

class SISAgentModel(AgentModelBase):
    name = "SIS"
    states = ["S", "I"]

    @classmethod
    def default_params(cls):
        return {"beta": 0.3, "gamma": 0.1}

    def initialize(self, initial_infected=1, **kwargs):
        states = np.array(["S"] * self.n_agents, dtype="<U2")
        if initial_infected > 0:
            idx = self.rng.choice(self.n_agents, size=initial_infected, replace=False)
            states[idx] = "I"
        return states

    def step(self, states, t, dt, beta_factor=1.0):
        beta = self.params["beta"] * beta_factor
        gamma = self.params["gamma"]
        new_states = states.copy()
        is_infected = states == "I"
        is_susceptible = states == "S"

        # 感染
        for i in np.where(is_infected)[0]:
            neighbors = list(self.graph.neighbors(i))
            if not neighbors:
                continue
            infect_prob = beta * dt
            infect_mask = self.rng.random(len(neighbors)) < infect_prob
            for j, infected in zip(neighbors, infect_mask):
                if infected and is_susceptible[j]:
                    new_states[j] = "I"
                    is_susceptible[j] = False

        # 康复 (回到 S)
        recover_prob = gamma * dt
        infected_idx = np.where(new_states == "I")[0]
        recover_mask = self.rng.random(len(infected_idx)) < recover_prob
        for i in infected_idx[recover_mask]:
            new_states[i] = "S"

        return new_states

register_agent_model("SIS", SISAgentModel)
```

### 2.3 新增一种干预措施

**步骤**:

```python
from epidemic_sim.interventions import InterventionBase, register_intervention
import numpy as np

class SchoolClosure(InterventionBase):
    """
    学校停课干预

    降低特定人群的接触率，这里简化为降低 β
    可以区分年龄/人群，但基础版本统一降低 β
    """

    name = "school_closure"

    def __init__(
        self,
        start_time=0.0,
        end_time=float("inf"),
        intensity=1.0,
        reduction_factor=0.3,  # 假设学校贡献 30% 的传播
        **kwargs
    ):
        super().__init__(start_time, end_time, intensity)
        self.reduction_factor = reduction_factor

    def apply(self, t, params):
        params = dict(params)
        if not self.is_active(t):
            return params
        if "beta" in params:
            factor = 1.0 - self.intensity * self.reduction_factor
            params["beta"] = params["beta"] * factor
        return params

register_intervention("school_closure", SchoolClosure)
```

**干预类型选择**:
- **参数型干预** (只修改 params): 实现 `apply()` 即可
  - 例: 社交距离、隔离、口罩 (降低 β)
- **状态型干预** (修改状态向量): 覆盖 `apply_state()`
  - 例: 疫苗接种 (S → R)
  - 例: 隔离 (I → 隔离仓室)

### 2.4 新增一种数值积分器

**步骤**:

```python
from epidemic_sim.integrators import register_integrator
import numpy as np

def rk2_step(f, y, t, dt, params=None):
    """二阶龙格-库塔 (中点法)"""
    params = params or {}
    k1 = f(t, y, params)
    k2 = f(t + dt/2, y + dt/2 * k1, params)
    y_next = y + dt * k2
    y_next = np.maximum(y_next, 0.0)
    return t + dt, y_next

register_integrator("rk2", rk2_step)
```

### 2.5 新增一种网络类型

**步骤**:

```python
from epidemic_sim.network_sim import register_network_generator
import networkx as nx

def generate_ring_graph(n, **kwargs):
    """生成环形网络"""
    return nx.cycle_graph(n)

register_network_generator("ring", generate_ring_graph)
```


## 三、文件模块结构

```
epidemic_sim/
├── __init__.py            # 包入口，版本号
├── integrators.py         # 数值积分器 (Euler, RK4)
│   ├── euler_step()       # Euler 单步
│   ├── rk4_step()         # RK4 单步
│   ├── integrate()        # 完整积分 (含事件检测、步回调)
│   └── register_integrator()
├── compartment_models.py  # 仓室模型 (SIR/SIRD/SEIR/SEIRS)
│   ├── CompartmentModelBase
│   ├── SIRModel / SIRDModel / SEIRModel / SEIRSModel
│   ├── create_model()
│   └── register_model()
├── network_sim.py         # 网络/个体仿真
│   ├── AgentModelBase
│   ├── SIRAgentModel / ...
│   ├── NetworkSimulator
│   ├── 网络生成函数 (5种)
│   └── 注册函数
├── interventions.py       # 干预措施
│   ├── InterventionBase
│   ├── SocialDistancing / Quarantine / Vaccination
│   ├── CombinedIntervention
│   └── 注册函数
├── sweep.py               # 参数扫描
│   ├── run_compartment_sweep()
│   ├── run_network_sweep()
│   └── run_sweep()
├── visualization.py       # 可视化
│   ├── plot_compartments()    # 仓室曲线
│   ├── plot_phase()           # 相图
│   ├── plot_network_state()   # 网络快照
│   ├── plot_sweep()           # 扫描结果
│   └── plot_multiple_compartments()
├── config.py              # 配置加载
│   ├── load_config()      # YAML/JSON
│   ├── save_config()
│   └── validate_config()
└── cli.py                 # 命令行接口
    ├── cmd_run()          # run 子命令
    ├── cmd_sweep()        # sweep 子命令
    ├── cmd_plot()         # plot 子命令
    └── main()
```


## 四、配置文件完整字段参考

### 4.1 仓室模型配置

```yaml
simulation_type: compartment  # 必须: compartment | network
model: SIR                    # 必须: SIR | SIRD | SEIR | SEIRS

params:                       # 模型参数
  beta: 0.3
  gamma: 0.1

t_span: [0, 100]              # 时间区间
dt: 0.1                       # 时间步长
method: rk4                   # 积分方法: euler | rk4

N: 1000.0                     # 总人口
I0: 1.0                       # 初始感染人数

interventions:                # 可选
  - type: social_distancing
    start_time: 30
    end_time: 60
    intensity: 0.7
    # ... 其他干预参数

output:                       # 输出设置
  plot: true
  save_data: true
  output_dir: ./results
```

### 4.2 网络仿真配置

```yaml
simulation_type: network
model: SIR

graph_type: small_world       # 网络类型
n_agents: 500                 # 节点数
graph_kwargs:                 # 网络参数
  k: 6
  p: 0.1

params:
  beta: 0.25
  gamma: 0.1

t_span: [0, 150]
dt: 0.5

initial_infected: 2
seed: 42
n_repeats: 3                  # 扫描时用的重复次数

record_snapshots: false
snapshot_interval: 10

interventions: []
output: {}
```

### 4.3 参数扫描配置

在上述基础上增加:

```yaml
sweep_params:
  beta:                       # 参数名
    range: [0.05, 0.8]        # 方式一：范围 + 点数
    num: 20
  # 或:
  # gamma:
  #   values: [0.05, 0.1, 0.15, 0.2]  # 方式二：直接列出
  # 或:
  # mu:
  #   start: 0.001
  #   end: 0.02
  #   step: 0.001             # 方式三：步长

metrics:                      # 关注的指标
  - peak_infected
  - total_ever_infected
```
