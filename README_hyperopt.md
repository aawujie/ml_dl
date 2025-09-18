# Hyperopt 学习指南

## 📚 文件说明

### 核心文件
- `hyperopt_quickstart.py` - **推荐从这里开始**，最简单的入门示例
- `hyperopt_tutorial.py` - 完整的教程，包含多个高级示例
- `ml.py` - 你原有的示例代码
- `run_hyperopt_examples.py` - 自动运行所有示例的脚本

### 依赖文件
- `requirements.txt` - 项目依赖包

## 🚀 快速开始

### 1. 安装依赖
```bash
# 使用 uv (推荐)
uv pip install -r requirements.txt

# 或使用 pip
pip install -r requirements.txt
```

### 2. 运行示例

#### 方式1: 运行快速入门 (推荐)
```bash
# 无警告版本
uv run hyperopt_quickstart_fixed.py

# 或原版本 (可能有警告)
uv run hyperopt_quickstart.py
```

#### 方式2: 运行完整教程
```bash
uv run hyperopt_tutorial.py
```

#### 方式3: 自动运行所有示例
```bash
uv run run_hyperopt_examples.py
```

## ⚠️ 常见问题解决

### 问题1: ModuleNotFoundError: No module named 'sklearn'
**解决方案**: 确保安装了 scikit-learn
```bash
uv pip install scikit-learn
```

### 问题2: pkg_resources 警告
**解决方案**: 使用 `hyperopt_quickstart_fixed.py` 版本，已经修复了警告问题

## 📖 学习路径

### 初学者路径
1. **hyperopt_quickstart.py** - 理解基本概念
2. **hyperopt_tutorial.py** - 学习高级功能
3. **ml.py** - 查看你的原始代码

### 进阶学习
1. 尝试修改搜索空间
2. 使用不同的优化算法
3. 学习并行优化
4. 探索条件搜索空间

## 🔑 核心概念

### 1. 搜索空间定义
```python
space = {
    'param1': hp.choice('param1', [1, 2, 3]),      # 离散选择
    'param2': hp.uniform('param2', 0, 1),          # 均匀分布
    'param3': hp.loguniform('param3', 0, 1)       # 对数分布
}
```

### 2. 目标函数
```python
def objective(params):
    # 你的模型训练和评估代码
    return {'loss': loss_value, 'status': STATUS_OK}
```

### 3. 运行优化
```python
best = fmin(
    fn=objective,
    space=space,
    algo=tpe.suggest,
    max_evals=100,
    trials=trials
)
```

## 💡 最佳实践

1. **合理设置搜索空间** - 不要太大也不要太小
2. **选择合适的评估次数** - 平衡效果和计算时间
3. **使用交叉验证** - 获得更可靠的评估
4. **设置随机种子** - 保证结果可重现
5. **可视化结果** - 理解优化过程

## 🐛 常见问题

### Q: 优化时间太长怎么办？
A: 减少 `max_evals` 或使用更小的搜索空间

### Q: 如何保存优化结果？
A: 使用 `pickle` 保存 `trials` 对象

### Q: 如何并行优化？
A: 使用 `hyperopt-mongo-worker` 或 `joblib`

## 📚 进一步学习

- [Hyperopt官方文档](http://hyperopt.github.io/hyperopt/)
- [TPE算法论文](https://papers.nips.cc/paper/2011/hash/86e8f7ab32cfd12577bc2619bc635690-Abstract.html)
- [贝叶斯优化综述](https://arxiv.org/abs/1012.2599)

## 🎯 下一步

1. 尝试优化你自己的模型
2. 学习其他超参数优化库 (Optuna, Scikit-Optimize)
3. 探索神经网络架构搜索 (NAS)
4. 学习多目标优化

祝你学习愉快！🎉
