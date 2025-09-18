#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hyperopt 入门教程
================

这个教程将带你学习Hyperopt的基本用法，包括：
1. 简单函数优化
2. 机器学习超参数优化
3. 结果分析和可视化

作者: AI Assistant
日期: 2024
"""

import numpy as np
import matplotlib.pyplot as plt
from hyperopt import fmin, tpe, hp, Trials, STATUS_OK, space_eval
from sklearn.datasets import load_breast_cancer, make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.model_selection import cross_val_score
import pandas as pd

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

print("=" * 60)
print("Hyperopt 入门教程")
print("=" * 60)

# =============================================================================
# 示例1: 简单函数优化
# =============================================================================
print("\n📚 示例1: 简单函数优化")
print("-" * 40)

def simple_function(params):
    """
    简单的二次函数: f(x, y) = (x-2)² + (y-3)²
    最小值在 (2, 3) 处，值为 0
    """
    x, y = params['x'], params['y']
    return (x - 2) ** 2 + (y - 3) ** 2

# 定义搜索空间
simple_space = {
    'x': hp.uniform('x', -10, 10),  # x在-10到10之间
    'y': hp.uniform('y', -10, 10)   # y在-10到10之间
}

# 运行优化
print("开始优化简单函数...")
trials_simple = Trials()
best_simple = fmin(
    fn=simple_function,
    space=simple_space,
    algo=tpe.suggest,
    max_evals=100,
    trials=trials_simple
)

print(f"最佳参数: {best_simple}")
print(f"最佳函数值: {simple_function(best_simple):.6f}")
print(f"理论最优值: 0.0 (在点(2, 3)处)")

# =============================================================================
# 示例2: 机器学习超参数优化 - 随机森林
# =============================================================================
print("\n📚 示例2: 随机森林超参数优化")
print("-" * 40)

# 加载数据
data = load_breast_cancer()
X, y = data.data, data.target

print(f"数据集大小: {X.shape}")
print(f"类别分布: {np.bincount(y)}")

# 定义随机森林的搜索空间
rf_space = {
    'n_estimators': hp.choice('n_estimators', range(10, 201, 10)),  # 10-200，步长10
    'max_depth': hp.choice('max_depth', [None] + list(range(3, 21))),  # None或3-20
    'min_samples_split': hp.choice('min_samples_split', range(2, 21)),  # 2-20
    'min_samples_leaf': hp.choice('min_samples_leaf', range(1, 11)),    # 1-10
    'bootstrap': hp.choice('bootstrap', [True, False])
}

def rf_objective(params):
    """随机森林目标函数"""
    model = RandomForestClassifier(**params, random_state=42, n_jobs=-1)
    scores = cross_val_score(model, X, y, cv=5, scoring='accuracy', n_jobs=-1)
    return {'loss': 1 - np.mean(scores), 'status': STATUS_OK}

# 运行优化
print("开始优化随机森林...")
trials_rf = Trials()
best_rf = fmin(
    fn=rf_objective,
    space=rf_space,
    algo=tpe.suggest,
    max_evals=50,
    trials=trials_rf
)

# 转换参数（因为hp.choice返回索引）
rf_param_map = {
    'n_estimators': list(range(10, 201, 10)),
    'max_depth': [None] + list(range(3, 21)),
    'min_samples_split': list(range(2, 21)),
    'min_samples_leaf': list(range(1, 11)),
    'bootstrap': [True, False]
}

best_rf_params = {}
for param, value in best_rf.items():
    best_rf_params[param] = rf_param_map[param][value]

print(f"最佳随机森林参数: {best_rf_params}")

# 评估最佳模型
best_rf_model = RandomForestClassifier(**best_rf_params, random_state=42, n_jobs=-1)
best_rf_score = cross_val_score(best_rf_model, X, y, cv=5, scoring='accuracy').mean()
print(f"最佳随机森林准确率: {best_rf_score:.4f}")

# =============================================================================
# 示例3: 支持向量机超参数优化
# =============================================================================
print("\n📚 示例3: 支持向量机超参数优化")
print("-" * 40)

# 定义SVM的搜索空间
svm_space = {
    'C': hp.loguniform('C', np.log(0.001), np.log(1000)),  # 0.001到1000的对数分布
    'gamma': hp.loguniform('gamma', np.log(0.0001), np.log(10)),  # 0.0001到10的对数分布
    'kernel': hp.choice('kernel', ['rbf', 'poly', 'sigmoid'])
}

def svm_objective(params):
    """SVM目标函数"""
    model = SVC(**params, random_state=42)
    scores = cross_val_score(model, X, y, cv=3, scoring='accuracy')  # 减少cv以加快速度
    return {'loss': 1 - np.mean(scores), 'status': STATUS_OK}

# 运行优化
print("开始优化支持向量机...")
trials_svm = Trials()
best_svm = fmin(
    fn=svm_objective,
    space=svm_space,
    algo=tpe.suggest,
    max_evals=30,
    trials=trials_svm
)

# 转换参数
svm_param_map = {
    'kernel': ['rbf', 'poly', 'sigmoid']
}

best_svm_params = best_svm.copy()
for param, value in best_svm.items():
    if param in svm_param_map:
        best_svm_params[param] = svm_param_map[param][value]

print(f"最佳SVM参数: {best_svm_params}")

# 评估最佳模型
best_svm_model = SVC(**best_svm_params, random_state=42)
best_svm_score = cross_val_score(best_svm_model, X, y, cv=3, scoring='accuracy').mean()
print(f"最佳SVM准确率: {best_svm_score:.4f}")

# =============================================================================
# 示例4: 结果分析和可视化
# =============================================================================
print("\n📚 示例4: 结果分析和可视化")
print("-" * 40)

def plot_optimization_results(trials, title, param_names=None):
    """绘制优化过程"""
    losses = [t['result']['loss'] for t in trials.trials]
    best_losses = [min(losses[:i+1]) for i in range(len(losses))]
    
    plt.figure(figsize=(12, 5))
    
    # 子图1: 损失函数变化
    plt.subplot(1, 2, 1)
    plt.plot(losses, 'b-', alpha=0.6, label='每次尝试的损失')
    plt.plot(best_losses, 'r-', linewidth=2, label='历史最佳损失')
    plt.xlabel('尝试次数')
    plt.ylabel('损失值')
    plt.title(f'{title} - 优化过程')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 子图2: 参数分布（如果有参数名）
    if param_names and len(trials.trials) > 0:
        plt.subplot(1, 2, 2)
        param_data = []
        for trial in trials.trials:
            if 'misc' in trial and 'vals' in trial['misc']:
                param_values = []
                for param in param_names:
                    if param in trial['misc']['vals']:
                        val = trial['misc']['vals'][param][0]
                        param_data.append(val)
        
        if param_data:
            plt.hist(param_data, bins=20, alpha=0.7, edgecolor='black')
            plt.xlabel('参数值')
            plt.ylabel('频次')
            plt.title(f'{title} - 参数分布')
            plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

# 绘制随机森林优化结果
print("绘制优化结果...")
plot_optimization_results(trials_rf, "随机森林", ['n_estimators', 'max_depth'])

# =============================================================================
# 示例5: 高级功能 - 自定义搜索空间
# =============================================================================
print("\n📚 示例5: 高级功能 - 条件搜索空间")
print("-" * 40)

def conditional_space():
    """条件搜索空间示例"""
    return hp.choice('model_type', [
        {
            'type': 'random_forest',
            'n_estimators': hp.choice('rf_n_estimators', range(10, 101, 10)),
            'max_depth': hp.choice('rf_max_depth', [None] + list(range(3, 16)))
        },
        {
            'type': 'svm',
            'C': hp.loguniform('svm_C', np.log(0.1), np.log(100)),
            'gamma': hp.loguniform('svm_gamma', np.log(0.001), np.log(1))
        }
    ])

def conditional_objective(params):
    """条件目标函数"""
    model_type = params['type']
    
    if model_type == 'random_forest':
        model = RandomForestClassifier(
            n_estimators=params['n_estimators'],
            max_depth=params['max_depth'],
            random_state=42
        )
    else:  # svm
        model = SVC(
            C=params['C'],
            gamma=params['gamma'],
            random_state=42
        )
    
    scores = cross_val_score(model, X, y, cv=3, scoring='accuracy')
    return {'loss': 1 - np.mean(scores), 'status': STATUS_OK}

# 运行条件优化
print("开始条件优化...")
trials_conditional = Trials()
best_conditional = fmin(
    fn=conditional_objective,
    space=conditional_space(),
    algo=tpe.suggest,
    max_evals=30,
    trials=trials_conditional
)

print(f"最佳模型类型和参数: {best_conditional}")

# =============================================================================
# 总结
# =============================================================================
print("\n" + "=" * 60)
print("🎉 教程总结")
print("=" * 60)

print("\n📋 本教程涵盖的内容:")
print("1. ✅ 简单函数优化 - 学习基本的Hyperopt用法")
print("2. ✅ 随机森林超参数优化 - 机器学习应用")
print("3. ✅ 支持向量机优化 - 不同算法类型")
print("4. ✅ 结果可视化 - 分析优化过程")
print("5. ✅ 条件搜索空间 - 高级功能")

print("\n🔑 关键概念:")
print("• fmin(): 主要的优化函数")
print("• hp.uniform(), hp.choice(), hp.loguniform(): 不同的参数分布")
print("• tpe.suggest: TPE优化算法")
print("• Trials: 存储优化历史")
print("• STATUS_OK: 成功状态标识")

print("\n💡 最佳实践:")
print("• 合理设置max_evals，平衡效果和计算时间")
print("• 使用合适的参数分布类型")
print("• 设置随机种子保证结果可重现")
print("• 可视化优化过程帮助理解")
print("• 根据问题特点选择合适的搜索空间")

print("\n🚀 下一步学习建议:")
print("• 尝试更复杂的搜索空间")
print("• 学习其他优化算法（如rand.suggest）")
print("• 探索并行优化")
print("• 学习如何保存和恢复优化结果")

print("\n教程完成！🎊")
