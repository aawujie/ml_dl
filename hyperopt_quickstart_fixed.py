#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hyperopt 快速入门 (修复警告版本)
===============================

最简单的Hyperopt使用示例，适合初学者快速上手
修复了 pkg_resources 警告问题
"""

import warnings
# 忽略 pkg_resources 警告
warnings.filterwarnings("ignore", message="pkg_resources is deprecated")

import numpy as np
from hyperopt import fmin, tpe, hp, Trials, STATUS_OK
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score

print("🚀 Hyperopt 快速入门 (无警告版本)")
print("=" * 50)

# 1. 加载数据
data = load_breast_cancer()
X, y = data.data, data.target
print(f"数据集: {X.shape[0]} 样本, {X.shape[1]} 特征")

# 2. 定义搜索空间
space = {
    'n_estimators': hp.choice('n_estimators', [10, 50, 100, 200]),  # 树的数量
    'max_depth': hp.choice('max_depth', [3, 5, 10, None]),          # 树的深度
    'min_samples_split': hp.choice('min_samples_split', [2, 5, 10]) # 分裂最小样本数
}

# 3. 定义目标函数
def objective(params):
    model = RandomForestClassifier(**params, random_state=42)
    scores = cross_val_score(model, X, y, cv=3, scoring='accuracy')
    return {'loss': 1 - np.mean(scores), 'status': STATUS_OK}

# 4. 运行优化
print("开始优化...")
trials = Trials()
best = fmin(
    fn=objective,
    space=space,
    algo=tpe.suggest,
    max_evals=20,
    trials=trials
)

# 5. 显示结果
print(f"\n最佳参数: {best}")
print(f"优化了 {len(trials.trials)} 次")

# 转换参数索引为实际值
param_map = {
    'n_estimators': [10, 50, 100, 200],
    'max_depth': [3, 5, 10, None],
    'min_samples_split': [2, 5, 10]
}

best_params = {}
for param, value in best.items():
    best_params[param] = param_map[param][value]

print(f"实际最佳参数: {best_params}")

# 6. 评估最佳模型
best_model = RandomForestClassifier(**best_params, random_state=42)
final_score = cross_val_score(best_model, X, y, cv=3, scoring='accuracy').mean()
print(f"最佳准确率: {final_score:.4f}")

print("\n✅ 快速入门完成！(无警告版本)")
