#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hyperopt 完整示例 - 整合版
========================

包含SVM优化、结果查看、保存加载等所有功能
"""

import warnings
warnings.filterwarnings("ignore", message="pkg_resources is deprecated")

import numpy as np
import pickle
import time
from hyperopt import fmin, tpe, hp, Trials, STATUS_OK
from sklearn.datasets import load_breast_cancer
from sklearn.svm import SVC
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler

print("🚀 Hyperopt 完整示例 - 整合版")
print("=" * 60)

# =============================================================================
# 1. 数据准备
# =============================================================================
print("\n📊 1. 数据准备")
print("-" * 30)

data = load_breast_cancer()
X, y = data.data, data.target
print(f"原始数据集: {X.shape[0]} 样本, {X.shape[1]} 特征")

# 使用数据子集加快速度
X_small, _, y_small, _ = train_test_split(X, y, test_size=0.7, random_state=42, stratify=y)
print(f"使用数据子集: {X_small.shape[0]} 样本, {X_small.shape[1]} 特征")

# 标准化数据（SVM对数据尺度敏感）
scaler = StandardScaler()
X_small = scaler.fit_transform(X_small)
print("✅ 数据标准化完成")

# =============================================================================
# 2. 定义搜索空间
# =============================================================================
print("\n🔍 2. 定义搜索空间")
print("-" * 30)

space = {
    'C': hp.loguniform('C', np.log(0.1), np.log(10)),      # C: 0.1到10
    'gamma': hp.loguniform('gamma', np.log(0.01), np.log(1)), # gamma: 0.01到1
    'kernel': hp.choice('kernel', ['rbf', 'linear'])        # kernel: rbf或linear
}

print("参数范围:")
print("- C: 0.1 到 10 (对数分布)")
print("- gamma: 0.01 到 1 (对数分布)")
print("- kernel: rbf 或 linear")

# =============================================================================
# 3. 定义目标函数
# =============================================================================
print("\n🎯 3. 定义目标函数")
print("-" * 30)

def objective(params):
    """SVM目标函数 - 带详细输出"""
    try:
        start_time = time.time()
        
        model = SVC(**params, random_state=42, max_iter=1000)
        scores = cross_val_score(model, X_small, y_small, cv=3, scoring='accuracy', n_jobs=1)
        
        elapsed_time = time.time() - start_time
        accuracy = np.mean(scores)
        loss = 1 - accuracy
        
        print(f"  参数: {params}")
        print(f"  准确率: {accuracy:.4f}, 损失: {loss:.4f}, 时间: {elapsed_time:.2f}s")
        
        return {'loss': loss, 'status': STATUS_OK}
        
    except Exception as e:
        print(f"  错误: {e}")
        return {'loss': 1.0, 'status': STATUS_OK}

print("✅ 目标函数定义完成")

# =============================================================================
# 4. 运行优化
# =============================================================================
print("\n⚡ 4. 运行优化")
print("-" * 30)

trials = Trials()
print("开始优化...")

best = fmin(
    fn=objective,
    space=space,
    algo=tpe.suggest,
    max_evals=10,  # 10次评估
    trials=trials,
    timeout=300    # 5分钟超时
)

print("✅ 优化完成！")

# =============================================================================
# 5. 结果分析
# =============================================================================
print("\n📈 5. 结果分析")
print("-" * 30)

# 5.1 最佳参数
print(f"🏆 最佳参数: {best}")

# 5.2 参数转换
param_map = {'kernel': ['rbf', 'linear']}
best_params = best.copy()
for param, value in best.items():
    if param in param_map:
        best_params[param] = param_map[param][value]

print(f"🔄 转换后参数: {best_params}")

# 5.3 优化统计
print(f"\n📊 优化统计:")
print(f"总尝试次数: {len(trials.trials)}")
print(f"成功次数: {sum(1 for t in trials.trials if t['result']['status'] == STATUS_OK)}")

losses = [t['result']['loss'] for t in trials.trials if t['result']['status'] == STATUS_OK]
if losses:
    print(f"最佳损失: {min(losses):.4f}")
    print(f"最差损失: {max(losses):.4f}")
    print(f"平均损失: {np.mean(losses):.4f}")
    print(f"最佳准确率: {1 - min(losses):.4f}")

# 5.4 详细尝试记录
print(f"\n📋 所有尝试记录:")
print("-" * 40)
for i, trial in enumerate(trials.trials):
    print(f"\n尝试 {i+1}:")
    print(f"  状态: {trial['result']['status']}")
    print(f"  损失: {trial['result']['loss']:.4f}")
    print(f"  参数: {trial['misc']['vals']}")

# =============================================================================
# 6. 保存结果
# =============================================================================
print("\n💾 6. 保存结果")
print("-" * 30)

try:
    # 保存trials对象
    with open('hyperopt_trials.pkl', 'wb') as f:
        pickle.dump(trials, f)
    print("✅ 已保存到: hyperopt_trials.pkl")
    
    # 保存最佳参数
    with open('best_params.txt', 'w') as f:
        f.write(f"最佳参数: {best}\n")
        f.write(f"转换后参数: {best_params}\n")
        f.write(f"最佳损失: {min(losses):.4f}\n")
        f.write(f"最佳准确率: {1 - min(losses):.4f}\n")
    print("✅ 已保存到: best_params.txt")
    
except Exception as e:
    print(f"❌ 保存失败: {e}")

# =============================================================================
# 7. 加载结果
# =============================================================================
print("\n📂 7. 加载结果")
print("-" * 30)

try:
    with open('hyperopt_trials.pkl', 'rb') as f:
        loaded_trials = pickle.load(f)
    print(f"✅ 成功加载，包含 {len(loaded_trials.trials)} 次尝试")
    
    # 显示加载的结果
    print("加载的第一次尝试:")
    first_trial = loaded_trials.trials[0]
    print(f"  参数: {first_trial['misc']['vals']}")
    print(f"  损失: {first_trial['result']['loss']:.4f}")
    
except Exception as e:
    print(f"❌ 加载失败: {e}")

# =============================================================================
# 8. 最终评估
# =============================================================================
print("\n🎯 8. 最终评估")
print("-" * 30)

# 使用最佳参数创建最终模型
best_model = SVC(**best_params, random_state=42)
final_score = cross_val_score(best_model, X_small, y_small, cv=3, scoring='accuracy').mean()
print(f"最终模型准确率: {final_score:.4f}")

print("\n🎉 完整示例运行完成！")
print("=" * 60)
