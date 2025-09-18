#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hyperopt SVM 优化 - 高效版本
===========================

解决SVM优化卡住的问题：
1. 使用更小的数据集
2. 缩小参数搜索范围
3. 添加超时机制
4. 使用更快的核函数
"""

import warnings
warnings.filterwarnings("ignore", message="pkg_resources is deprecated")

import numpy as np
import time
from hyperopt import fmin, tpe, hp, Trials, STATUS_OK
from sklearn.datasets import load_breast_cancer, make_classification
from sklearn.svm import SVC
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler

print("🚀 Hyperopt SVM 优化 - 高效版本")
print("=" * 50)

# 1. 使用更小的数据集进行快速测试
print("加载数据集...")
data = load_breast_cancer()
X, y = data.data, data.target

# 为了加快速度，使用数据子集
X_small, _, y_small, _ = train_test_split(X, y, test_size=0.7, random_state=42, stratify=y)
print(f"使用数据子集: {X_small.shape[0]} 样本, {X_small.shape[1]} 特征")

# 标准化数据（SVM对数据尺度敏感）
scaler = StandardScaler()
X_small = scaler.fit_transform(X_small)

# 2. 定义更合理的搜索空间
svm_space = {
    'C': hp.loguniform('C', np.log(0.1), np.log(10)),      # 缩小范围：0.1到10
    'gamma': hp.loguniform('gamma', np.log(0.01), np.log(1)), # 缩小范围：0.01到1
    'kernel': hp.choice('kernel', ['rbf', 'linear'])        # 只使用最快的核函数
}

# 3. 添加超时的目标函数
def svm_objective(params):
    """SVM目标函数 - 带超时机制"""
    try:
        # 设置较短的超时时间
        start_time = time.time()
        
        model = SVC(**params, random_state=42, max_iter=1000)  # 限制迭代次数
        
        # 使用更少的交叉验证折数
        scores = cross_val_score(model, X_small, y_small, cv=3, scoring='accuracy', n_jobs=1)
        
        elapsed_time = time.time() - start_time
        print(f"  参数: {params}, 准确率: {np.mean(scores):.4f}, 时间: {elapsed_time:.2f}s")
        
        return {'loss': 1 - np.mean(scores), 'status': STATUS_OK}
        
    except Exception as e:
        print(f"  错误: {e}")
        return {'loss': 1.0, 'status': STATUS_OK}

# 4. 运行优化
print("\n开始优化支持向量机...")
print("参数范围:")
print("- C: 0.1 到 10 (对数分布)")
print("- gamma: 0.01 到 1 (对数分布)")  
print("- kernel: rbf 或 linear")
print("- 最大迭代次数: 1000")
print("- 交叉验证: 3折")

trials_svm = Trials()
best_svm = fmin(
    fn=svm_objective,
    space=svm_space,
    algo=tpe.suggest,
    max_evals=15,  # 减少评估次数
    trials=trials_svm,
    timeout=300    # 5分钟总超时
)

# 5. 显示结果
print(f"\n优化完成！")
print(f"最佳参数: {best_svm}")

# 转换参数
svm_param_map = {
    'kernel': ['rbf', 'linear']
}

best_svm_params = best_svm.copy()
for param, value in best_svm.items():
    if param in svm_param_map:
        best_svm_params[param] = svm_param_map[param][value]

print(f"实际最佳参数: {best_svm_params}")

# 6. 评估最佳模型
print("\n评估最佳模型...")
best_svm_model = SVC(**best_svm_params, random_state=42)
final_score = cross_val_score(best_svm_model, X_small, y_small, cv=3, scoring='accuracy').mean()
print(f"最佳SVM准确率: {final_score:.4f}")

# 7. 显示优化历史
print(f"\n优化历史:")
for i, trial in enumerate(trials_svm.trials):
    loss = trial['result']['loss']
    params = trial['misc']['vals']
    print(f"  尝试 {i+1}: 损失={loss:.4f}, 参数={params}")

print("\n✅ SVM优化完成！")
