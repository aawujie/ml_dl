# 导入必要的库
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from hyperopt import fmin, tpe, hp, Trials, STATUS_OK

# 加载数据集
data = load_breast_cancer()
X = data.data  # 特征
y = data.target  # 标签

# 1. 定义超参数搜索空间
param_space = {
    # 随机森林中树的数量，可以是10到200之间的整数
    'n_estimators': hp.randint('n_estimators', 191) + 10,  # 10-200
    # 每棵树的最大深度，可以是3到15之间的整数，或者None
    'max_depth': hp.choice('max_depth', [None] + list(range(3, 16))),
    # 分裂节点时需要考虑的最小样本数
    'min_samples_split': hp.randint('min_samples_split', 10) + 2,  # 2-11
    # 叶子节点需要的最小样本数
    'min_samples_leaf': hp.randint('min_samples_leaf', 10) + 1,  # 1-10
    # 是否使用bootstrap抽样
    'bootstrap': hp.choice('bootstrap', [True, False])
}

# 2. 定义评估函数
def objective(params):
    # 创建模型
    model = RandomForestClassifier(**params, random_state=42)
    
    # 使用交叉验证评估模型
    scores = cross_val_score(model, X, y, cv=5, scoring='accuracy')
    
    # 计算平均准确率
    accuracy = np.mean(scores)
    
    # Hyperopt会最小化损失，所以返回1-准确率作为损失
    return {'loss': 1 - accuracy, 'status': STATUS_OK}

# 3. 运行超参数搜索
trials = Trials()  # 用于存储搜索过程中的结果

# 使用TPE算法进行优化，最多尝试50组参数
best_params = fmin(
    fn=objective,
    space=param_space,
    algo=tpe.suggest,
    max_evals=50,
    trials=trials,
    rstate=np.random.default_rng(42)  # 设置随机种子，保证结果可重现
)

# 4. 打印最佳参数
print("最佳超参数:")
print(best_params)

# 由于hp.choice返回的是索引，需要转换为实际值
param_translation = {
    'max_depth': [None] + list(range(3, 16)),
    'bootstrap': [True, False]
}

for param, value in best_params.items():
    if param in param_translation:
        best_params[param] = param_translation[param][value]

# 5. 使用最佳参数创建最终模型并评估
best_model = RandomForestClassifier(** best_params, random_state=42)
final_score = cross_val_score(best_model, X, y, cv=5, scoring='accuracy').mean()
print(f"\n使用最佳参数的模型准确率: {final_score:.4f}")
