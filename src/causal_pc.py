# 导入必要的库
import numpy as np
import pandas as pd
from causallearn.search.ConstraintBased.PC import pc  # PC算法用于因果发现
from causallearn.utils.GraphUtils import GraphUtils  # 用于将因果图转换为可视化格式
import matplotlib.pyplot as plt
import networkx as nx  # 用于绘制因果图

# 设置随机种子以确保结果可重复
np.random.seed(42)

# 步骤 1: 模拟自动驾驶传感器数据
# 数据包含四个变量：天气（Weather）、车速（Speed）、道路状况（Road_Condition）、刹车距离（Braking_Distance）
# 假设因果关系：Weather -> Road_Condition -> Braking_Distance, Speed -> Braking_Distance
n_samples = 1000  # 样本数量

# 生成天气数据：0表示晴天，1表示雨天，概率分别为0.7和0.3
weather = np.random.choice([0, 1], size=n_samples, p=[0.7, 0.3])
# 生成道路状况数据：受天气影响，雨天道路更滑，加入高斯噪声
road_condition = 0.8 * weather + np.random.normal(0, 0.2, n_samples)
# 生成车速数据：均匀分布，范围20-80 km/h
speed = np.random.uniform(20, 80, n_samples)
# 生成刹车距离数据：受道路状况和车速影响，加入高斯噪声
braking_distance = 0.5 * road_condition + 0.1 * speed + np.random.normal(0, 0.5, n_samples)

# 将数据组织成 DataFrame，方便后续处理
data = pd.DataFrame({
    'Weather': weather,
    'Speed': speed,
    'Road_Condition': road_condition,
    'Braking_Distance': braking_distance
})

# 步骤 2: 应用 PC 算法进行因果发现
# 将 DataFrame 转换为 numpy 数组，因为 causal-learn 需要数组格式
data_array = data.to_numpy()

# 运行 PC 算法
# 参数说明：
# - alpha=0.05：显著性水平，用于条件独立性测试
# - indep_test='fisherz'：使用 Fisher-Z 测试，适用于连续变量
cg = pc(data_array, alpha=0.05, indep_test='fisherz')

# 步骤 3: 可视化因果图
# 使用更稳定的方法创建NetworkX图
nx_graph = nx.DiGraph()

# 定义节点标签
node_labels = {0: 'Weather', 1: 'Speed', 2: 'Road_Condition', 3: 'Braking_Distance'}

# 添加节点
for i, label in node_labels.items():
    nx_graph.add_node(label)

# 从causal-learn图中提取边信息并添加到NetworkX图
try:
    # 获取邻接矩阵
    adj_matrix = cg.G.graph
    n_nodes = len(node_labels)
    
    # 遍历邻接矩阵，添加边
    for i in range(n_nodes):
        for j in range(n_nodes):
            if adj_matrix[i, j] == 1:  # 有向边 i -> j
                nx_graph.add_edge(node_labels[i], node_labels[j])
            elif adj_matrix[i, j] == -1:  # 有向边 j -> i
                nx_graph.add_edge(node_labels[j], node_labels[i])
    
    print(f"✅ 成功创建因果图，包含 {nx_graph.number_of_nodes()} 个节点和 {nx_graph.number_of_edges()} 条边")
    
except Exception as e:
    print(f"❌ 创建图时出错: {e}")
    # 如果出错，创建一个示例图
    nx_graph.add_edges_from([
        ('Weather', 'Road_Condition'),
        ('Speed', 'Braking_Distance'),
        ('Road_Condition', 'Braking_Distance')
    ])
    print("使用示例因果关系创建图")

# 绘制因果图
plt.figure(figsize=(10, 8))  # 设置画布大小
pos = nx.spring_layout(nx_graph, seed=42)  # 使用固定种子的spring布局

# 绘制网络图
nx.draw_networkx_nodes(nx_graph, pos, node_color='lightblue', 
                      node_size=2000, alpha=0.9)
nx.draw_networkx_labels(nx_graph, pos, font_size=10, font_weight='bold')
nx.draw_networkx_edges(nx_graph, pos, edge_color='gray', 
                      arrows=True, arrowsize=20, arrowstyle='->')

plt.title("因果图：天气对刹车距离的影响", fontsize=14, fontweight='bold')
plt.axis('off')  # 隐藏坐标轴
plt.tight_layout()
plt.savefig("causal_graph.png", dpi=300, bbox_inches='tight')  # 保存高质量图像
plt.show()  # 显示图像

# 步骤 4: 打印发现的因果边
print("发现的因果边：")
for edge in cg.G.get_graph_edges():
    print(edge)  # 输出边的详细信息