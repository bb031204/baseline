import pandas as pd
import numpy as np
import json
import sys
import os
root_path = os.path.abspath(__file__)
root_path = '/'.join(root_path.split('/')[:-2])
sys.path.append(root_path)
from libcity.evaluator.utils import evaluate_model

config = {
    'model': 'HA',
    'lag': [24 * 7 * 12],
    'weight': [1],
    'dataset': 'wind',  # 修改数据集名称
    'train_rate': 0.7,
    'eval_rate': 0.1,
    'input_window': 12,
    'output_windows': 12,
    'null_value': 0,
    'metrics': ['MAE', 'MAPE', 'RMSE'],
    'num_nodes': 2048,  # 新增节点数配置
    'num_features': 2    # 新增特征数配置
}

def get_data(dataset):
    path = 'D:/bjut_MTS_prediction/raw_data/' + dataset + '/'
    csv_path = path + dataset + '_feature.csv'
    data = pd.read_csv(csv_path, header=None)
    T, _ = data.shape
    
    # 修改重塑逻辑：将4096列转换为(2048节点 × 2特征)
    data = data.values.reshape(T, config['num_nodes'], config['num_features'])
    print(f"数据形状: {data.shape} (时间步, 节点数, 特征数)")
    return data

def historical_average(data):
    t, n, f = data.shape
    train_rate = config.get('train_rate', 0.7)
    eval_rate = config.get('eval_rate', 0.1)
    output_window = 12
    lag = config.get('lag', 7*24*12)
    weight = config.get('weight', 1.0)
    null_value = config.get('null_value', 0)

    # 初始化多维数组
    y_true = []
    y_pred = []
    
    for i in range(int(t * (train_rate + eval_rate)), t):
        # 保持特征维度
        y_true.append(data[i, :, :])  # 形状变为 (N, F)
        
        y_pred_i = np.zeros((n, f))  # 初始化预测值为 (N, F)
        for j in range(len(lag)):
            inds = [k for k in range(i % lag[j], int(t * (train_rate + eval_rate)), lag[j])]
            history = data[inds, :, :]  # 形状 (n_samples, N, F)
            
            # 对每个特征独立处理
            null_mask = (history == null_value)
            history = history.astype(float)
            history[null_mask] = np.nan
            feature_means = np.nanmean(history, axis=0)  # 形状 (N, F)
            feature_means[np.isnan(feature_means)] = 0
            
            y_pred_i += weight[j] * feature_means
        
        y_pred.append(y_pred_i)  # 保持 (N, F) 形状

    # 转换维度为 (test_size, output_window, N, F)
    y_pred = np.array(y_pred)[:, None, :, :].repeat(output_window, axis=1)
    y_true = np.array(y_true)[:, None, :, :].repeat(output_window, axis=1)
    
    return y_pred, y_true

def main():
    print(config)
    data = get_data(config['dataset'])
    y_pred, y_true = historical_average(data)
    
    # 评估每个特征
    for feature_idx in range(config['num_features']):
        print(f"\n评估特征 {['u', 'v'][feature_idx]} 分量:")
        evaluate_model(
            y_pred=y_pred[..., feature_idx],  # 提取单个特征
            y_true=y_true[..., feature_idx],
            metrics=config['metrics'],
            path=f"{config['model']}_{config['dataset']}_feature{feature_idx}_metrics.csv"
        )

if __name__ == '__main__':
    main()