import json
import warnings
import os
import sys
import numpy as np
import pandas as pd
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from tqdm import tqdm
from statsmodels.tsa.arima.model import ARIMA
root_path = os.path.abspath(__file__)
root_path = '/'.join(root_path.split('/')[:-2])
sys.path.append(root_path)
from libcity.evaluator.utils import evaluate_model
from libcity.utils import preprocess_data

warnings.filterwarnings("ignore", message="Non-invertible starting MA parameters found")
warnings.filterwarnings("ignore", message="Non-stationary starting autoregressive parameters found")

config = {
    'model': 'ARIMA',
    'p_range': [0, 4],
    'd_range': [0, 3],
    'q_range': [0, 4],
    'dataset': 'wind',  # 修改数据集名称
    'train_rate': 0.7,
    'eval_rate': 0.1,
    'input_window': 12,
    'output_window': 12,
    'metrics': ['MAE', 'MAPE', 'RMSE'],
    'num_nodes': 2048,  # 新增节点数
    'num_features': 2    # 新增特征数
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

def order_select_pred(data):
    # 修改为支持多特征输入 (T, F)
    best_models = []
    for feature in range(data.shape[1]):
        ts = data[:, feature]  # 提取单特征序列
        res = ARIMA(ts, order=(0, 0, 0)).fit()
        bic = res.bic
        
        p_range = config.get('p_range', [0, 4])
        d_range = config.get('d_range', [0, 3])
        q_range = config.get('q_range', [0, 4])
        
        with warnings.catch_warnings():
            warnings.simplefilter("error", category=ConvergenceWarning)
            for p in range(p_range[0], p_range[1]):
                for d in range(d_range[0], d_range[1]):
                    for q in range(q_range[0], q_range[1]):
                        try:
                            cur_res = ARIMA(ts, order=(p, d, q)).fit()
                        except:
                            continue
                        if cur_res.bic < bic:
                            bic = cur_res.bic
                            res = cur_res
        best_models.append(res)
    return best_models

def arima(data):
    output_window = config.get('output_window', 12)
    y_pred = np.zeros((data.shape[0], output_window, config['num_nodes'], config['num_features']))
    
    # 修改数据维度处理
    data = data.swapaxes(1, 3)  # (num_samples, F, out, N)
    print(f"输入数据形状: {data.shape}")
    
    for sample_idx in tqdm(range(data.shape[0]), desc="样本进度"):
        for node_idx in tqdm(range(config['num_nodes']), desc="节点进度", leave=False):
            # 对每个节点的两个特征分别建模
            node_data = data[sample_idx, :, :, node_idx]  # (F, out)
            
            models = order_select_pred(node_data.T)  # (out, F) -> (F, out)
            
            # 对每个特征进行预测
            for feature_idx, model in enumerate(models):
                pred = model.forecast(steps=output_window)
                y_pred[sample_idx, :, node_idx, feature_idx] = pred
                
    return y_pred

def main():
    print(config)
    data = get_data(config['dataset'])
    
    # 创建配置副本并添加input_dim
    updated_config = config.copy()
    updated_config['input_dim'] = updated_config['num_features']
    
    # 使用更新后的配置进行预处理
    trainx, trainy, testx, testy = preprocess_data(data, updated_config)
    
    # 评估每个特征
    y_pred = arima(testx)
    for feature_idx in range(config['num_features']):
        print(f"\n评估特征 {['u', 'v'][feature_idx]} 分量:")
        evaluate_model(
            y_pred=y_pred[..., feature_idx],
            y_true=testy[..., feature_idx],
            metrics=config['metrics'],
            path=f"{config['model']}_{config['dataset']}_feature{feature_idx}_metrics.csv"
        )
if __name__ == '__main__':
    main()