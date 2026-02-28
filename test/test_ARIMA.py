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
import warnings
import pdb
warnings.filterwarnings("ignore", message="Non-invertible starting MA parameters found")
warnings.filterwarnings("ignore", message="Non-stationary starting autoregressive parameters found")

config = {
    'model': 'ARIMA',
    'p_range': [0, 4],
    'd_range': [0, 3],
    'q_range': [0, 4],
    'dataset': 'wind',
    'train_rate': 0.7,
    'eval_rate': 0.1,
    'input_window': 12,
    'output_window': 12,
    'metrics': ['MAE', 'MAPE', 'RMSE']
}


def get_data(dataset):
    # # path
    path = 'D:/bjut_MTS_prediction/raw_data/' + dataset + '/'
    csv_path = path + dataset + '_feature.csv'
    data = pd.read_csv(csv_path, header=None)
    T, N = data.shape
    data = data.values.reshape(T, N, 1)
    print(data.shape)
    return data


# Try to find the best (p,d,q) parameters for ARIMA
def order_select_pred(data):
    # data: (T, F)
    res = ARIMA(data, order=(0, 0, 0)).fit()
    bic = res.bic
    p_range = config.get('p_range', [0, 1]) # 原版是4，3，4
    d_range = config.get('d_range', [0, 1])
    q_range = config.get('q_range', [0, 1])
    with warnings.catch_warnings():
        warnings.simplefilter("error", category=ConvergenceWarning)
        warnings.simplefilter("error", category=RuntimeWarning)
        for p in range(p_range[0], p_range[1]):
            for d in range(d_range[0], d_range[1]):
                for q in range(q_range[0], q_range[1]):
                    try:
                        cur_res = ARIMA(data, order=(p, d, q)).fit()
                    except:
                        continue
                    if cur_res.bic < bic:
                        bic = cur_res.bic
                        res = cur_res
    return res


def arima(data):
    output_window = config.get('output_window', 12)
    # pdb.set_trace()# output_window = 12
    y_pred = []  # (num_samples, N, out, F)
    data = data.swapaxes(1, 2)  # (num_samples, N, out, F)  (3396, 307, 12, 1)
    print(data.shape)
    data = data[:40,:,:,:]
    for time_slot in tqdm(data, 'ts'):  # (N, out, F)
        y_pred_ele = []  # (N, out, F)
        # Different nodes should be predict by different ARIMA models instance.
        time_slot = time_slot[:,:,:]
        for seq in time_slot:  # (out, F)
            pred = order_select_pred(seq).forecast(steps=output_window)
            pred = pred.reshape((-1, seq.shape[1]))  # (out, F)
            y_pred_ele.append(pred)
        y_pred.append(y_pred_ele)
    return np.array(y_pred).swapaxes(1, 2)  # (num_samples, out, N, F)


def main():
    print(config)
    data = get_data(config.get('dataset', ''))
    trainx, trainy, testx, testy = preprocess_data(data, config)
    print(testx.shape)
    testx = testx[:, :, :10]
    testy = testy[:40, :, :10]
    print('testy',testy.shape)
    # print(testx.shape)

    y_pred = arima(testx)
    print('ypred:',y_pred.shape)
    # pdb.set_trace()
    evaluate_model(y_pred=y_pred, y_true=testy, metrics=config['metrics'],
                   mode='average',path=config['model']+'_'+config['dataset']+'_metrics.csv')
    


if __name__ == '__main__':
    main()
