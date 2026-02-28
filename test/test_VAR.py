import pandas as pd
import numpy as np
import json
import sys
import os
from statsmodels.tsa.api import VAR
root_path = os.path.abspath(__file__)
root_path = '/'.join(root_path.split('/')[:-2])
sys.path.append(root_path)
from libcity.utils import StandardScaler
from libcity.evaluator.utils import evaluate_model
from libcity.utils import preprocess_data


config = {
    'model': 'VAR',
    'maxlags': 1,
    'dataset': 'METR_LA',
    'train_rate': 0.7,
    'eval_rate': 0.1,
    'input_window': 12,
    'output_windows': 12,
    'metrics': ['MAE', 'MAPE',  'RMSE']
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


def run_VAR(data, inputs):
    ts, points, f = data.shape
    train_rate = config.get('train_rate', 0.7)
    eval_rate = config.get('eval_rate', 0.1)
    # output_window = config.get('output_window', 3)
    output_window = 12
    maxlags = config.get("maxlag", 1)

    data = data.reshape(ts, -1)[:int(ts * (train_rate + eval_rate))]  # (train_size, N * F)
    scaler = StandardScaler(data.mean(), data.std())
    data = scaler.transform(data)

    model = VAR(data)
    results = model.fit(maxlags=maxlags, ic='aic')

    inputs = inputs.reshape(inputs.shape[0], inputs.shape[1], -1)  # (num_samples, out, N * F)
    y_pred = []  # (num_samples, out, N, F)
    for sample in inputs:  # (out, N * F)
        sample = scaler.transform(sample[-maxlags:])  # (T, N, F)
        
        out = results.forecast(sample, output_window)  # (out, N * F)
        out = scaler.inverse_transform(out)  # (out, N * F)
        y_pred.append(out.reshape(output_window, points, f))
    y_pred = np.array(y_pred)  # (num_samples, out, N, F)
    return y_pred


def main():
    print(config)
    data = get_data(config.get('dataset', ''))
    trainx, trainy, testx, testy = preprocess_data(data, config)
    y_pred = run_VAR(data, testx)
    print('---')
    print(y_pred.shape)
    print(testy.shape)
    evaluate_model(y_pred=y_pred, y_true=testy, metrics=config['metrics'],
                    mode='average',path=config['model']+'_'+config['dataset']+'_metrics.csv')


if __name__ == '__main__':
    main()
