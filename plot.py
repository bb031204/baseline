import os
import pandas as pd
import matplotlib.pyplot as lit
import argparse
import matplotlib.pyplot as plt
# 设置根目录
root_dir = "./libcity/cache/"
classic_dir = "./test/"

# 设置命令行参数解析
parser = argparse.ArgumentParser(description="Plot experiment results")
parser.add_argument('--exp_id', nargs='+', help="List of deep learning experiment IDs (optional)")
parser.add_argument('--dataset', type=str, required=True, help="Dataset name")
parser.add_argument('--classic', type=bool, required=True, help="Set True to include traditional models, False to exclude")

args = parser.parse_args()

# 读取命令行参数
experiment_ids = args.exp_id
include_classic = args.classic  # 布尔类型
dataset = args.dataset

# 存放每个实验的结果
results = {}

# 读取深度学习模型的结果（如果提供了 exp_id）
if experiment_ids:
    for exp_id in experiment_ids:
        evaluate_path = os.path.join(root_dir, exp_id, "evaluate_cache")
        
        # 查找对应的数据集文件
        for file in os.listdir(evaluate_path):
            if file.endswith(".csv") and dataset in file:
                model_name = file.split("_")[6]  # 获取模型名称
                file_path = os.path.join(evaluate_path, file)
                df = pd.read_csv(file_path)
                results[(exp_id, model_name)] = df
            elif dataset not in file:
                print(f"Warning: Dataset mismatch in file {file} for experiment {exp_id}. Skipping this file.")
                continue

# 读取传统模型的结果
if include_classic:
    # 获取传统模型目录下所有符合 dataset 的文件
    for file in os.listdir(classic_dir):
        if file.endswith(".csv") and dataset in file:
            model_name = file.split("_")[0]  # 获取模型名称（如 "HA"）
            file_path = os.path.join(classic_dir, file)
            df = pd.read_csv(file_path)
            results[("traditional", model_name)] = df

# 确认是否成功读取所有实验结果
if not results:
    print("No results to plot. Please check your input parameters.")
    exit()

print(f"Loaded results for {len(results)} experiments.")

# 绘图比较 MAE、MAPE 和 RMSE 指标
metrics = ['MAE', 'MAPE', 'RMSE']

for metric in metrics:
    plt.figure()
    for (exp_id, model_name), df in results.items():
        if exp_id == "traditional":
            label = f"{model_name} (Classic)"
        else:
            label = f"{model_name} (Exp {exp_id})"
        plt.plot(df.index, df[metric], label=label)

    # 设置图表标题、标签和图例
    plt.title(f"Comparison of {metric} for Different Models on {dataset}")
    plt.xlabel("horizon")
    plt.ylabel(metric)
    plt.legend()
    
    # 保存图像
    plt.savefig(f'./figure/{dataset}_{metric}')
    plt.show()

    


