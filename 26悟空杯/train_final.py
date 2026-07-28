"""
train.py - QGRU 训练脚本（合规版：留出验证集进行阈值搜索）
输出目录：E:\liangzi dati\统计\最终
"""
import os
os.environ['MPLBACKEND'] = 'Agg'
import numpy as np
import pandas as pd
import pickle
import math
import time
import itertools
import warnings
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

# ================== 中文字体配置 ==================
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
warnings.filterwarnings('ignore')

from pyvqnet import tensor, QTensor
from pyvqnet.tensor import kfloat32, kcomplex64
from pyvqnet.nn import Module, Parameter, ParameterDict
from pyvqnet.optim import Adam
from pyvqnet.qnn import vqc

# ================== 输出目录 ==================
OUTPUT_DIR = r"E:\liangzi dati\统计\最终"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ================== 手动实现经典函数 ==================
class ManualStandardScaler:
    def __init__(self):
        self.mean_ = None
        self.scale_ = None
    def fit(self, X):
        self.mean_ = np.mean(X, axis=0)
        self.scale_ = np.std(X, axis=0)
        self.scale_[self.scale_ == 0] = 1.0
        return self
    def transform(self, X):
        return (X - self.mean_) / self.scale_
    def fit_transform(self, X):
        self.fit(X)
        return self.transform(X)

def manual_mean_absolute_error(y_true, y_pred):
    return np.mean(np.abs(y_true - y_pred))

def manual_accuracy_score(y_true, y_pred):
    return np.mean(y_true == y_pred)

def manual_f1_score(y_true, y_pred, average='macro'):
    labels = np.unique(y_true)
    f1s = []
    for label in labels:
        tp = np.sum((y_true == label) & (y_pred == label))
        fp = np.sum((y_true != label) & (y_pred == label))
        fn = np.sum((y_true == label) & (y_pred != label))
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        f1s.append(f1)
    return np.mean(f1s) if average == 'macro' else None

def manual_classification_report(y_true, y_pred):
    labels = np.unique(y_true)
    report = "              precision    recall  f1-score   support\n\n"
    for label in sorted(labels):
        tp = np.sum((y_true == label) & (y_pred == label))
        fp = np.sum((y_true != label) & (y_pred == label))
        fn = np.sum((y_true == label) & (y_pred != label))
        support = np.sum(y_true == label)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        report += f"           {label}       {precision:.2f}      {recall:.2f}      {f1:.2f}        {support}\n"
    return report

def manual_compute_class_weight(class_weight, classes, y):
    if class_weight == 'balanced':
        weights = {}
        n = len(y)
        for c in classes:
            n_c = np.sum(y == c)
            weights[c] = n / (len(classes) * n_c) if n_c > 0 else 1.0
        return weights
    else:
        raise NotImplementedError

def manual_parameter_grid(param_dict):
    keys = list(param_dict.keys())
    values = list(param_dict.values())
    for combo in itertools.product(*values):
        yield dict(zip(keys, combo))

# ================== 配置 ==================
SEQ_LENGTH = 4
N_QUBITS_TOTAL = 4 + 3 * SEQ_LENGTH
EPOCHS = 80
BATCH_SIZE = 16
LR = 0.02
VALIDATION_SPLIT = 0.3     # 从训练集划分20%作为验证集
RANDOM_SEED = 42

TRAIN_PATH = r"E:\liangzi dati\统计\train_feature_strings_sorted.xlsx"
EVAL_PATH = r"E:\liangzi dati\统计\eval_feature_strings_sorted.xlsx"

# ================== 数据加载 ==================
def load_data(train_path, eval_path, seq_len):
    train_df = pd.read_excel(train_path)
    eval_df = pd.read_excel(eval_path)
    train_df['Feature_String'] = train_df['Feature_String'].astype(str)
    eval_df['Feature_String'] = eval_df['Feature_String'].astype(str)

    def compute_expected_stress(df):
        seq_len_actual = len(df['Feature_String'].iloc[0])
        expected_dict = {}
        for pos in range(seq_len_actual):
            mapping = {}
            for val in ['1','2','3','4','5']:
                subset = df[df['Feature_String'].str[pos] == val]
                if len(subset) > 0:
                    mapping[val] = subset['Recent_Stress'].mean()
            expected_dict[pos] = mapping
        return expected_dict

    expected_dict = compute_expected_stress(train_df)

    def apply_expected_mapping(df):
        df_new = df.copy()
        for pos in range(seq_len):
            df_new[f'pos_{pos}'] = df_new['Feature_String'].str[pos].map(expected_dict[pos])
        return df_new

    train_mapped = apply_expected_mapping(train_df)
    eval_mapped = apply_expected_mapping(eval_df)

    feature_cols = [f'pos_{i}' for i in range(seq_len)]
    X_train = train_mapped[feature_cols].values.astype(np.float32)
    y_train = train_df['Recent_Stress'].values.astype(np.float32)
    X_eval = eval_mapped[feature_cols].values.astype(np.float32)
    y_eval = eval_df['Recent_Stress'].values.astype(np.float32)

    scaler = ManualStandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_eval = scaler.transform(X_eval)
    max_abs = np.max(np.abs(X_train))
    X_train = X_train / max_abs
    X_eval = X_eval / max_abs

    X_train = X_train.reshape(-1, seq_len, 1)
    X_eval = X_eval.reshape(-1, seq_len, 1)

    return X_train, y_train, X_eval, y_eval, scaler, expected_dict

# ================== QGRU 量子线路 ==================
def pqc_circuit(qm, n_qubits, params, wires):
    for wire in wires:
        vqc.hadamard(qm, wires=wire)
    for i in range(n_qubits - 1):
        vqc.cnot(qm, wires=[wires[i], wires[i+1]])
    vqc.cnot(qm, wires=[wires[-1], wires[0]])
    if n_qubits == 2:
        vqc.cnot(qm, wires=[1, 0])
        vqc.cnot(qm, wires=[0, 1])
    else:
        for i in range(n_qubits):
            vqc.cnot(qm, wires=[wires[(i+2)%n_qubits], wires[i]])
    param_idx = 0
    for wire in wires:
        vqc.rx(qm, wires=wire, params=params[param_idx]); param_idx += 1
        vqc.rz(qm, wires=wire, params=params[param_idx]); param_idx += 1
        vqc.rx(qm, wires=wire, params=params[param_idx]); param_idx += 1

def gru_circuit(qm, qubits, encoder_param, pqc_params):
    vqc.ry(qm, wires=qubits[1], params=encoder_param)
    vqc.ry(qm, wires=qubits[3], params=encoder_param)
    vqc.ry(qm, wires=qubits[6], params=encoder_param)
    pqc_circuit(qm, 2, pqc_params['a'], [qubits[1], qubits[2]])
    pqc_circuit(qm, 2, pqc_params['b'], [qubits[3], qubits[4]])
    pqc_circuit(qm, 2, pqc_params['c'], [qubits[0], qubits[1]])
    pqc_circuit(qm, 2, pqc_params['d'], [qubits[4], qubits[5]])
    pqc_circuit(qm, 2, pqc_params['e'], [qubits[5], qubits[6]])
    pqc_circuit(qm, 2, pqc_params['f'], [qubits[2], qubits[5]])
    pqc_circuit(qm, 4, pqc_params['g'], [qubits[0], qubits[1], qubits[2], qubits[5]])

def get_apply_qubits(x_length):
    qubits = []
    aux_qubits = list(range(4, 4 + 3 * x_length))
    j = 0
    qubits.append([0, 4, 1, 5, 2, 3, 6])
    for i in range(x_length - 1):
        tem = [qubits[-1][0], aux_qubits[j+3], qubits[-1][1], aux_qubits[j+4],
               qubits[-1][2], qubits[-1][5], aux_qubits[j+5]]
        qubits.append(tem)
        j += 3
    return qubits

def qgrnn_circuit(qm, x, pqc_params):
    x_length = x.shape[1]
    qubit_sets = get_apply_qubits(x_length)
    for i in range(x_length):
        step_val = x[:, i, 0]
        gru_circuit(qm, qubit_sets[i], encoder_param=step_val, pqc_params=pqc_params)

class QGRUModel(vqc.QModule):
    def __init__(self, seq_len, total_qubits, name="QGRU"):
        super().__init__(name)
        self.seq_len = seq_len
        self.total_qubits = total_qubits
        self.qm = vqc.QMachine(total_qubits, dtype=kcomplex64)

        self.pqc_params = ParameterDict({
            'a': Parameter((6,), dtype=kfloat32),
            'b': Parameter((6,), dtype=kfloat32),
            'c': Parameter((6,), dtype=kfloat32),
            'd': Parameter((6,), dtype=kfloat32),
            'e': Parameter((6,), dtype=kfloat32),
            'f': Parameter((6,), dtype=kfloat32),
            'g': Parameter((12,), dtype=kfloat32),
        })
        for key in self.pqc_params:
            shape = self.pqc_params[key].shape
            self.pqc_params[key].init_from_tensor(
                tensor.randn(shape, dtype=kfloat32) * 0.1
            )

        self.w = Parameter((1,), dtype=kfloat32)
        self.w.init_from_tensor(tensor.ones((1,), dtype=kfloat32))
        self.measure = vqc.MeasureAll({"Z3": 1})

    def forward(self, x):
        if not isinstance(x, QTensor):
            x = QTensor(x, dtype=kfloat32)
        batch_size = x.shape[0]
        self.qm.reset_states(batch_size)
        qgrnn_circuit(self.qm, x, self.pqc_params)
        exp_val = self.measure(self.qm)
        return exp_val * self.w

# ================== 数据加载器 ==================
class DataLoader:
    def __init__(self, X, y, weights=None, batch_size=16, shuffle=True):
        self.X = X
        self.y = y.reshape(-1, 1)
        self.weights = weights.reshape(-1, 1) if weights is not None else None
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.num_samples = len(X)

    def __iter__(self):
        self.indices = np.arange(self.num_samples)
        if self.shuffle:
            np.random.shuffle(self.indices)
        self.current = 0
        return self

    def __next__(self):
        if self.current >= self.num_samples:
            raise StopIteration
        end_idx = min(self.current + self.batch_size, self.num_samples)
        if end_idx == self.current:
            raise StopIteration
        idx = self.indices[self.current:end_idx]
        self.current = end_idx
        if self.weights is not None:
            return self.X[idx], self.y[idx], self.weights[idx]
        else:
            return self.X[idx], self.y[idx]

def weighted_mse_loss(pred, target, weights_np):
    weights_t = QTensor(weights_np.reshape(-1, 1), dtype=kfloat32)
    diff = pred - target
    squared = diff * diff
    weighted_sq = squared * weights_t
    return tensor.mean(weighted_sq)

# ================== 可视化函数 ==================
def plot_loss_curve(loss_history, save_path):
    plt.figure(figsize=(10, 5))
    plt.plot(range(1, len(loss_history)+1), loss_history, 'b-', linewidth=1.5)
    plt.xlabel('训练轮次')
    plt.ylabel('训练损失')
    plt.title('训练损失曲线')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()

def plot_mae_curve(val_mae_list, eval_interval, save_path):
    epochs = [(i+1)*eval_interval for i in range(len(val_mae_list))]
    plt.figure(figsize=(10, 5))
    plt.plot(epochs, val_mae_list, 'r-o', markersize=4, linewidth=1.5)
    plt.xlabel('训练轮次')
    plt.ylabel('验证MAE')
    plt.title('验证MAE变化曲线')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()

def plot_prediction_distribution(y_true, y_pred_cont, save_path):
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.hist(y_true, bins=20, alpha=0.7, color='blue', edgecolor='black')
    plt.xlabel('压力等级')
    plt.ylabel('频数')
    plt.title('真实压力分布')
    plt.grid(True, alpha=0.3)
    plt.subplot(1, 2, 2)
    plt.hist(y_pred_cont, bins=20, alpha=0.7, color='green', edgecolor='black')
    plt.xlabel('预测连续值')
    plt.ylabel('频数')
    plt.title('预测连续值分布')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()

def plot_confusion_matrix_manual(y_true, y_pred_disc, classes, save_path, title="混淆矩阵"):
    n_classes = len(classes)
    cm = np.zeros((n_classes, n_classes), dtype=np.int32)
    for t, p in zip(y_true, y_pred_disc):
        cm[t-1, p-1] += 1
    plt.figure(figsize=(8, 6))
    im = plt.imshow(cm, interpolation='nearest', cmap='Blues')
    plt.colorbar(im, label='样本数')
    tick_marks = np.arange(n_classes)
    plt.xticks(tick_marks, classes)
    plt.yticks(tick_marks, classes)
    thresh = cm.max() / 2.
    for i in range(n_classes):
        for j in range(n_classes):
            plt.text(j, i, str(cm[i, j]), ha="center", color="white" if cm[i, j] > thresh else "black")
    plt.ylabel('真实标签')
    plt.xlabel('预测标签')
    plt.title(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()

def plot_class_recall(y_true, y_pred_disc, classes, save_path):
    recalls = []
    for c in classes:
        true_c = (y_true == c)
        pred_c = (y_pred_disc == c)
        recall = np.sum(true_c & pred_c) / np.sum(true_c) if np.sum(true_c) > 0 else 0
        recalls.append(recall)
    plt.figure(figsize=(8, 5))
    bars = plt.bar(classes, recalls, color='steelblue', edgecolor='black')
    plt.xlabel('压力等级')
    plt.ylabel('召回率')
    plt.title('各类别召回率')
    plt.ylim(0, 1.05)
    for bar, r in zip(bars, recalls):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02, f'{r:.2f}', ha='center', va='bottom')
    plt.grid(True, axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()

def plot_feature_heatmap(X_train_2d, y_train, feature_names, save_path):
    n_features = X_train_2d.shape[1]
    corrs = np.zeros(n_features)
    for i in range(n_features):
        corr = np.corrcoef(X_train_2d[:, i], y_train)[0, 1]
        corrs[i] = np.nan_to_num(corr, nan=0.0)
    plt.figure(figsize=(10, 2))
    plt.imshow(corrs.reshape(1, -1), cmap='RdBu', aspect='auto', norm=Normalize(vmin=-1, vmax=1))
    plt.colorbar(label='与压力的相关系数')
    plt.yticks([])
    plt.xticks(range(n_features), feature_names)
    plt.title('特征-压力相关性热力图')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()

def generate_prediction_table(y_true, y_pred_cont, y_pred_disc, save_path):
    df = pd.DataFrame({
        '真实压力': y_true,
        '预测连续值': y_pred_cont,
        '预测离散值': y_pred_disc
    })
    df.to_csv(save_path, index=False, encoding='utf-8-sig')

def print_metrics_table(train_metrics, val_metrics):
    print("\n" + "="*60)
    print("                    评估指标汇总表")
    print("="*60)
    print(f"{'指标':<20} {'训练集':<15} {'验证集':<15}")
    print("-"*60)
    for key in train_metrics.keys():
        print(f"{key:<20} {train_metrics[key]:<15.4f} {val_metrics[key]:<15.4f}")
    print("="*60)

# ================== 主训练流程 ==================
if __name__ == "__main__":
    print("加载数据...")
    X_train_full, y_train_full, X_eval, y_eval, scaler, expected_dict = load_data(TRAIN_PATH, EVAL_PATH, SEQ_LENGTH)

    # ================== 划分训练集与验证集 ==================
    np.random.seed(RANDOM_SEED)
    indices = np.random.permutation(len(X_train_full))
    split = int(len(X_train_full) * (1 - VALIDATION_SPLIT))
    train_idx, val_idx = indices[:split], indices[split:]

    X_train, y_train = X_train_full[train_idx], y_train_full[train_idx]
    X_val, y_val = X_train_full[val_idx], y_train_full[val_idx]

    print(f"训练子集: {X_train.shape}, 验证子集: {X_val.shape}, 测试集: {X_eval.shape}")

    classes = np.unique(y_train.astype(int))
    cw = manual_compute_class_weight('balanced', classes=classes, y=y_train.astype(int))
    sample_weights = np.array([cw[int(y)] for y in y_train.flatten()])

    train_loader = DataLoader(X_train, y_train, weights=sample_weights,
                              batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(X_val, y_val, weights=None,
                            batch_size=BATCH_SIZE, shuffle=False)

    model = QGRUModel(SEQ_LENGTH, N_QUBITS_TOTAL)
    optimizer = Adam(model.parameters(), lr=LR)

    print("开始训练...")
    start_time = time.time()
    loss_history = []
    val_mae_history = []

    for epoch in range(EPOCHS):
        total_loss = 0.0
        n_batches = 0
        for batch_x, batch_y, batch_w in train_loader:
            batch_x_t = QTensor(batch_x, dtype=kfloat32)
            batch_y_t = QTensor(batch_y, dtype=kfloat32)
            batch_w_np = batch_w.flatten()

            optimizer.zero_grad()
            pred = model(batch_x_t)
            loss = weighted_mse_loss(pred, batch_y_t, batch_w_np)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            n_batches += 1

        avg_loss = total_loss / n_batches if n_batches > 0 else 0.0
        loss_history.append(avg_loss)

        if (epoch + 1) % 10 == 0:
            model.eval()
            val_preds = []
            with tensor.no_grad():
                for batch_x, _ in val_loader:
                    batch_x_t = QTensor(batch_x, dtype=kfloat32)
                    pred = model(batch_x_t).numpy().flatten()
                    val_preds.extend(pred)
            val_preds = np.array(val_preds)
            val_mae = manual_mean_absolute_error(y_val, val_preds)
            val_mae_history.append(val_mae)
            model.train()
            print(f"Epoch {epoch+1:3d}/{EPOCHS} | Loss: {avg_loss:.4f} | Val MAE: {val_mae:.4f}")

    print(f"训练完成，耗时: {time.time()-start_time:.1f}s")

    # ================== 训练集与验证集预测 ==================
    model.eval()
    train_preds_cont = []
    with tensor.no_grad():
        for batch_x, _, _ in train_loader:
            batch_x_t = QTensor(batch_x, dtype=kfloat32)
            pred = model(batch_x_t).numpy().flatten()
            train_preds_cont.extend(pred)
    train_preds_cont = np.array(train_preds_cont)

    val_preds_cont = []
    with tensor.no_grad():
        for batch_x, _ in val_loader:
            batch_x_t = QTensor(batch_x, dtype=kfloat32)
            pred = model(batch_x_t).numpy().flatten()
            val_preds_cont.extend(pred)
    val_preds_cont = np.array(val_preds_cont)

    # ================== 在验证集上搜索最优阈值 ==================
    param_grid = {
        't12': np.linspace(1.2, 2.0, 5),
        't23': np.linspace(2.2, 3.0, 5),
        't34': np.linspace(3.2, 4.0, 5),
        't45': np.linspace(4.2, 4.8, 5),
    }
    best_score = -1.0
    best_thresh = None
    for params in manual_parameter_grid(param_grid):
        thresh = [params['t12'], params['t23'], params['t34'], params['t45']]
        preds_disc = np.digitize(val_preds_cont, bins=thresh) + 1
        preds_disc = np.clip(preds_disc, 1, 5)
        score = manual_f1_score(y_val.astype(int), preds_disc, average='macro')
        if score > best_score:
            best_score = score
            best_thresh = thresh

    print(f"验证集最优阈值: {best_thresh}, Macro F1: {best_score:.4f}")

    # 使用最优阈值离散化训练集和验证集
    train_preds_disc = np.digitize(train_preds_cont, bins=best_thresh) + 1
    train_preds_disc = np.clip(train_preds_disc, 1, 5)
    val_preds_disc = np.digitize(val_preds_cont, bins=best_thresh) + 1
    val_preds_disc = np.clip(val_preds_disc, 1, 5)

    train_metrics = {
        'MAE': manual_mean_absolute_error(y_train, train_preds_cont),
        '准确率': manual_accuracy_score(y_train.astype(int), train_preds_disc),
        '宏平均F1': manual_f1_score(y_train.astype(int), train_preds_disc, 'macro')
    }
    val_metrics = {
        'MAE': manual_mean_absolute_error(y_val, val_preds_cont),
        '准确率': manual_accuracy_score(y_val.astype(int), val_preds_disc),
        '宏平均F1': manual_f1_score(y_val.astype(int), val_preds_disc, 'macro')
    }

    print_metrics_table(train_metrics, val_metrics)
    print("\n验证集分类报告:")
    print(manual_classification_report(y_val.astype(int), val_preds_disc))

    # ================== 保存结果（文件名包含验证集MAE） ==================
    mae_str = f"{val_metrics['MAE']:.4f}".replace('.', '_')
    suffix = f"_mae{mae_str}_ep{EPOCHS}"

    plot_loss_curve(loss_history, os.path.join(OUTPUT_DIR, f"损失曲线{suffix}.png"))
    plot_mae_curve(val_mae_history, 10, os.path.join(OUTPUT_DIR, f"验证MAE曲线{suffix}.png"))
    plot_prediction_distribution(y_val, val_preds_cont, os.path.join(OUTPUT_DIR, f"预测分布对比{suffix}.png"))
    plot_confusion_matrix_manual(y_train.astype(int), train_preds_disc, [1,2,3,4,5],
                                 os.path.join(OUTPUT_DIR, f"训练集混淆矩阵{suffix}.png"), "训练集混淆矩阵")
    plot_confusion_matrix_manual(y_val.astype(int), val_preds_disc, [1,2,3,4,5],
                                 os.path.join(OUTPUT_DIR, f"验证集混淆矩阵{suffix}.png"), "验证集混淆矩阵")
    plot_class_recall(y_val.astype(int), val_preds_disc, [1,2,3,4,5],
                      os.path.join(OUTPUT_DIR, f"类别召回率{suffix}.png"))
    plot_feature_heatmap(X_train.reshape(-1, SEQ_LENGTH), y_train,
                         [f'位置{i}' for i in range(SEQ_LENGTH)],
                         os.path.join(OUTPUT_DIR, f"特征相关性热力图{suffix}.png"))
    generate_prediction_table(y_val, val_preds_cont, val_preds_disc,
                              os.path.join(OUTPUT_DIR, f"验证集预测对比表{suffix}.csv"))

    state_dict_np = {k: v.numpy() for k, v in model.state_dict().items()}
    model_filename = f"model_qgru{suffix}.pkl"
    with open(os.path.join(OUTPUT_DIR, model_filename), "wb") as f:
        pickle.dump({
            "model_state": state_dict_np,
            "scaler_mean": scaler.mean_,
            "scaler_scale": scaler.scale_,
            "best_thresh": best_thresh,
            "seq_len": SEQ_LENGTH,
            "total_qubits": N_QUBITS_TOTAL,
            "expected_dict": expected_dict,
        }, f)

    print(f"\n所有结果已保存至: {OUTPUT_DIR}")
    print(f"模型文件名: {model_filename}")