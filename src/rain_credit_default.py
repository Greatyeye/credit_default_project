import os
import pandas as pd
from sklearn.model_selection import train_test_split

# 1. 读数据
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(CURRENT_DIR)
DATA_PATH = os.path.join(BASE_DIR, "data", "default_of_credit_card_clients.xls")

print("DATA_PATH:", DATA_PATH)
print("文件是否存在:", os.path.exists(DATA_PATH))

df_raw = pd.read_excel(DATA_PATH, header=1)

print("原始数据前 5 行：")
print(df_raw.head())

print("\n原始列名：")
print(df_raw.columns.tolist())

print("\n数据规模：")
print(df_raw.shape)

# 2. 先把列名变得“好用一点”
#    - 去掉首尾空格
#    - 全部小写
#    - 空格和点替换成下划线
df = df_raw.copy()
df.columns = (
    df.columns
    .str.strip()
    .str.lower()
    .str.replace(' ', '_')
    .str.replace('.', '_')
)

print("\n重命名后的列名：")
print(df.columns.tolist())

# 现在目标列名就变成了：default_payment_next_month
TARGET_COL = 'default_payment_next_month'

print("\n目标列分布：")
print(df[TARGET_COL].value_counts())
print(df[TARGET_COL].value_counts(normalize=True))

# 3. 划分特征和标签
if 'id' in df.columns:
    X = df.drop(columns=['id', TARGET_COL])
else:
    X = df.drop(columns=[TARGET_COL])

y = df[TARGET_COL]

# 4. 划分 train / val / test
X_trainval, X_test, y_trainval, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_trainval, y_trainval,
    test_size=0.25,
    random_state=42,
    stratify=y_trainval
)

print("\nTrain shape:", X_train.shape)
print("Val shape:", X_val.shape)
print("Test shape:", X_test.shape)



from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score

# 基础 pipeline
pipe_lr = Pipeline([
    ("scaler", StandardScaler()),  # 标准化所有数值特征
    ("clf", LogisticRegression(
        max_iter=1000,
        solver="liblinear"  # 适合中小型数据
    ))
])

# 训练
pipe_lr.fit(X_train, y_train)

# 在验证集上预测
y_val_pred = pipe_lr.predict(X_val)
y_val_proba = pipe_lr.predict_proba(X_val)[:, 1]  # 正类概率

print("=== Baseline 逻辑回归（未处理不平衡） ===")
print(classification_report(y_val, y_val_pred, digits=4))
print("Val ROC-AUC:", roc_auc_score(y_val, y_val_proba))


from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score

# 基础 pipeline
pipe_lr = Pipeline([
    ("scaler", StandardScaler()),  # 标准化所有数值特征
    ("clf", LogisticRegression(
        max_iter=1000,
        solver="liblinear"  # 适合中小型数据
    ))
])

# 训练
pipe_lr.fit(X_train, y_train)

# 在验证集上预测
y_val_pred = pipe_lr.predict(X_val)
y_val_proba = pipe_lr.predict_proba(X_val)[:, 1]  # 正类概率

print("=== Baseline 逻辑回归（未处理不平衡） ===")
print(classification_report(y_val, y_val_pred, digits=4))
print("Val ROC-AUC:", roc_auc_score(y_val, y_val_proba))


from sklearn.metrics import confusion_matrix

cm = confusion_matrix(y_val, y_val_pred)
print("\n混淆矩阵（row: true, col: pred）：")
print(cm)

tn, fp, fn, tp = cm.ravel()
print(f"TN={tn}, FP={fp}, FN={fn}, TP={tp}")



from sklearn.metrics import precision_recall_fscore_support

precision_1, recall_1, f1_1, _ = precision_recall_fscore_support(
    y_val, y_val_pred, average='binary'
)

print(f"\n正类(违约=1) precision={precision_1:.4f}, recall={recall_1:.4f}, f1={f1_1:.4f}")



val_df = X_val.copy()
val_df["y_true"] = y_val.values
val_df["y_pred"] = y_val_pred
val_df["y_proba"] = y_val_proba

print(val_df.head())


def group_positive_recall(df_group, positive_col="y_true", pred_col="y_pred"):
    # 在该组内，违约样本中被成功预测为违约的比例
    true_pos = ((df_group[positive_col] == 1) & (df_group[pred_col] == 1)).sum()
    pos = (df_group[positive_col] == 1).sum()
    if pos == 0:
        return 0.0
    return true_pos / pos

if "SEX" in val_df.columns:
    group_col = "SEX"
    recall_by_sex = val_df.groupby(group_col).apply(group_positive_recall)
    print("\n按 SEX 分组的违约 recall：")
    print(recall_by_sex)
else:
    print("数据中没有 SEX 列，你可以换别的列分组")



pipe_lr_balanced = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(
        max_iter=1000,
        solver="liblinear",
        class_weight="balanced"  # 关键改动
    ))
])

pipe_lr_balanced.fit(X_train, y_train)

y_val_pred_bal = pipe_lr_balanced.predict(X_val)
y_val_proba_bal = pipe_lr_balanced.predict_proba(X_val)[:, 1]

print("\n=== 逻辑回归 + class_weight=balanced ===")
print(classification_report(y_val, y_val_pred_bal, digits=4))
print("Val ROC-AUC:", roc_auc_score(y_val, y_val_proba_bal))

# 分组再看一次
val_df_bal = X_val.copy()
val_df_bal["y_true"] = y_val.values
val_df_bal["y_pred"] = y_val_pred_bal
val_df_bal["y_proba"] = y_val_proba_bal

if "SEX" in val_df_bal.columns:
    recall_by_sex_bal = val_df_bal.groupby("SEX").apply(group_positive_recall)
    print("\n[balanced] 按 SEX 分组的违约 recall：")
    print(recall_by_sex_bal)



import numpy as np

from sklearn.metrics import precision_recall_fscore_support

thresholds = np.linspace(0.1, 0.9, 17)
print("\n=== 阈值扫描（基于 balanced LR） ===")
best_f1 = -1
best_t = None

for t in thresholds:
    y_t = (y_val_proba_bal >= t).astype(int)
    p, r, f1, _ = precision_recall_fscore_support(
        y_val, y_t, average='binary', zero_division=0
    )
    print(f"th={t:.2f}  precision={p:.3f}  recall={r:.3f}  f1={f1:.3f}")
    if f1 > best_f1:
        best_f1 = f1
        best_t = t

print(f"\n最佳 F1 对应阈值: th={best_t:.2f}, F1={best_f1:.3f}")

# =========================
# 8. 使用 GradientBoostingClassifier 代替 XGBoost
# =========================

from sklearn.ensemble import GradientBoostingClassifier
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    precision_recall_fscore_support,
    confusion_matrix,
)
import numpy as np

print("\n=== 使用 GradientBoostingClassifier 代替 XGBoost ===")

# 8.1 计算样本权重，让模型更关注少数类（违约=1）
train_sample_weight = compute_sample_weight(
    class_weight="balanced",
    y=y_train
)

# 8.2 训练一个初始 GBDT 模型（树模型）
gb_clf = GradientBoostingClassifier(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=3,
    subsample=0.8,
)

gb_clf.fit(X_train, y_train, sample_weight=train_sample_weight)

y_val_proba_gb = gb_clf.predict_proba(X_val)[:, 1]
y_val_pred_gb = (y_val_proba_gb >= 0.5).astype(int)

print("\n=== GradientBoosting 初始模型（阈值=0.5） ===")
print(classification_report(y_val, y_val_pred_gb, digits=4))
print("Val ROC-AUC:", roc_auc_score(y_val, y_val_proba_gb))

# 8.3 像在 LR 里一样，对 GBDT 做阈值扫描
thresholds = np.linspace(0.10, 0.90, 17)
print("\n=== 阈值扫描（基于 GradientBoosting） ===")
best_f1_gb = -1
best_t_gb = None

for t in thresholds:
    y_t = (y_val_proba_gb >= t).astype(int)
    p, r, f1, _ = precision_recall_fscore_support(
        y_val, y_t, average="binary", zero_division=0
    )
    print(f"th={t:.2f}  precision={p:.3f}  recall={r:.3f}  f1={f1:.3f}")

    if f1 > best_f1_gb:
        best_f1_gb = f1
        best_t_gb = t

print(f"\n[GB] 最佳 F1 对应阈值: th={best_t_gb:.2f}, F1={best_f1_gb:.3f}")

# 8.4 用 train + val 一起重新训练最终模型，在 test 集上评估
trainval_sample_weight = compute_sample_weight(
    class_weight="balanced",
    y=y_trainval
)

final_gb = GradientBoostingClassifier(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=3,
    subsample=0.8,
)

final_gb.fit(X_trainval, y_trainval, sample_weight=trainval_sample_weight)

y_test_proba = final_gb.predict_proba(X_test)[:, 1]
y_test_pred = (y_test_proba >= best_t_gb).astype(int)

print("\n=== [GB 最终模型] 测试集表现 ===")
print(classification_report(y_test, y_test_pred, digits=4))
print("Test ROC-AUC:", roc_auc_score(y_test, y_test_proba))

cm_test = confusion_matrix(y_test, y_test_pred)
tn, fp, fn, tp = cm_test.ravel()
print("混淆矩阵（row: true, col: pred）：")
print(cm_test)
print(f"TN={tn}, FP={fp}, FN={fn}, TP={tp}")

# 8.4 用 train + val 一起重新训练最终模型，在 test 集上评估

from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix

# 用 train+val 重新计算样本权重
trainval_sample_weight = compute_sample_weight(
    class_weight="balanced",
    y=y_trainval
)

final_gb = GradientBoostingClassifier(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=3,
    subsample=0.8,
)

final_gb.fit(X_trainval, y_trainval, sample_weight=trainval_sample_weight)

# 在测试集上评估
y_test_proba = final_gb.predict_proba(X_test)[:, 1]
y_test_pred = (y_test_proba >= best_t_gb).astype(int)

print("\n=== [GB 最终模型] 测试集表现 ===")
print(classification_report(y_test, y_test_pred, digits=4))
print("Test ROC-AUC:", roc_auc_score(y_test, y_test_proba))

cm_test = confusion_matrix(y_test, y_test_pred)
tn, fp, fn, tp = cm_test.ravel()
print("混淆矩阵（row: true, col: pred）：")
print(cm_test)
print(f"TN={tn}, FP={fp}, FN={fn}, TP={tp}")


# =========================
# 12. 导出测试集预测结果到 CSV
# =========================

# 构造一个包含：原始特征 + 真实标签 + 预测标签 + 概率 的 DataFrame
test_pred_df = X_test.copy()  # 这里 X_test 本身就是带有原始特征列的 DataFrame
test_pred_df["y_true"] = y_test.values      # 真实违约标记（0/1）
test_pred_df["y_pred"] = y_test_pred        # 根据阈值 best_t_gb 得到的预测标签
test_pred_df["y_proba"] = y_test_proba      # 模型给出的违约概率（越大越可能违约）

# 保存路径：项目根目录下的 output/test_pred.csv
output_dir = os.path.join(BASE_DIR, "output")
os.makedirs(output_dir, exist_ok=True)  # 如果没有 output 目录就创建

output_path = os.path.join(output_dir, "test_pred.csv")
test_pred_df.to_csv(output_path, index=False, encoding="utf-8-sig")

print(f"\n已将测试集预测结果保存到: {output_path}")



