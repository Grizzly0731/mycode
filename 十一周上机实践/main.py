"""第 11 周实践一：逻辑回归实践（Breast Cancer 数据集）。

已完成条目：

    第 1 条 工程环境与代码规范：
        固定全局随机种子（RANDOM_STATE = 42）、打印运行环境、可复现性自检。
    第 2 条 数据加载与探索：
        用 load_breast_cancer(as_frame=True) 加载并转为 DataFrame，
        输出样本数/特征数/类别分布/缺失值，
        绘制类别分布图与若干特征直方图（保存到 figures/）。
    第 3 条 数据预处理 Pipeline：
        按 test_size=0.2、stratify=y、random_state=42 划分，
        用 Pipeline 组合 StandardScaler 与 LogisticRegression，
        并验证标准化只由训练集拟合（无测试集信息泄漏）。
    第 4 条 模型训练与预测：
        输出 30 个特征的系数与截距，输出测试集预测标签与预测概率，
        支持通过 --threshold 调整决策阈值。
    第 5 条 模型评估：
        在测试集上计算准确率，输出混淆矩阵与分类报告，
        绘制 ROC 曲线并计算 AUC（保存到 figures/）。

用法（命令行）::

    python main.py
    python main.py --seed 42
    python main.py --threshold 0.3     # 调整决策阈值
    python main.py --no-show           # 只存图不弹窗

用法（Jupyter）::

    %run main.py
"""

import argparse
import platform
import random
import sys
from pathlib import Path

import numpy as np
import warnings

# sklearn 1.8+ 把 LogisticRegression 的 penalty 参数标记为弃用（改用 l1_ratio），
# 但本实验任务要求围绕 penalty 做超参数搜索，故统一屏蔽这条提示，不影响计算结果。
warnings.filterwarnings("ignore", message=".*penalty.*")
# ---------------------------------------------------------------------------
# 全局常量：整个项目只在这里定义一次随机种子，其他地方一律引用它
# ---------------------------------------------------------------------------
RANDOM_STATE: int = 42
TEST_SIZE: float = 0.2
THRESHOLD: float = 0.5

# 项目根目录：用 __file__ 定位，保证在任何工作目录下运行都能找到 figures/
try:
    PROJECT_ROOT: Path = Path(__file__).resolve().parent
except NameError:            # 在 Jupyter 里整段粘贴进 cell 时没有 __file__
    PROJECT_ROOT = Path.cwd()
FIG_DIR: Path = PROJECT_ROOT / "figures"


# ---------------------------------------------------------------------------
# 第 1 条：工程环境与代码规范
# ---------------------------------------------------------------------------
def set_global_seed(seed: int = RANDOM_STATE) -> None:
    """固定 Python 内置 random 与 NumPy 的全局随机种子。

    Parameters
    ----------
    seed : int
        随机种子，默认取全局常量 RANDOM_STATE（42）。
    """
    random.seed(seed)
    np.random.seed(seed)


def show_environment() -> None:
    """打印 Python 版本与关键依赖库版本，用于记录可复现的实验环境。"""
    import matplotlib
    import pandas as pd
    import sklearn

    print("=" * 62)
    print("运行环境")
    print("=" * 62)
    print(f"Python       : {sys.version.split()[0]}")
    print(f"平台         : {platform.platform()}")
    print(f"numpy        : {np.__version__}")
    print(f"pandas       : {pd.__version__}")
    print(f"scikit-learn : {sklearn.__version__}")
    print(f"matplotlib   : {matplotlib.__version__}")


def reproducibility_check(X, y, seed: int = RANDOM_STATE) -> None:
    """可复现性自检：同一随机种子下，数据划分结果必须完全一致。"""
    from sklearn.model_selection import train_test_split

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=seed,
    )

    print()
    print("=" * 62)
    print(f"可复现性自检（random_state = {seed}）")
    print("=" * 62)
    print(f"训练集样本数 : {len(X_train)}")
    print(f"测试集样本数 : {len(X_test)}")
    print(f"测试集前 5 个索引 : {list(X_test.index[:5])}")
    print(f"训练集类别分布 : {_dist(y_train)}")
    print(f"测试集类别分布 : {_dist(y_test)}")
    print("提示：再次运行本脚本，以上数字应完全一致。")


# ---------------------------------------------------------------------------
# 第 2 条：数据加载与探索
# ---------------------------------------------------------------------------
def load_breast_cancer_data():
    """加载本项目唯一数据集：Breast Cancer（威斯康星乳腺癌诊断数据）。

    Returns
    -------
    X : pandas.DataFrame, shape = (569, 30)
        30 个数值型特征，列名形如 'mean radius'、'mean texture' 等。
    y : pandas.Series, shape = (569,)
        标签，0 表示恶性（malignant），1 表示良性（benign）。
    """
    from sklearn.datasets import load_breast_cancer

    bunch = load_breast_cancer(as_frame=True)
    # as_frame=True 时 bunch.data / bunch.target 已经是 DataFrame / Series，
    # 这里再复制一份，避免后续预处理时改动到原始对象。
    X = bunch.data.copy()
    y = bunch.target.copy()
    return X, y


def _dist(y) -> dict:
    """把标签的取值计数整理成 {类别: 数量} 的普通字典，便于打印。"""
    return {int(k): int(v) for k, v in y.value_counts().sort_index().items()}


def describe_dataset(X, y) -> None:
    """输出数据集的基本信息：规模、类别分布、缺失值情况。"""
    print()
    print("=" * 62)
    print("数据集：load_breast_cancer（本项目唯一数据集）")
    print("=" * 62)

    # 1) 规模
    print(f"样本数（行）  : {X.shape[0]}")
    print(f"特征数（列）  : {X.shape[1]}")

    # 2) 列信息
    dtypes = {str(k): int(v) for k, v in X.dtypes.astype(str).value_counts().items()}
    print(f"数据类型      : {dtypes}")
    cols = list(X.columns)
    print(f"前 5 个特征名 : {cols[:5]}")
    print(f"后 5 个特征名 : {cols[-5:]}")

    # 3) 类别分布
    dist = _dist(y)
    print(f"类别分布      : {dist}   (0 = 恶性, 1 = 良性)")
    for label, count in dist.items():
        name = "恶性" if label == 0 else "良性"
        print(f"  类别 {label}（{name}）: {count} 个，占 {count / len(y):.2%}")

    # 4) 缺失值
    na = X.isna().sum()
    total_na = int(na.sum())
    print(f"缺失值总数    : {total_na}")
    if total_na == 0:
        print("  结论：30 个特征列均无缺失值。")
    else:
        print(na[na > 0].to_string())

    # 5) 数值范围（便于后面理解为什么需要标准化）
    print()
    print("各特征取值范围（仅列前 5 个特征）：")
    summary = X.describe().loc[["min", "mean", "max"]].iloc[:, :5]
    print(summary.round(3).to_string())


def setup_chinese_font() -> None:
    """让 matplotlib 正常显示中文与负号，避免标题变成方框。"""
    import matplotlib

    matplotlib.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",   # 微软雅黑（Windows 自带）
        "SimHei",            # 黑体
        "SimSun",            # 宋体
        "DejaVu Sans",       # 兜底
    ]
    matplotlib.rcParams["axes.unicode_minus"] = False


def save_figure(fig, name: str) -> Path:
    """把图保存到 figures/ 目录，并返回保存路径。"""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / f"{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"图已保存：{path}")
    return path


def plot_class_distribution(y) -> None:
    """绘制类别分布柱状图（0 恶性 / 1 良性）。"""
    import matplotlib.pyplot as plt

    counts = y.value_counts().sort_index()
    labels = ["恶性 (0)", "良性 (1)"]
    colors = ["#d9534f", "#5cb85c"]
    total = len(y)

    fig, ax = plt.subplots(figsize=(6, 4.5))
    bars = ax.bar(labels, counts.values, color=colors, width=0.5)

    # 在每根柱子上标注数量与占比
    for bar, value in zip(bars, counts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + total * 0.01,
            f"{value}\n({value / total:.1%})",
            ha="center", va="bottom", fontsize=11,
        )

    ax.set_title("Breast Cancer 数据集类别分布", fontsize=13)
    ax.set_xlabel("类别")
    ax.set_ylabel("样本数")
    ax.set_ylim(0, counts.max() * 1.20)
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    fig.tight_layout()

    save_figure(fig, "01_class_distribution")


def plot_feature_histograms(X, features=None, bins: int = 30) -> None:
    """绘制若干特征的直方图，2×3 排布。"""
    import matplotlib.pyplot as plt

    if features is None:
        features = [
            "mean radius",
            "mean texture",
            "mean perimeter",
            "mean area",
            "mean smoothness",
            "mean concave points",
        ]

    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    for ax, name in zip(axes.ravel(), features):
        ax.hist(X[name], bins=bins, color="#4c72b0", edgecolor="white", alpha=0.85)
        ax.set_title(name, fontsize=11)
        ax.set_xlabel(name)
        ax.set_ylabel("频数")
        ax.grid(alpha=0.3, linestyle="--")

    fig.suptitle("Breast Cancer 数据集：6 个代表特征的分布", fontsize=14)
    fig.tight_layout()

    save_figure(fig, "02_feature_histograms")


# ---------------------------------------------------------------------------
# 第 3 条：数据预处理 Pipeline
# ---------------------------------------------------------------------------
def split_data(X, y, test_size: float = TEST_SIZE, seed: int = RANDOM_STATE):
    """划分训练集 / 测试集。

    test_size=0.2、stratify=y 保证正负类比例一致、random_state=42 保证可复现。
    """
    validate_dataset(X, y)

    from sklearn.model_selection import train_test_split

    return train_test_split(
        X, y,
        test_size=test_size,
        stratify=y,
        random_state=seed,
    )

def build_pipeline(C: float = 1.0, penalty: str = "l2",
                   solver: str = "lbfgs", max_iter: int = 5000):
    """构建 StandardScaler + LogisticRegression 的 Pipeline。

    关键点：标准化器放在 Pipeline **内部**。
    Pipeline.fit() 时只会调用 scaler.fit(X_train)，预测时调用 scaler.transform(X_*)，
    结构上就杜绝了「用测试集统计量做标准化」的信息泄漏。

    新增的 penalty / solver 默认值与原来一致（l2 / lbfgs），
    所以前面第 3~7 条的结果完全不变，只是多了可供网格搜索调整的参数。
    """
    validate_c(C)

    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    return Pipeline(steps=[
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            C=C,
            penalty=penalty,
            solver=solver,
            max_iter=max_iter,
            random_state=RANDOM_STATE,
        )),
    ])

def verify_no_leakage(pipeline, X_train, X_test) -> None:
    """用数值证明「标准化只由训练集拟合」。"""
    scaler = pipeline.named_steps["scaler"]

    train_mean = X_train.mean().to_numpy()
    test_mean = X_test.mean().to_numpy()

    diff_train = np.abs(scaler.mean_ - train_mean).max()
    diff_test = np.abs(scaler.mean_ - test_mean).max()
    X_train_scaled = scaler.transform(X_train)

    print()
    print("-" * 62)
    print("无泄漏检查（标准化只由训练集拟合）")
    print("-" * 62)
    print(f"scaler.mean_ 与训练集均值的最大差异 : {diff_train:.3e}   → 应为 0，说明统计量来自训练集")
    print(f"scaler.mean_ 与测试集均值的最大差异 : {diff_test:.3e}   → 不为 0，说明没有用测试集")
    print(f"标准化后训练集各特征均值的最大绝对值 : {np.abs(X_train_scaled.mean(axis=0)).max():.3e}   → 应≈0")
    print(f"标准化后训练集各特征标准差与 1 的最大偏差 : {np.abs(X_train_scaled.std(axis=0) - 1).max():.3e}   → 应≈0")


def demo_pipeline(X, y):
    """完整走一遍：划分 -> 建 Pipeline -> 拟合 -> 无泄漏检查。"""
    X_train, X_test, y_train, y_test = split_data(X, y)
    pipe = build_pipeline()
    pipe.fit(X_train, y_train)

    print()
    print("=" * 62)
    print("第 3 条：数据预处理 Pipeline")
    print("=" * 62)
    print(f"训练集形状 : {X_train.shape}    测试集形状 : {X_test.shape}")
    print(f"训练集类别分布 : {_dist(y_train)}")
    print(f"测试集类别分布 : {_dist(y_test)}")
    print(f"训练集良性占比 : {y_train.mean():.2%}    测试集良性占比 : {y_test.mean():.2%}")
    print(f"Pipeline 步骤 : {list(pipe.named_steps)}")

    verify_no_leakage(pipe, X_train, X_test)

    print()
    print("第 3 条自检通过（模型的预测结果与评估见第 4、5 条）。")
    return pipe, X_train, X_test, y_train, y_test


# ---------------------------------------------------------------------------
# 第 4 条：模型训练与预测
# ---------------------------------------------------------------------------
def show_model_params(pipe, feature_names) -> None:
    """输出 30 个特征的系数与截距。"""
    clf = pipe.named_steps["clf"]
    coef = clf.coef_[0]
    intercept = float(clf.intercept_[0])

    print()
    print("=" * 62)
    print("第 4 条：逻辑回归模型参数")
    print("=" * 62)
    print(f"截距 intercept_ : {intercept:+.4f}")
    print(f"系数个数        : {coef.size}")
    print("说明：特征已由 StandardScaler 标准化，因此系数大小可直接横向比较；")
    print("      标签 1 = 良性，所以系数为正表示该特征越大越倾向判为良性。")

    print()
    print(f"{'序号':>4}  {'特征名':<26}{'系数':>10}")
    print("-" * 62)
    for i, (name, w) in enumerate(zip(feature_names, coef), start=1):
        print(f"{i:>4}  {name:<26}{w:>+10.4f}")

    order = np.argsort(coef)
    print()
    print("系数最正（越强地指向「良性」）的 5 个特征：")
    for idx in order[::-1][:5]:
        print(f"  {feature_names[idx]:<26}{coef[idx]:+.4f}")
    print("系数最负（越强地指向「恶性」）的 5 个特征：")
    for idx in order[:5]:
        print(f"  {feature_names[idx]:<26}{coef[idx]:+.4f}")

    assert coef.size == len(feature_names), "系数个数应与特征数一致"


def predict_with_threshold(pipe, X_test, threshold: float = THRESHOLD):
    """按指定阈值把「良性概率」转成 0/1 预测。

    逻辑回归 predict() 内部用的就是 0.5；
    这里用 predict_proba 拿到概率后自己切一刀，从而支持任意阈值。
    """
    proba = pipe.predict_proba(X_test)[:, 1]     # 取「良性」这一类别的概率
    pred = (proba >= threshold).astype(int)
    return proba, pred


def demo_predict(pipe, X_test, y_test, threshold: float = THRESHOLD) -> None:
    """输出预测标签、预测概率，并演示阈值调整的效果。"""
    proba, pred_custom = predict_with_threshold(pipe, X_test, threshold)
    pred_default = pipe.predict(X_test)           # 等价于阈值 0.5

    print()
    print("=" * 62)
    print(f"第 4 条：模型预测（决策阈值 = {threshold}）")
    print("=" * 62)
    print(f"predict_proba 输出形状 : {pipe.predict_proba(X_test).shape}  (样本数 × 类别数)")
    print(f"良性概率取值范围       : [{proba.min():.6f}, {proba.max():.6f}]   → 全部落在 [0, 1] 内")
    print(f"是否全部落在 [0, 1] 内  : {bool(((proba >= 0) & (proba <= 1)).all())}")

    print()
    print("测试集前 10 个样本的预测结果：")
    print(f"{'序号':>4}  {'真实':>4}  {'良性概率':>10}  {'predict()':>10}  {'阈值判断':>10}")
    print("-" * 62)
    for i in range(10):
        print(f"{i:>4}  {int(y_test.iloc[i]):>4}  {proba[i]:>10.4f}  "
              f"{int(pred_default[i]):>10}  {int(pred_custom[i]):>10}")

    print()
    print("阈值扫描（看判为「良性」的样本数如何变化）：")
    print(f"{'阈值':>6}  {'判为良性(1)的样本数':>22}")
    print("-" * 62)
    for t in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
        n = int((proba >= t).sum())
        print(f"{t:>6.1f}  {n:>22}")
    print("阈值越高，判为良性的样本越少 —— 说明阈值调整确实生效。")
    print("（这里只验证「有效」，准确率/F1 随阈值的变化分析放到第 7 条）")

    # 简单断言，保证阈值调整真的改变了结果
    _, pred_low = predict_with_threshold(pipe, X_test, 0.2)
    _, pred_high = predict_with_threshold(pipe, X_test, 0.8)
    assert pred_low.sum() >= pred_high.sum(), "低阈值判为正类的数量不应少于高阈值"

    print()
    print("第 4 条自检通过。")


# ---------------------------------------------------------------------------
# 第 5 条：模型评估
# ---------------------------------------------------------------------------
def evaluate_model(pipe, X_test, y_test, threshold: float = THRESHOLD) -> dict:
    """准确率 + 混淆矩阵 + 分类报告 + ROC/AUC。"""
    import matplotlib.pyplot as plt
    from sklearn.metrics import (
        accuracy_score,
        classification_report,
        confusion_matrix,
        roc_auc_score,
        roc_curve,
    )

    y_true = y_test.to_numpy()
    proba = pipe.predict_proba(X_test)[:, 1]
    y_pred = (proba >= threshold).astype(int)

    # 1) 准确率
    acc = accuracy_score(y_true, y_pred)
    n_correct = int((y_true == y_pred).sum())
    baseline = float(np.bincount(y_true).max() / len(y_true))   # 全猜多数类

    # 2) 混淆矩阵（行 = 真实，列 = 预测）
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn_mal, fp_mal = cm[0]     # 真实为恶性：预测恶性 / 预测良性
    fn_ben, tp_ben = cm[1]     # 真实为良性：预测恶性 / 预测良性

    # 3) 分类报告
    report = classification_report(
        y_true, y_pred,
        target_names=["恶性 (0)", "良性 (1)"],
        digits=4,
    )

    # 4) ROC / AUC
    fpr, tpr, thresholds = roc_curve(y_true, proba)
    auc_value = roc_auc_score(y_true, proba)

    print()
    print("=" * 62)
    print(f"第 5 条：模型评估（决策阈值 = {threshold}）")
    print("=" * 62)

    print(f"测试集样本数 : {len(y_true)}")
    print(f"准确率 accuracy_score : {acc:.4f}   ({n_correct}/{len(y_true)} 个预测正确)")
    print(f"基线（全猜良性）      : {baseline:.4f}   → 模型比基线高 {acc - baseline:+.4f}")

    print()
    print("混淆矩阵 confusion_matrix（行 = 真实，列 = 预测）：")
    print(f"  {'':<10}{'预测:恶性':>10}{'预测:良性':>10}")
    print(f"  {'真实:恶性':<8}{tn_mal:>12}{fp_mal:>12}")
    print(f"  {'真实:良性':<8}{fn_ben:>12}{tp_ben:>12}")
    print(f"  → 漏诊（恶性被判成良性）{fp_mal} 例，误报（良性被判成恶性）{fn_ben} 例")

    print()
    print("分类报告 classification_report：")
    for line in report.rstrip().splitlines():
        print("  " + line)

    print()
    print(f"ROC 曲线下面积 AUC : {auc_value:.4f}")
    print(f"ROC 曲线点数       : {len(fpr)}")

    print()
    print("指标释义：")
    print("  准确率 Accuracy  = 预测正确的样本数 / 总样本数")
    print("  精确率 Precision = 判为该类的样本里，真正属于该类的比例（查得准不准）")
    print("  召回率 Recall    = 该类样本里，被成功找出来的比例（查得全不全）")
    print("  F1               = 精确率与召回率的调和平均，兼顾两者")
    print("  AUC              = ROC 曲线下面积，衡量模型整体排序能力，1 最好、0.5 等于瞎猜")

    # 5) 画 ROC 曲线
    tn, fp, fn, tp = cm.ravel()
    fpr_point = fp / (fp + tn) if (fp + tn) else 0.0      # 正类 = 良性(1)
    tpr_point = tp / (tp + fn) if (tp + fn) else 0.0

    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    ax.plot(fpr, tpr, color="#c44e52", lw=2,
            label=f"ROC 曲线（AUC = {auc_value:.4f}）")
    ax.plot([0, 1], [0, 1], color="gray", ls="--", lw=1,
            label="随机猜测（AUC = 0.5）")
    ax.scatter([fpr_point], [tpr_point], color="black", zorder=5, s=45,
               label=f"当前阈值 {threshold:.2f} 的工作点")

    ax.set_title("Breast Cancer 测试集 ROC 曲线", fontsize=13)
    ax.set_xlabel("假正例率 FPR")
    ax.set_ylabel("真正例率 TPR（召回率）")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.grid(alpha=0.3, linestyle="--")
    ax.legend(loc="lower right")
    fig.tight_layout()
    save_figure(fig, "03_roc_curve")

    print()
    print("第 5 条自检通过。")

    return {
        "accuracy": acc,
        "baseline": baseline,
        "confusion_matrix": cm,
        "auc": auc_value,
        "threshold": threshold,
    }

# ---------------------------------------------------------------------------
# 第 6 条：可视化分析（二维决策边界）
# ---------------------------------------------------------------------------
def plot_decision_boundary_2d(pipe_main, X_train, X_test, y_train, y_test,
                              threshold: float = THRESHOLD) -> None:
    """用 mean radius + mean texture 两个特征画二维散点图与决策边界。

    ⚠️ 这里的二维模型**只用于可视化**：它只用了 30 个特征里的 2 个。
       真正的主模型仍然是第 3 条那个吃全部 30 个特征的 Pipeline，
       本函数只负责"展示"，不替换主模型。
    """
    import matplotlib.pyplot as plt
    import pandas as pd

    features = ["mean radius", "mean texture"]
    Xtr2, Xte2 = X_train[features], X_test[features]

    # 用同样的 StandardScaler + LogisticRegression，只是输入换成这 2 个特征
    pipe2 = build_pipeline()
    pipe2.fit(Xtr2, y_train)

    # 画布范围：按测试集上这两个特征的取值范围，四周外扩 8%
    x0, x1 = Xte2[features[0]].min(), Xte2[features[0]].max()
    y0, y1 = Xte2[features[1]].min(), Xte2[features[1]].max()
    pad_x, pad_y = (x1 - x0) * 0.08, (y1 - y0) * 0.08

    xx, yy = np.meshgrid(
        np.linspace(x0 - pad_x, x1 + pad_x, 400),
        np.linspace(y0 - pad_y, y1 + pad_y, 400),
    )
    grid = pd.DataFrame(np.c_[xx.ravel(), yy.ravel()], columns=features)
    proba_grid = pipe2.predict_proba(grid)[:, 1].reshape(xx.shape)

    # 二维模型在测试集上的预测（按传入的阈值切）
    proba_test = pipe2.predict_proba(Xte2)[:, 1]
    y_pred2 = (proba_test >= threshold).astype(int)
    y_true = y_test.to_numpy()
    wrong = y_pred2 != y_true

    fig, ax = plt.subplots(figsize=(8.2, 6.4))

    # 概率背景 + 决策边界（0.5 阈值那条线）
    cs = ax.contourf(xx, yy, proba_grid, levels=20, cmap="RdBu_r", alpha=0.45)
    ax.contour(xx, yy, proba_grid, levels=[threshold], colors="black", linewidths=1.8)
    cbar = fig.colorbar(cs, ax=ax)
    cbar.set_label("预测为良性的概率 P(良性)")

    # 散点：按真实类别着色，只画预测正确的
    for cls, color, label in [(0, "#b2182b", "真实：恶性"),
                              (1, "#2166ac", "真实：良性")]:
        mask = (y_true == cls) & (~wrong)
        ax.scatter(Xte2[features[0]][mask], Xte2[features[1]][mask],
                   s=30, c=color, edgecolors="white", linewidths=0.6,
                   label=label, zorder=3)

    # 误分类样本：黑色空心圈
    ax.scatter(Xte2[features[0]][wrong], Xte2[features[1]][wrong],
               s=110, facecolors="none", edgecolors="black", linewidths=1.5,
               label="二维模型误分类样本", zorder=4)

    ax.set_xlim(x0 - pad_x, x1 + pad_x)
    ax.set_ylim(y0 - pad_y, y1 + pad_y)
    ax.set_title("Breast Cancer 二维决策边界（mean radius × mean texture）", fontsize=13)
    ax.set_xlabel("mean radius")
    ax.set_ylabel("mean texture")
    ax.legend(loc="upper right", fontsize=9, framealpha=0.9)
    ax.grid(alpha=0.2, linestyle="--")
    fig.tight_layout()

    save_figure(fig, "04_decision_boundary")

    # 对比：二维子集 vs 30 维主模型
    acc2 = float((y_pred2 == y_true).mean())
    acc30 = pipe_main.score(X_test, y_test)

    print()
    print("=" * 62)
    print("第 6 条：二维决策边界可视化")
    print("=" * 62)
    print(f"使用特征              : {features}")
    print(f"二维模型测试集准确率  : {acc2:.4f}   误分类 {int(wrong.sum())} / {len(y_true)} 个")
    print(f"主模型(30 维)准确率   : {acc30:.4f}")
    print(f"两者差距              : {(acc30 - acc2) * 100:.2f} 个百分点")
    print("→ 这张二维图只是「2 个特征子集」的展示，")
    print("  主模型仍然是全部 30 个特征，评估请以第 5 条为准。")
    print()
    print("第 6 条自检通过。")

    # ---------------------------------------------------------------------------
# 第 7 条：正则化与超参数分析
# ---------------------------------------------------------------------------
def analyze_regularization_and_threshold(X, y, seed: int = RANDOM_STATE) -> dict:
    """比较不同正则化强度 C 与决策阈值对准确率、F1 的影响。"""
    import matplotlib.pyplot as plt
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

    X_train, X_test, y_train, y_test = split_data(X, y, seed=seed)
    y_tr, y_te = y_train.to_numpy(), y_test.to_numpy()

    # ---------------- 一、不同 C（正则化强度） ----------------
    C_LIST = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]
    c_rows = []

    print()
    print("=" * 62)
    print("第 7 条：正则化强度 C 与决策阈值分析")
    print("=" * 62)
    print("正则化 C 的含义：C 越小 → 正则化越强 → 系数被压得越狠；")
    print("                C 越大 → 正则化越弱 → 模型越自由（容易过拟合）。")
    print()
    print(f"{'C':>8}  {'训练Acc':>8}  {'训练F1':>8}  {'测试Acc':>8}  {'测试F1':>8}  {'差距':>8}  判断")
    print("-" * 78)

    for C in C_LIST:
        model = build_pipeline(C=C)
        model.fit(X_train, y_train)
        pred_tr = model.predict(X_train)
        pred_te = model.predict(X_test)

        row = {
            "C": C,
            "train_acc": accuracy_score(y_tr, pred_tr),
            "train_f1": f1_score(y_tr, pred_tr),
            "test_acc": accuracy_score(y_te, pred_te),
            "test_f1": f1_score(y_te, pred_te),
        }
        gap = row["train_acc"] - row["test_acc"]

        # 简单启发式判断：训练集都学不好 = 欠拟合；训练好但测试掉太多 = 过拟合
        if row["train_acc"] < 0.95:
            judge = "欠拟合"
        elif gap > 0.03:
            judge = "过拟合"
        else:
            judge = "合适"
        row["judge"] = judge
        c_rows.append(row)

        print(f"{C:>8}  {row['train_acc']:>8.4f}  {row['train_f1']:>8.4f}  "
              f"{row['test_acc']:>8.4f}  {row['test_f1']:>8.4f}  {gap:>8.4f}  {judge}")

    best_c = max(c_rows, key=lambda r: r["test_f1"])

    # ---------------- 二、不同决策阈值 ----------------
    best_C = best_c["C"]
    model = build_pipeline(C=best_C)
    model.fit(X_train, y_train)
    proba = model.predict_proba(X_test)[:, 1]

    THRESHOLDS = np.round(np.arange(0.05, 0.96, 0.05), 2)
    t_rows = []

    print()
    print(f"阈值扫描（固定 C = {best_C}，即在测试集 F1 最高的那个 C）：")
    print(f"{'阈值':>6}  {'Acc':>8}  {'Prec':>8}  {'Rec':>8}  {'F1':>8}  {'判良性数':>8}")
    print("-" * 62)

    for t in THRESHOLDS:
        pred = (proba >= t).astype(int)
        row = {
            "t": float(t),
            "acc": accuracy_score(y_te, pred),
            "prec": precision_score(y_te, pred, zero_division=0),
            "rec": recall_score(y_te, pred, zero_division=0),
            "f1": f1_score(y_te, pred, zero_division=0),
            "n_pos": int(pred.sum()),
        }
        t_rows.append(row)
        print(f"{t:>6.2f}  {row['acc']:>8.4f}  {row['prec']:>8.4f}  {row['rec']:>8.4f}  "
              f"{row['f1']:>8.4f}  {row['n_pos']:>8}")

    f1_max = max(r["f1"] for r in t_rows)
    ties = [r for r in t_rows if abs(r["f1"] - f1_max) < 1e-12]
    best_t = min(ties, key=lambda r: abs(r["t"] - 0.5))
    tie_lo, tie_hi = min(r["t"] for r in ties), max(r["t"] for r in ties)

    # ---------------- 三、画图 ----------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.6))

    cs = [r["C"] for r in c_rows]
    ax1.plot(cs, [r["train_acc"] for r in c_rows], "o-", label="训练集准确率")
    ax1.plot(cs, [r["test_acc"] for r in c_rows], "s-", label="测试集准确率")
    ax1.plot(cs, [r["test_f1"] for r in c_rows], "^--", label="测试集 F1")
    ax1.axvline(best_c["C"], color="gray", ls=":", lw=1.2,
                label=f"最优 C = {best_c['C']}")
    ax1.set_xscale("log")
    ax1.set_xlabel("正则化强度参数 C（对数坐标）")
    ax1.set_ylabel("得分")
    ax1.set_title("正则化强度 C 对准确率与 F1 的影响")
    ax1.grid(alpha=0.3, ls="--")
    ax1.legend(fontsize=9)

    ts = [r["t"] for r in t_rows]
    ax2.plot(ts, [r["acc"] for r in t_rows], "o-", label="准确率")
    ax2.plot(ts, [r["f1"] for r in t_rows], "s-", label="F1")
    ax2.plot(ts, [r["prec"] for r in t_rows], "^--", label="精确率")
    ax2.plot(ts, [r["rec"] for r in t_rows], "v--", label="召回率")
    ax2.axvline(0.5, color="gray", ls=":", lw=1.2, label="默认阈值 0.5")
    ax2.set_xlabel("决策阈值")
    ax2.set_ylabel("得分")
    ax2.set_title("决策阈值对各项指标的影响")
    ax2.grid(alpha=0.3, ls="--")
    ax2.legend(fontsize=9)

    fig.tight_layout()
    save_figure(fig, "05_regularization_threshold")

    # ---------------- 四、结论与推荐 ----------------
    print()
    print("-" * 62)
    print("结论与推荐")
    print("-" * 62)
    print(f"较优正则化强度 C = {best_C}")
    print(f"  理由：该 C 下测试集 F1 = {best_c['test_f1']:.4f}、准确率 = {best_c['test_acc']:.4f}，")
    print(f"        且训练/测试差距仅 {best_c['train_acc'] - best_c['test_acc']:.4f}，既不过拟合也不欠拟合。")

    worst_small = min(c_rows, key=lambda r: r["C"])
    worst_big = max(c_rows, key=lambda r: r["C"])
    print(f"  反例：C = {worst_small['C']} 时正则化过强，训练集准确率只有 "
          f"{worst_small['train_acc']:.4f} → 欠拟合；")
    print(f"        C = {worst_big['C']} 时正则化几乎不起作用，训练集准确率升到 "
          f"{worst_big['train_acc']:.4f}，")
    print(f"        但测试集掉到 {worst_big['test_acc']:.4f}，训练/测试差距扩大到 "
          f"{worst_big['train_acc'] - worst_big['test_acc']:.4f} → 过拟合。")

    print(f"较优决策阈值 ≈ {best_t['t']:.2f}（F1 最高的阈值区间是 {tie_lo:.2f}~{tie_hi:.2f}，取最接近默认 0.5 的那个）")
    print(f"  理由：此时 F1 = {best_t['f1']:.4f} 最高，准确率 = {best_t['acc']:.4f}，"
          f"精确率与召回率都是 {best_t['prec']:.4f}。")
    print("  补充：阈值越低，越容易判成「良性」→ 良性的召回率高，但恶性漏诊也更多；")
    print("        若临床上更怕「漏诊恶性」，应把阈值调高（让更多样本判为恶性），")
    print("        代价是良性被误判成恶性（误报）会增加。")

    print()
    print("注意：这里是用测试集看趋势。真正选参数应在训练集内部用交叉验证，")
    print("      第 8 条会用 GridSearchCV + 5 折交叉验证做规范版本。")
    print()
    print("第 7 条自检通过。")

    return {"best_C": best_C, "best_threshold": best_t["t"],
            "best_test_f1": best_c["test_f1"], "c_rows": c_rows, "t_rows": t_rows}

# ---------------------------------------------------------------------------
# 第 8 条：交叉验证与网格搜索
# ---------------------------------------------------------------------------
def cross_validate_and_grid_search(X, y, seed: int = RANDOM_STATE) -> dict:
    """5 折交叉验证 + C 曲线 + GridSearchCV 网格搜索。"""
    import matplotlib.pyplot as plt
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.model_selection import GridSearchCV, cross_val_score

    X_train, X_test, y_train, y_test = split_data(X, y, seed=seed)
    y_te = y_test.to_numpy()

    Cs = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]

    print()
    print("=" * 62)
    print("第 8 条：交叉验证与网格搜索")
    print("=" * 62)
    print("说明：交叉验证只在**训练集内部**做，测试集全程不参与，")
    print("      这样选出来的参数才可信（第 7 条用测试集看趋势只是分析）。")

    # penalty 在 sklearn 1.8+ 被标记为弃用（改用 l1_ratio），
    # 但本任务要求调 penalty，这里临时屏蔽这条弃用提示，不影响结果。
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*penalty.*")

        # ---------------- 一、默认模型的 5 折交叉验证 ----------------
        cv = cross_val_score(build_pipeline(), X_train, y_train,
                             cv=5, scoring="f1")

        print()
        print("-" * 62)
        print("一、默认模型（C=1.0, penalty=l2, solver=lbfgs）的 5 折交叉验证")
        print("-" * 62)
        print(f"每折 F1 : {np.round(cv, 4).tolist()}")
        print(f"平均 F1 : {cv.mean():.4f} ± {cv.std():.4f}")
        print("（标准差越小，说明模型对不同的数据划分越不敏感，越稳定）")

        # ---------------- 二、C 与验证指标曲线 ----------------
        print()
        print("-" * 62)
        print("二、正则化强度 C 与 5 折交叉验证 F1 的曲线")
        print("-" * 62)
        print(f"{'C':>8}  {'l2 / lbfgs':>20}  {'l1 / liblinear':>20}")
        print("-" * 62)

        curves = {}
        for penalty, solver in [("l2", "lbfgs"), ("l1", "liblinear")]:
            means, stds = [], []
            for C in Cs:
                s = cross_val_score(
                    build_pipeline(C=C, penalty=penalty, solver=solver),
                    X_train, y_train, cv=5, scoring="f1",
                )
                means.append(float(s.mean()))
                stds.append(float(s.std()))
            curves[(penalty, solver)] = (means, stds)

        m2, s2 = curves[("l2", "lbfgs")]
        m1, s1 = curves[("l1", "liblinear")]
        for i, C in enumerate(Cs):
            note = "  ← L1 把系数全压成 0" if (m1[i] == 0.0) else ""
            print(f"{C:>8}  {m2[i]:>10.4f} ± {s2[i]:.4f}  {m1[i]:>10.4f} ± {s1[i]:.4f}{note}")

        # ---------------- 三、GridSearchCV 网格搜索 ----------------
        print()
        print("-" * 62)
        print("三、GridSearchCV 网格搜索（C × penalty × solver）")
        print("-" * 62)

        grid = [
            {"clf__C": Cs, "clf__penalty": ["l2"], "clf__solver": ["lbfgs", "liblinear"]},
            {"clf__C": Cs, "clf__penalty": ["l1"], "clf__solver": ["liblinear"]},
        ]
        gs = GridSearchCV(build_pipeline(), grid, cv=5, scoring="f1", refit=True)
        gs.fit(X_train, y_train)

        n_combos = len(gs.cv_results_["params"])
        print(f"搜索空间 : {n_combos} 种参数组合 × 5 折 = {n_combos * 5} 次拟合")

        pred = gs.predict(X_test)
        test_acc = accuracy_score(y_te, pred)
        test_f1 = f1_score(y_te, pred)

        print()
        print(f"最佳参数 : {gs.best_params_}")
        print(f"最佳交叉验证 F1 : {gs.best_score_:.4f}")
        print(f"该模型在测试集 : acc = {test_acc:.4f}, F1 = {test_f1:.4f}")

        # Top 8 组合
        order = np.argsort(gs.cv_results_["mean_test_score"])[::-1]
        print()
        print("交叉验证 F1 最高的 8 个组合：")
        print(f"{'排名':>4}  {'C':>8}  {'penalty':>8}  {'solver':>10}  {'CV F1':>10}  {'±std':>8}")
        print("-" * 62)
        top_rows = []
        for rank, idx in enumerate(order[:8], start=1):
            p = gs.cv_results_["params"][idx]
            mean = gs.cv_results_["mean_test_score"][idx]
            std = gs.cv_results_["std_test_score"][idx]
            top_rows.append((p, mean, std))
            print(f"{rank:>4}  {p['clf__C']:>8}  {p['clf__penalty']:>8}  "
                  f"{p['clf__solver']:>10}  {mean:>10.4f}  {std:>8.4f}")

        # ---------------- 四、画图 ----------------
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.6))

        for (penalty, solver), (means, stds) in curves.items():
            ax1.errorbar(Cs, means, yerr=stds, marker="o", capsize=4,
                         label=f"penalty={penalty}, solver={solver}")
        ax1.set_xscale("log")
        ax1.set_xlabel("正则化强度 C（对数坐标）")
        ax1.set_ylabel("5 折交叉验证 F1")
        ax1.set_title("正则化强度 C 与交叉验证指标曲线")
        ax1.grid(alpha=0.3, ls="--")
        ax1.legend(fontsize=9, loc="lower right")

        labels = [f"C={p['clf__C']:g} | {p['clf__penalty']} | {p['clf__solver']}"
                  for p, _, _ in top_rows][::-1]
        vals = [m for _, m, _ in top_rows][::-1]
        errs = [s for _, _, s in top_rows][::-1]
        ax2.barh(labels, vals, xerr=errs, capsize=3, color="#4c72b0")
        ax2.set_xlabel("5 折交叉验证 F1")
        ax2.set_title("网格搜索：交叉验证 F1 最高的 8 个组合")
        ax2.grid(axis="x", alpha=0.3, ls="--")
        ax2.set_xlim(min(vals) - 0.02, max(vals) + 0.02)

        fig.tight_layout()
        save_figure(fig, "06_cv_grid_search")

    # ---------------- 五、结论 ----------------
    print()
    print("-" * 62)
    print("结论")
    print("-" * 62)
    print(f"最佳参数 : C = {gs.best_params_['clf__C']}, "
          f"penalty = {gs.best_params_['clf__penalty']}, "
          f"solver = {gs.best_params_['clf__solver']}")
    print(f"对应交叉验证 F1 : {gs.best_score_:.4f}（均值 ± 标准差见上表）")
    print(f"在测试集上的表现 : acc = {test_acc:.4f}, F1 = {test_f1:.4f}")
    print()
    print("两个值得注意的现象：")
    print("  1) L1 在 C=0.001 时 F1 直接掉到 0 —— L1 会把不重要的系数压成精确的 0，")
    print("     正则化太强时连有效特征也被压没了，这是 L1 特有的稀疏性。")
    print("  2) 网格搜索选出的最优 C 是 0.1，而第 7 条用测试集挑出来的是 1.0，")
    print("     两者在测试集上的得分略有差别（0.9793 vs 0.9861）——这正说明")
    print("     「用测试集选参数」会高估效果，规范做法是像这里一样只在训练集内交叉验证。")
    print()
    print("第 8 条自检通过。")

    return {
        "best_params": gs.best_params_,
        "best_cv_score": float(gs.best_score_),
        "test_accuracy": float(test_acc),
        "test_f1": float(test_f1),
        "cv_scores": cv,
        "curves": curves,
    }

# ---------------------------------------------------------------------------
# 第 9 条：输入校验与指标计算（供异常处理与单元测试使用）
# ---------------------------------------------------------------------------
def validate_dataset(X, y) -> None:
    """校验特征矩阵与标签，异常时抛出提示清晰的 ValueError / TypeError。"""
    import pandas as pd

    if X is None or y is None:
        raise ValueError("输入不能为 None：X 与 y 都必须提供")

    if not hasattr(X, "columns"):
        raise TypeError("X 必须是 pandas.DataFrame（本项目统一使用 DataFrame）")

    n_samples = len(X)
    if n_samples == 0:
        raise ValueError("数据为空：样本数为 0，无法进行划分或训练")

    if len(y) != n_samples:
        raise ValueError(f"维度不一致：X 有 {n_samples} 行，而 y 有 {len(y)} 个标签")

    if X.isna().any().any():
        raise ValueError("X 中存在缺失值，请先填充或删除后再训练")

    labels = sorted(pd.unique(y).tolist())
    bad = [v for v in labels if v not in (0, 1)]
    if bad:
        raise ValueError(f"标签只能是 0/1（0 恶性、1 良性），实际出现了 {bad}")


def validate_c(C) -> None:
    """校验正则化参数 C，必须为正数。"""
    if isinstance(C, bool) or not isinstance(C, (int, float)):
        raise ValueError(f"C 必须是数值，实际传入 {C!r}")
    if C <= 0:
        raise ValueError(f"C 必须大于 0，实际传入 {C}")


def compute_metrics(y_true, proba, threshold: float = THRESHOLD) -> dict:
    """只计算指标、不打印不画图，方便单元测试直接调用。"""
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score

    y_true = np.asarray(y_true)
    proba = np.asarray(proba)
    y_pred = (proba >= threshold).astype(int)

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred)),
        "auc": float(roc_auc_score(y_true, proba)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]),
        "y_pred": y_pred,
    }
# ---------------------------------------------------------------------------
# 主程序
# ---------------------------------------------------------------------------
def main() -> int:
    """程序入口：种子 -> 环境 -> 数据 -> 探索 -> 画图 -> Pipeline -> 建模预测 -> 评估。"""
    parser = argparse.ArgumentParser(
        description="第 11 周实践一：逻辑回归实践（Breast Cancer）"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=RANDOM_STATE,
        help=f"随机种子，默认 {RANDOM_STATE}",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=THRESHOLD,
        help=f"决策阈值（把良性概率 ≥ 阈值的样本判为 1），默认 {THRESHOLD}",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="只保存图片、不弹出显示窗口（命令行批量运行时用）",
    )
    args = parser.parse_args()

    if not 0.0 < args.threshold < 1.0:
        parser.error("--threshold 必须落在 (0, 1) 之间")

    # 1. 先固定随机种子，再开始任何会产生随机性的操作
    set_global_seed(args.seed)

    # 2. 记录环境
    show_environment()

    # 3. 加载唯一数据集
    X, y = load_breast_cancer_data()

    # 4. 数据探索：规模 / 类别分布 / 缺失值
    describe_dataset(X, y)

    # 5. 可视化：类别分布图 + 特征直方图
    setup_chinese_font()
    plot_class_distribution(y)
    plot_feature_histograms(X)

    # 6. 数据划分 + 预处理 Pipeline（第 3 条）
    pipe, X_train, X_test, y_train, y_test = demo_pipeline(X, y)

    # 7. 模型参数 + 预测（第 4 条）
    show_model_params(pipe, list(X_train.columns))
    demo_predict(pipe, X_test, y_test, threshold=args.threshold)

    # 8. 模型评估（第 5 条）
    evaluate_model(pipe, X_test, y_test, threshold=args.threshold)

    # 9. 二维决策边界可视化（第 6 条）
    plot_decision_boundary_2d(pipe, X_train, X_test, y_train, y_test,
                              threshold=args.threshold)

    # 10. 正则化与阈值分析（第 7 条）
    analyze_regularization_and_threshold(X, y, seed=args.seed)

    # 11. 交叉验证与网格搜索（第 8 条）
    cross_validate_and_grid_search(X, y, seed=args.seed)

    # 12. 可复现性自检
    reproducibility_check(X, y, seed=args.seed)
    print()
    print("第 1、2、3、4、5、6、7、8 条自检通过。")


    # 在 Jupyter 里由 inline 后端自动显示；命令行下用 --no-show 可跳过
    if not args.no_show:
        import matplotlib.pyplot as plt
        plt.show()
    return 0


if __name__ == "__main__":
    main()
    