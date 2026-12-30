#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 11 周实践二：朴素贝叶斯（西瓜数据集 3.0）。

主模型只使用两个连续特征：
    - 密度
    - 含糖率

内容：
    1. 数据加载与探索
    2. 分层划分与 GaussianNB Pipeline
    3. 参数、预测概率与“测1”预测
    4. 测试集评估、留一法与 5 折交叉验证
    5. 先验与 var_smoothing 分析
    6. 可选：离散特征 CategoricalNB 与混合特征 GaussianNB 对比

运行：
    python main.py

随机种子：random_state = 42
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import (
    LeaveOneOut,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.naive_bayes import CategoricalNB, GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

RANDOM_STATE = 42
TEST_SIZE = 0.3
TARGET = "好瓜"
DISCRETE = ["色泽", "根蒂", "敲声", "纹理", "脐部", "触感"]
CONTINUOUS = ["密度", "含糖率"]
FEATURE_COLUMNS = DISCRETE + CONTINUOUS

# 周志华《机器学习》表 4.1，西瓜数据集 3.0（17 个样本）
# 顺序：色泽、根蒂、敲声、纹理、脐部、触感、密度、含糖率、好瓜
WATERMELON_ROWS: List[Tuple[str, ...]] = [
    ("青绿", "蜷缩", "浊响", "清晰", "凹陷", "硬滑", 0.697, 0.460, "是"),
    ("乌黑", "蜷缩", "沉闷", "清晰", "凹陷", "硬滑", 0.774, 0.376, "是"),
    ("乌黑", "蜷缩", "浊响", "清晰", "凹陷", "硬滑", 0.634, 0.264, "是"),
    ("青绿", "蜷缩", "沉闷", "清晰", "凹陷", "硬滑", 0.608, 0.318, "是"),
    ("浅白", "蜷缩", "浊响", "清晰", "凹陷", "硬滑", 0.556, 0.215, "是"),
    ("青绿", "稍蜷", "浊响", "清晰", "稍凹", "软粘", 0.403, 0.237, "是"),
    ("乌黑", "稍蜷", "浊响", "稍糊", "稍凹", "软粘", 0.481, 0.149, "是"),
    ("乌黑", "稍蜷", "浊响", "清晰", "稍凹", "硬滑", 0.437, 0.211, "是"),
    ("乌黑", "稍蜷", "沉闷", "稍糊", "稍凹", "硬滑", 0.666, 0.091, "否"),
    ("青绿", "硬挺", "清脆", "清晰", "平坦", "软粘", 0.243, 0.267, "否"),
    ("浅白", "硬挺", "清脆", "模糊", "平坦", "硬滑", 0.245, 0.057, "否"),
    ("浅白", "蜷缩", "浊响", "模糊", "平坦", "软粘", 0.343, 0.099, "否"),
    ("青绿", "稍蜷", "浊响", "稍糊", "凹陷", "硬滑", 0.639, 0.161, "否"),
    ("浅白", "稍蜷", "沉闷", "稍糊", "凹陷", "硬滑", 0.657, 0.198, "否"),
    ("乌黑", "稍蜷", "浊响", "清晰", "稍凹", "软粘", 0.360, 0.370, "否"),
    ("浅白", "蜷缩", "浊响", "模糊", "平坦", "硬滑", 0.593, 0.042, "否"),
    ("青绿", "蜷缩", "沉闷", "稍糊", "稍凹", "硬滑", 0.719, 0.103, "否"),
]

# 中文图表字体（Windows 下优先使用微软雅黑）
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def set_global_seed(seed: int = RANDOM_STATE) -> None:
    """固定 Python / NumPy 随机种子。"""
    random.seed(seed)
    np.random.seed(seed)


def load_watermelon_data() -> pd.DataFrame:
    """构建 17 行、8 个特征、1 个标签的西瓜数据集 3.0 DataFrame。"""
    df = pd.DataFrame(WATERMELON_ROWS, columns=FEATURE_COLUMNS + [TARGET])
    df = df.astype({TARGET: "object"})
    return df


def make_labels(df: pd.DataFrame) -> pd.Series:
    """好瓜 = 1，坏瓜 = 0。"""
    return df[TARGET].map({"否": 0, "是": 1}).astype(int)


def split_data(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """分层划分训练集与测试集。"""
    X = df[CONTINUOUS].copy()
    y = make_labels(df)
    return train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )


def build_model(
    priors: List[float] | None = None,
    var_smoothing: float = 1e-9,
) -> Pipeline:
    """构建仅包含 GaussianNB 的 Pipeline。"""
    return Pipeline(
        [
            (
                "nb",
                GaussianNB(
                    priors=priors,
                    var_smoothing=var_smoothing,
                ),
            )
        ]
    )


def plot_class_distribution(df: pd.DataFrame, outdir: Path) -> None:
    """绘制类别分布图。"""
    counts = df[TARGET].value_counts().reindex(["否", "是"]).fillna(0)
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    colors = ["#E76F51", "#2A9D8F"]
    bars = ax.bar(
        ["坏瓜", "好瓜"],
        counts.values,
        color=colors,
        width=0.55,
    )
    ax.set_title("西瓜数据集 3.0 类别分布", fontsize=14)
    ax.set_xlabel("类别", fontsize=12)
    ax.set_ylabel("样本数", fontsize=12)
    ax.set_ylim(0, 11)
    for bar, value in zip(bars, counts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.15,
            f"{int(value)}",
            ha="center",
            va="bottom",
            fontsize=12,
        )
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(outdir / "01_class_distribution.png", dpi=160)
    plt.close(fig)


def plot_scatter(df: pd.DataFrame, outdir: Path) -> None:
    """绘制“密度—含糖率”散点图。"""
    y = make_labels(df)
    fig, ax = plt.subplots(figsize=(6.8, 4.8))
    for label, name, color, marker in [
        (0, "坏瓜", "#E76F51", "o"),
        (1, "好瓜", "#2A9D8F", "^"),
    ]:
        mask = y == label
        ax.scatter(
            df.loc[mask, "密度"],
            df.loc[mask, "含糖率"],
            c=color,
            marker=marker,
            s=80,
            edgecolor="white",
            linewidth=1.0,
            label=name,
        )
    ax.set_title("西瓜数据集 3.0：密度—含糖率分布", fontsize=14)
    ax.set_xlabel("密度", fontsize=12)
    ax.set_ylabel("含糖率", fontsize=12)
    ax.legend(title="类别", frameon=True)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(outdir / "02_density_sugar_scatter.png", dpi=160)
    plt.close(fig)


def make_mesh(
    X: pd.DataFrame,
    step: float = 0.002,
) -> Tuple[np.ndarray, np.ndarray]:
    """为二维决策边界生成网格。"""
    x_min, x_max = X["密度"].min() - 0.03, X["密度"].max() + 0.03
    y_min, y_max = X["含糖率"].min() - 0.03, X["含糖率"].max() + 0.03
    xx, yy = np.meshgrid(
        np.arange(x_min, x_max, step),
        np.arange(y_min, y_max, step),
    )
    return xx, yy


def draw_probability_regions(
    ax: plt.Axes,
    model: Pipeline,
    xx: np.ndarray,
    yy: np.ndarray,
) -> None:
    """在坐标轴上绘制好瓜概率区域和 0.5 决策边界。"""
    grid = pd.DataFrame(
        np.c_[xx.ravel(), yy.ravel()],
        columns=CONTINUOUS,
    )
    proba = model.predict_proba(grid)[:, 1].reshape(xx.shape)
    ax.contourf(
        xx,
        yy,
        proba,
        levels=np.linspace(0.0, 1.0, 25),
        cmap="RdBu_r",
        alpha=0.28,
        vmin=0,
        vmax=1,
    )
    ax.contour(
        xx,
        yy,
        proba,
        levels=[0.5],
        colors=["#333333"],
        linewidths=1.6,
    )


def plot_decision_boundary(
    model: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    outdir: Path,
) -> None:
    """绘制训练样本、测试样本、决策边界和误分类标记。"""
    xx, yy = make_mesh(pd.concat([X_train, X_test], axis=0))
    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    draw_probability_regions(ax, model, xx, yy)

    # 训练样本
    for label, name, color, marker in [
        (0, "训练-坏瓜", "#C44536", "o"),
        (1, "训练-好瓜", "#1B7F79", "^"),
    ]:
        mask = y_train == label
        ax.scatter(
            X_train.loc[mask, "密度"],
            X_train.loc[mask, "含糖率"],
            c=color,
            marker=marker,
            s=80,
            edgecolor="white",
            linewidth=1.0,
            label=name,
            zorder=4,
        )

    # 测试样本
    pred = model.predict(X_test)
    for idx in X_test.index:
        true_label = int(y_test.loc[idx])
        pred_label = int(pred[list(X_test.index).index(idx)])
        true_color = "#C44536" if true_label == 0 else "#1B7F79"
        ax.scatter(
            X_test.loc[idx, "密度"],
            X_test.loc[idx, "含糖率"],
            marker="s",
            s=95,
            facecolor=true_color,
            edgecolor="black",
            linewidth=1.2,
            zorder=5,
        )
        status = f"{idx + 1}:{ '好' if true_label else '坏'}→{'好' if pred_label else '坏'}"
        ax.annotate(
            status,
            (X_test.loc[idx, "密度"], X_test.loc[idx, "含糖率"]),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=7.5,
            color="#222222",
            zorder=6,
        )
        if pred_label != true_label:
            ax.scatter(
                X_test.loc[idx, "密度"],
                X_test.loc[idx, "含糖率"],
                marker="X",
                s=190,
                facecolor="none",
                edgecolor="black",
                linewidth=1.8,
                zorder=7,
            )

    handles = [
        Line2D([0], [0], marker="o", color="w", label="训练-坏瓜", markerfacecolor="#C44536", markersize=9),
        Line2D([0], [0], marker="^", color="w", label="训练-好瓜", markerfacecolor="#1B7F79", markersize=9),
        Line2D([0], [0], marker="s", color="w", label="测试样本（真值着色）", markerfacecolor="gray", markeredgecolor="black", markersize=9),
        Line2D([0], [0], marker="X", color="w", label="误分类", markerfacecolor="none", markeredgecolor="black", markersize=12),
        Line2D([0], [0], color="#333333", lw=1.6, label="P(好瓜)=0.5"),
    ]
    ax.legend(handles=handles, loc="best", fontsize=8, frameon=True)
    ax.set_title("GaussianNB 决策边界（密度—含糖率）", fontsize=14)
    ax.set_xlabel("密度", fontsize=12)
    ax.set_ylabel("含糖率", fontsize=12)
    ax.grid(alpha=0.18)
    fig.tight_layout()
    fig.savefig(outdir / "03_decision_boundary.png", dpi=160)
    plt.close(fig)


def evaluate_model(
    model: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> Dict[str, object]:
    """计算测试集指标。"""
    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)
    return {
        "pred": pred,
        "proba": proba,
        "accuracy": accuracy_score(y_test, pred),
        "confusion": confusion_matrix(y_test, pred),
        "report": classification_report(
            y_test,
            pred,
            target_names=["坏瓜", "好瓜"],
            digits=3,
            zero_division=0,
        ),
    }


def plot_prior_and_smoothing(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    outdir: Path,
) -> Tuple[Pipeline, Pipeline]:
    """比较先验设置，并绘制平滑参数对概率估计的影响。"""
    default = build_model().fit(X_train, y_train)
    balanced = build_model(priors=[0.5, 0.5]).fit(X_train, y_train)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0))

    # 左图：先验对比
    x = np.arange(2)
    width = 0.32
    axes[0].bar(
        x - width / 2,
        default.named_steps["nb"].class_prior_,
        width,
        label="默认经验先验",
        color="#457B9D",
    )
    axes[0].bar(
        x + width / 2,
        balanced.named_steps["nb"].class_prior_,
        width,
        label="priors=[0.5,0.5]",
        color="#E9C46A",
    )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(["坏瓜 (0)", "好瓜 (1)"])
    axes[0].set_ylim(0, 0.7)
    axes[0].set_title("类先验对比", fontsize=12)
    axes[0].set_ylabel("先验概率", fontsize=11)
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.25)

    # 右图：var_smoothing 对“测1”预测概率的影响
    smoothings = [1e-12, 1e-9, 1e-6, 1e-3, 1e-1]
    p_good = []
    for smoothing in smoothings:
        m = build_model(var_smoothing=smoothing).fit(X_train, y_train)
        test_one = pd.DataFrame([[0.697, 0.460]], columns=CONTINUOUS)
        p_good.append(float(m.predict_proba(test_one)[0, 1]))
    axes[1].plot(smoothings, p_good, marker="o", color="#2A9D8F")
    axes[1].set_xscale("log")
    axes[1].set_ylim(0.9, 1.0)
    axes[1].set_title("var_smoothing 与 P(测1=好瓜)", fontsize=12)
    axes[1].set_xlabel("var_smoothing（对数轴）", fontsize=11)
    axes[1].set_ylabel("预测概率", fontsize=11)
    axes[1].grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(outdir / "04_prior_and_smoothing.png", dpi=160)
    plt.close(fig)
    return default, balanced


def plot_var_smoothing_boundaries(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    outdir: Path,
) -> None:
    """绘制四个 var_smoothing 取值下的决策边界。"""
    smoothings = [1e-12, 1e-9, 1e-3, 1e-1]
    xx, yy = make_mesh(pd.concat([X_train], axis=0))
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 8.5))
    for ax, smoothing in zip(axes.ravel(), smoothings):
        model = build_model(var_smoothing=smoothing).fit(X_train, y_train)
        draw_probability_regions(ax, model, xx, yy)
        for label, color, marker in [(0, "#C44536", "o"), (1, "#1B7F79", "^")]:
            mask = y_train == label
            ax.scatter(
                X_train.loc[mask, "密度"],
                X_train.loc[mask, "含糖率"],
                c=color,
                marker=marker,
                s=42,
                edgecolor="white",
                linewidth=0.7,
                zorder=3,
            )
        ax.set_title(f"var_smoothing = {smoothing:g}", fontsize=11)
        ax.set_xlabel("密度", fontsize=10)
        ax.set_ylabel("含糖率", fontsize=10)
        ax.grid(alpha=0.15)
    fig.suptitle("不同 var_smoothing 下的决策边界", fontsize=14)
    fig.tight_layout()
    fig.savefig(outdir / "05_var_smoothing_boundaries.png", dpi=160)
    plt.close(fig)


def cv_analysis(
    X: pd.DataFrame,
    y: pd.Series,
    outdir: Path,
) -> Dict[str, object]:
    """LOOCV、5 折交叉验证与 var_smoothing 曲线。"""
    loo = cross_val_score(
        build_model(),
        X,
        y,
        cv=LeaveOneOut(),
        scoring="accuracy",
    )
    skf = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    cv5 = cross_val_score(
        build_model(),
        X,
        y,
        cv=skf,
        scoring="accuracy",
    )

    smoothings = [1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 1e-1]
    loo_mean = []
    cv5_mean = []
    for smoothing in smoothings:
        model = build_model(var_smoothing=smoothing)
        loo_mean.append(
            cross_val_score(
                model,
                X,
                y,
                cv=LeaveOneOut(),
                scoring="accuracy",
            ).mean()
        )
        cv5_mean.append(
            cross_val_score(
                model,
                X,
                y,
                cv=skf,
                scoring="accuracy",
            ).mean()
        )

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    axes[0].bar(
        ["留一法", "5 折"],
        [loo.mean(), cv5.mean()],
        yerr=[loo.std(), cv5.std()],
        color=["#457B9D", "#E9C46A"],
        capsize=5,
        width=0.5,
    )
    axes[0].set_ylim(0, 1.25)
    axes[0].set_title("交叉验证平均准确率", fontsize=12)
    axes[0].set_ylabel("准确率", fontsize=11)
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].plot(smoothings, loo_mean, marker="o", label="留一法")
    axes[1].plot(smoothings, cv5_mean, marker="s", label="5 折")
    axes[1].set_xscale("log")
    axes[1].set_ylim(0, 1.05)
    axes[1].set_title("var_smoothing 与交叉验证准确率", fontsize=12)
    axes[1].set_xlabel("var_smoothing（对数轴）", fontsize=11)
    axes[1].set_ylabel("平均准确率", fontsize=11)
    axes[1].legend(fontsize=9)
    axes[1].grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(outdir / "06_cv_var_smoothing.png", dpi=160)
    plt.close(fig)
    return {
        "loo": loo,
        "cv5": cv5,
        "smoothings": smoothings,
        "loo_mean": loo_mean,
        "cv5_mean": cv5_mean,
    }


def optional_discrete_analysis(
    df: pd.DataFrame,
    outdir: Path,
) -> Dict[str, object] | None:
    """可选拓展：CategoricalNB 与“离散 OneHot + 连续特征”的 GaussianNB。"""
    y = make_labels(df)
    Xdisc = df[DISCRETE].copy()
    Xmixed = df[DISCRETE + CONTINUOUS].copy()

    Xd_train, Xd_test, yd_train, yd_test = train_test_split(
        Xdisc,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    cat_pipeline = Pipeline(
        [
            ("encoder", OrdinalEncoder()),
            ("nb", CategoricalNB(alpha=1.0)),
        ]
    )
    try:
        cat_pipeline.fit(Xd_train, yd_train)
        cat_pred = cat_pipeline.predict(Xd_test)
        cat_acc = accuracy_score(yd_test, cat_pred)
        cat_loo = cross_val_score(
            cat_pipeline,
            Xdisc,
            y,
            cv=LeaveOneOut(),
            scoring="accuracy",
        )
    except Exception as exc:  # 可选拓展失败时不影响主流程
        print(f"可选 CategoricalNB 分析跳过：{exc}")
        cat_acc = np.nan
        cat_loo = np.array([np.nan])

    Xm_train, Xm_test, ym_train, ym_test = train_test_split(
        Xmixed,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )
    preprocessor = ColumnTransformer(
        [
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                DISCRETE,
            ),
            ("num", "passthrough", CONTINUOUS),
        ],
        remainder="drop",
    )
    mixed_pipeline = Pipeline(
        [
            ("pre", preprocessor),
            ("nb", GaussianNB()),
        ]
    )
    mixed_pipeline.fit(Xm_train, ym_train)
    mixed_pred = mixed_pipeline.predict(Xm_test)
    mixed_acc = accuracy_score(ym_test, mixed_pred)
    mixed_loo = cross_val_score(
        mixed_pipeline,
        Xmixed,
        y,
        cv=LeaveOneOut(),
        scoring="accuracy",
    )

    fig, ax = plt.subplots(figsize=(7.0, 4.4))
    names = [
        "主模型\nGaussianNB(2 连续特征)",
        "CategoricalNB\n(6 离散特征)",
        "混合特征\nOneHot + GaussianNB",
    ]
    Xtr, Xte, ytr, yte = split_data(df)
    test_scores = [
        accuracy_score(
            yte,
            build_model().fit(Xtr, ytr).predict(Xte),
        ),
        cat_acc,
        mixed_acc,
    ]
    loo_scores = [
        cross_val_score(
            build_model(),
            df[CONTINUOUS],
            y,
            cv=LeaveOneOut(),
            scoring="accuracy",
        ).mean(),
        float(cat_loo.mean()),
        float(mixed_loo.mean()),
    ]

    x = np.arange(len(names))
    width = 0.34
    ax.bar(x - width / 2, test_scores, width, label="测试集准确率", color="#457B9D")
    ax.bar(x + width / 2, loo_scores, width, label="留一法准确率", color="#E9C46A")
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8.5)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("准确率", fontsize=11)
    ax.set_title("主模型与可选离散特征模型的比较", fontsize=12)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(outdir / "07_optional_discrete_comparison.png", dpi=160)
    plt.close(fig)

    return {
        "cat_test_acc": cat_acc,
        "cat_loo_mean": float(np.nanmean(cat_loo)),
        "mixed_test_acc": mixed_acc,
        "mixed_loo_mean": float(mixed_loo.mean()),
    }


def main() -> None:
    set_global_seed()
    root = Path(__file__).resolve().parent
    figures = root / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    print("=" * 64)
    print("第 11 周实践二：朴素贝叶斯（西瓜数据集 3.0）")
    print("=" * 64)

    df = load_watermelon_data()
    y = make_labels(df)

    print("数据集：西瓜数据集 3.0（唯一数据集）")
    print(f"样本数：{df.shape[0]}")
    print(f"特征数：{len(FEATURE_COLUMNS)}（6 离散 + 2 连续）")
    print(f"类别分布：坏瓜 {int((y == 0).sum())}，好瓜 {int((y == 1).sum())}")
    print(f"缺失值：{int(df.isna().sum().sum())}")
    print("主模型特征：密度、含糖率")

    plot_class_distribution(df, figures)
    plot_scatter(df, figures)

    X_train, X_test, y_train, y_test = split_data(df)
    print("\n数据划分：")
    print(f"训练集：{X_train.shape[0]} 行；测试集：{X_test.shape[0]} 行")
    print(f"训练集标签分布：{y_train.value_counts().to_dict()}")
    print(f"测试集标签分布：{y_test.value_counts().to_dict()}")
    print(f"测试集原始行号（1 起）：{[int(i) + 1 for i in X_test.index]}")

    model = build_model().fit(X_train, y_train)
    detail = model.named_steps["nb"]
    print("\nGaussianNB 参数：")
    print(f"class_prior_ = {detail.class_prior_}")
    print("theta_（各类别、各特征均值）=")
    print(pd.DataFrame(detail.theta_, index=["坏瓜 (0)", "好瓜 (1)"], columns=CONTINUOUS))
    print("var_（各类别、各特征方差；旧版 sigma_ 在 sklearn 1.9 中已移除）=")
    print(pd.DataFrame(detail.var_, index=["坏瓜 (0)", "好瓜 (1)"], columns=CONTINUOUS))
    print("sqrt(var_) =")
    print(pd.DataFrame(np.sqrt(detail.var_), index=["坏瓜 (0)", "好瓜 (1)"], columns=CONTINUOUS))

    result = evaluate_model(model, X_test, y_test)
    print("\n测试集预测：")
    for idx, true_label, pred_label, proba in zip(
        X_test.index,
        y_test.values,
        result["pred"],
        result["proba"],
    ):
        print(
            f"  行 {int(idx) + 1}: 真值={'好' if true_label else '坏'}"
            f"，预测={'好' if pred_label else '坏'}"
            f"，P(好瓜)={proba[1]:.4f}"
        )
    print(f"准确率：{result['accuracy']:.4f}")
    print("混淆矩阵：")
    print(result["confusion"])
    print("分类报告：")
    print(result["report"])

    plot_decision_boundary(model, X_train, y_train, X_test, y_test, figures)

    test_one = pd.DataFrame([[0.697, 0.460]], columns=CONTINUOUS)
    test_one_pred = model.predict(test_one)
    test_one_proba = model.predict_proba(test_one)
    print("测1（密度0.697，含糖率0.460）：")
    print(f"  预测={'好瓜' if int(test_one_pred[0]) == 1 else '坏瓜'}")
    print(f"  P(坏瓜)={test_one_proba[0, 0]:.6f}，P(好瓜)={test_one_proba[0, 1]:.6f}")

    default_model, balanced_model = plot_prior_and_smoothing(
        X_train,
        y_train,
        X_test,
        y_test,
        figures,
    )
    print("\n先验对比：")
    print(f"默认 class_prior_ = {default_model.named_steps['nb'].class_prior_}")
    print(f"priors=[0.5,0.5] class_prior_ = {balanced_model.named_steps['nb'].class_prior_}")
    print(
        "测试集预测标签是否改变：",
        not np.array_equal(
            default_model.predict(X_test),
            balanced_model.predict(X_test),
        ),
    )
    print(
        "测试集概率最大差异：",
        float(
            np.max(
                np.abs(
                    default_model.predict_proba(X_test)
                    - balanced_model.predict_proba(X_test)
                )
            )
        ),
    )

    plot_var_smoothing_boundaries(X_train, y_train, figures)
    cv = cv_analysis(df[CONTINUOUS], y, figures)
    print("\n交叉验证：")
    print(
        f"留一法：平均准确率={cv['loo'].mean():.4f}，"
        f"标准差={cv['loo'].std():.4f}，"
        f"正确数={int(cv['loo'].sum())}/{len(cv['loo'])}"
    )
    print(
        f"5 折：平均准确率={cv['cv5'].mean():.4f}，"
        f"标准差={cv['cv5'].std():.4f}，各折={np.round(cv['cv5'], 4)}"
    )

    optional = optional_discrete_analysis(df, figures)
    if optional is not None:
        print("\n可选离散特征拓展：")
        print(f"CategoricalNB 测试集准确率：{optional['cat_test_acc']:.4f}")
        print(f"CategoricalNB 留一法准确率：{optional['cat_loo_mean']:.4f}")
        print(f"混合特征 GaussianNB 测试集准确率：{optional['mixed_test_acc']:.4f}")
        print(f"混合特征 GaussianNB 留一法准确率：{optional['mixed_loo_mean']:.4f}")

    print("\n图表已保存到：", figures)
    print("完成。")


if __name__ == "__main__":
    main()
