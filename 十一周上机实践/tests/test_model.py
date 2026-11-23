"""第 11 周实践一 · 第 9 条：单元测试（pytest）。

运行方式（在项目根目录下）：

    D:\\anaconda\\python.exe -m pytest tests -v

覆盖范围：
    1. 数据本身         —— 形状、标签取值、缺失值
    2. 数据划分         —— 可复现、分层
    3. 模型训练与预测   —— fit / predict / predict_proba
    4. 模型评估         —— 指标一致性、结果可复现
    5. 异常处理         —— 空数据、维度不一致、标签非 0/1、缺失值、C<=0
"""

import numpy as np
import pytest

import main as m

# sklearn 1.8+ 把 LogisticRegression 的 penalty 标记为弃用；本项目任务要求调 penalty，
# 这里在测试里一并忽略这条警告，避免刷屏（不影响断言结果）。
pytestmark = pytest.mark.filterwarnings("ignore:.*penalty.*")


@pytest.fixture(scope="module")
def dataset():
    """整个测试模块共用一份 Breast Cancer 数据。"""
    return m.load_breast_cancer_data()


# ---------------------------------------------------------------------------
# 1. 数据本身
# ---------------------------------------------------------------------------
def test_dataset_shape_and_labels(dataset):
    X, y = dataset
    assert X.shape == (569, 30)
    assert len(y) == 569
    assert set(np.unique(y)) <= {0, 1}
    assert int(X.isna().sum().sum()) == 0


# ---------------------------------------------------------------------------
# 2. 数据划分
# ---------------------------------------------------------------------------
def test_split_is_reproducible(dataset):
    X, y = dataset
    a = m.split_data(X, y, seed=m.RANDOM_STATE)
    b = m.split_data(X, y, seed=m.RANDOM_STATE)

    assert len(a[0]) == len(b[0]) == 455
    assert len(a[1]) == len(b[1]) == 114
    assert np.array_equal(a[1].index.to_numpy(), b[1].index.to_numpy())


def test_split_is_stratified(dataset):
    X, y = dataset
    _, _, y_tr, y_te = m.split_data(X, y, seed=m.RANDOM_STATE)
    assert abs(y_tr.mean() - y_te.mean()) < 0.02


# ---------------------------------------------------------------------------
# 3. 模型训练与预测
# ---------------------------------------------------------------------------
def test_pipeline_fit_and_predict(dataset):
    X, y = dataset
    X_tr, X_te, y_tr, y_te = m.split_data(X, y, seed=m.RANDOM_STATE)

    pipe = m.build_pipeline()
    pipe.fit(X_tr, y_tr)

    pred = pipe.predict(X_te)
    assert pred.shape == (len(X_te),)
    assert set(np.unique(pred)) <= {0, 1}
    assert pipe.score(X_te, y_te) > 0.9


def test_predict_proba_in_unit_interval(dataset):
    X, y = dataset
    X_tr, X_te, y_tr, _ = m.split_data(X, y, seed=m.RANDOM_STATE)
    pipe = m.build_pipeline().fit(X_tr, y_tr)

    proba = pipe.predict_proba(X_te)
    assert proba.shape == (len(X_te), 2)
    assert (proba >= 0).all() and (proba <= 1).all()
    assert np.allclose(proba.sum(axis=1), 1.0)


# ---------------------------------------------------------------------------
# 4. 模型评估
# ---------------------------------------------------------------------------
def test_metrics_are_consistent(dataset):
    X, y = dataset
    X_tr, X_te, y_tr, y_te = m.split_data(X, y, seed=m.RANDOM_STATE)
    pipe = m.build_pipeline().fit(X_tr, y_tr)
    proba = pipe.predict_proba(X_te)[:, 1]

    r = m.compute_metrics(y_te, proba, threshold=0.5)
    cm = r["confusion_matrix"]

    assert 0.0 <= r["accuracy"] <= 1.0
    assert 0.5 <= r["auc"] <= 1.0
    assert int(cm.sum()) == len(y_te)
    # 准确率必须等于混淆矩阵对角线之和 / 总数
    assert r["accuracy"] == pytest.approx(float(np.trace(cm)) / float(cm.sum()))


def test_accuracy_is_reproducible(dataset):
    X, y = dataset
    accs = []
    for _ in range(2):
        X_tr, X_te, y_tr, y_te = m.split_data(X, y, seed=m.RANDOM_STATE)
        pipe = m.build_pipeline().fit(X_tr, y_tr)
        accs.append(pipe.score(X_te, y_te))

    assert accs[0] == accs[1]
    assert accs[0] == pytest.approx(0.9825, abs=1e-4)


# ---------------------------------------------------------------------------
# 5. 异常处理
# ---------------------------------------------------------------------------
def test_empty_data_raises(dataset):
    X, y = dataset
    with pytest.raises(ValueError, match="数据为空"):
        m.split_data(X.iloc[0:0], y.iloc[0:0])


def test_dimension_mismatch_raises(dataset):
    X, y = dataset
    with pytest.raises(ValueError, match="维度不一致"):
        m.split_data(X, y.iloc[:100])


def test_non_binary_labels_raises(dataset):
    X, y = dataset
    bad_y = y.copy()
    bad_y.iloc[0] = 2
    with pytest.raises(ValueError, match="标签只能是 0/1"):
        m.split_data(X, bad_y)


def test_missing_values_raise(dataset):
    X, y = dataset
    bad_X = X.copy()
    bad_X.iloc[0, 0] = np.nan
    with pytest.raises(ValueError, match="缺失值"):
        m.split_data(bad_X, y)


def test_invalid_c_raises():
    for bad in (0, -1.0, -100):
        with pytest.raises(ValueError, match="C 必须大于 0"):
            m.build_pipeline(C=bad)