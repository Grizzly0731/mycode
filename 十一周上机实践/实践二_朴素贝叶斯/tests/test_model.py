import numpy as np
import pandas as pd

from main import (
    CONTINUOUS,
    RANDOM_STATE,
    build_model,
    load_watermelon_data,
    make_labels,
    split_data,
)


def test_dataset_shape_and_class_distribution():
    df = load_watermelon_data()
    assert df.shape == (17, 9)
    assert len(CONTINUOUS) == 2
    assert int((df["好瓜"] == "否").sum()) == 9
    assert int((df["好瓜"] == "是").sum()) == 8
    assert int(df.isna().sum().sum()) == 0


def test_split_is_stratified_and_reproducible():
    df = load_watermelon_data()
    X_train, X_test, y_train, y_test = split_data(df)
    assert X_train.shape == (11, 2)
    assert X_test.shape == (6, 2)
    assert y_train.value_counts().to_dict() == {0: 6, 1: 5}
    assert y_test.value_counts().to_dict() == {0: 3, 1: 3}

    X_train2, X_test2, y_train2, y_test2 = split_data(df)
    pd.testing.assert_frame_equal(X_train, X_train2)
    pd.testing.assert_frame_equal(X_test, X_test2)
    assert y_train.equals(y_train2)
    assert y_test.equals(y_test2)


def test_gaussian_nb_parameters_and_probabilities():
    df = load_watermelon_data()
    X_train, X_test, y_train, y_test = split_data(df)
    model = build_model().fit(X_train, y_train)
    nb = model.named_steps["nb"]

    assert nb.theta_.shape == (2, 2)
    assert nb.var_.shape == (2, 2)
    assert np.isclose(nb.class_prior_.sum(), 1.0)
    assert list(nb.classes_) == [0, 1]

    proba = model.predict_proba(X_test)
    assert proba.shape == (6, 2)
    assert np.all(proba >= 0) and np.all(proba <= 1)
    assert np.allclose(proba.sum(axis=1), 1.0)
    assert set(model.predict(X_test)).issubset({0, 1})


def test_measure_one_prediction():
    df = load_watermelon_data()
    X_train, _, y_train, _ = split_data(df)
    model = build_model().fit(X_train, y_train)
    test_one = pd.DataFrame([[0.697, 0.460]], columns=CONTINUOUS)
    assert int(model.predict(test_one)[0]) == 1
    assert float(model.predict_proba(test_one)[0, 1]) > 0.99


def test_priors_change_probabilities_but_not_predictions():
    df = load_watermelon_data()
    X_train, X_test, y_train, _ = split_data(df)
    default = build_model().fit(X_train, y_train)
    balanced = build_model(priors=[0.5, 0.5]).fit(X_train, y_train)

    assert np.isclose(balanced.named_steps["nb"].class_prior_[0], 0.5)
    assert np.array_equal(default.predict(X_test), balanced.predict(X_test))
    max_diff = np.max(
        np.abs(default.predict_proba(X_test) - balanced.predict_proba(X_test))
    )
    assert max_diff > 0.01


def test_var_smoothing_changes_probabilities():
    df = load_watermelon_data()
    X_train, X_test, y_train, _ = split_data(df)
    default = build_model().fit(X_train, y_train)
    smoothed = build_model(var_smoothing=0.1).fit(X_train, y_train)

    p1 = default.predict_proba(X_test)
    p2 = smoothed.predict_proba(X_test)
    assert np.max(np.abs(p1 - p2)) > 0.01
