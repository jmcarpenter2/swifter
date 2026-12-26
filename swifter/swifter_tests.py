import os
import sys
import importlib
import unittest
import subprocess
import time
import logging
import warnings
from psutil import cpu_count

import numpy as np
import numpy.testing as npt
import pandas as pd
import swifter

from .swifter import RAY_INSTALLED, GROUPBY_MAX_ROWS_PANDAS_DEFAULT
from .base import vectorized_sample_matches

from tqdm.auto import tqdm

# SWIFTER_TEST_MODE selects which checks run:
#   "correctness" (default): every test runs, but speed comparisons are only logged, never asserted.
#   "timing": only tests decorated with @timing_test run, and their speed comparisons are asserted.
# Speed comparisons depend on the machine and its load, so they are kept out of the required CI checks.
SWIFTER_TEST_MODE = os.environ.get("SWIFTER_TEST_MODE", "correctness").strip().lower()
if SWIFTER_TEST_MODE not in ("correctness", "timing"):
    raise ValueError(f"SWIFTER_TEST_MODE must be 'correctness' or 'timing', got {SWIFTER_TEST_MODE!r}")
TIMING_MODE = SWIFTER_TEST_MODE == "timing"
# Speed comparisons run without progress bars on either side: a per-element tqdm bar can cost more than the work.
# Correctness mode keeps them on, so the progress bar code paths are still exercised.
PROGRESS_BAR = not TIMING_MODE


LOG = logging.getLogger(__name__)
LOG.setLevel(logging.INFO)
ch = logging.StreamHandler()
ch.setLevel(logging.INFO)
formatter = logging.Formatter("%(asctime)-8s.%(msecs)03d %(levelname)-8s %(name)s:%(lineno)-3s %(message)s")
ch.setFormatter(formatter)
LOG.addHandler(ch)


def math_vec_square(x):
    return x**2


def math_foo(x, compare_to=1):
    return x**2 if x < compare_to else x ** (1 / 2)


def math_vec_multiply(row):
    return row["x"] * row["y"]


def math_agg_foo(row):
    return row.sum() - row.min()


def numeric_func(x):
    return x["x"].mean() / x["y"].var()


def text_foo(row):
    if row["letter"] == "A":
        return row["value"] * 3
    elif row["letter"] == "B":
        return row["value"] ** 3
    elif row["letter"] == "C":
        return row["value"] / 3
    elif row["letter"] == "D":
        return row["value"] ** (1 / 3)
    elif row["letter"] == "E":
        return row["value"]


def double_one_ulp_up_when_vectorized(x):
    """
    Doubles x. Called on a whole Series/DataFrame (vectorized) it also nudges each value up by one ulp, so the
    vectorized and element-by-element results differ only in the last bit, and a test can tell which path ran.
    """
    if isinstance(x, (pd.Series, pd.DataFrame)):
        return np.nextafter(x * 2.0, np.inf)
    return x * 2.0


def double_off_by_1e6_when_vectorized(x):
    """Doubles x, but the vectorized result is off by a relative 1e-6: too different to be accepted."""
    if isinstance(x, (pd.Series, pd.DataFrame)):
        return x * 2.0 * (1 + 1e-6)
    return x * 2.0


def double_rows_one_ulp_up_when_vectorized(x):
    """Row-wise version for DataFrame.apply(axis=1): rows arrive as Series, the vectorized call gets the DataFrame."""
    if isinstance(x, pd.DataFrame):
        return np.nextafter(x * 2.0, np.inf)
    return x * 2.0


def clean_text_foo(row):
    text = " ".join(row)
    text = text.strip()
    text = text.replace(" ", "_")
    return text


def _index_with_swapped_labels(n):
    """Index that is sorted except for two adjacent labels, so a sample of the rows is usually sorted."""
    idx = np.arange(n)
    idx[[n // 2, n // 2 + 1]] = idx[[n // 2 + 1, n // 2]]
    return idx


def timing_test(func):
    """Mark a test whose speed comparison runs only in timing mode (SWIFTER_TEST_MODE=timing)."""
    func._swifter_timing_test = True
    return func


def pandas_map(df, func):
    """Elementwise DataFrame map: DataFrame.map on pandas>=2.1, DataFrame.applymap before that."""
    return df.map(func) if hasattr(pd.DataFrame, "map") else df.applymap(func)


def _month_end_alias():
    """pandas 2.2 renamed the month-end alias "M" to "ME", and pandas 3.0 removed "M"."""
    try:
        pd.tseries.frequencies.to_offset("ME")
        return "ME"
    except ValueError:
        return "M"


MONTH_END = _month_end_alias()


def baseline_apply(obj, *args, **kwds):
    """pandas apply for a speed baseline, with a tqdm progress bar only when swifter's is on too (PROGRESS_BAR)."""
    return obj.progress_apply(*args, **kwds) if PROGRESS_BAR else obj.apply(*args, **kwds)


def run_if_modin_installed(cls):
    # if modin is installed, run the test/test suite
    if importlib.util.find_spec("modin") is not None:
        return cls
    else:  # if modin isnt installed just skip the test(s)
        return True


def run_if_ray_installed(func):
    # if ray is installed, run the test/test suite
    if RAY_INSTALLED:
        return func
    else:  # if ray isnt installed just skip the test(s)
        return True


class TestSwifter(unittest.TestCase):
    def assertFaster(self, swifter_time, baseline_time, msg=None):
        """Assert swifter beat the baseline, only in timing mode; otherwise just log the comparison."""
        if TIMING_MODE:
            self.assertLess(swifter_time, baseline_time, msg=msg)
        else:
            LOG.info(f"Speed comparison not asserted: swifter={swifter_time:.2f}s baseline={baseline_time:.2f}s")

    def assertSeriesEqual(self, a, b, msg):
        try:
            pd.testing.assert_series_equal(a, b)
        except AssertionError as e:
            raise self.failureException(msg) from e

    def assertDataFrameEqual(self, a, b, msg):
        try:
            pd.testing.assert_frame_equal(a, b)
        except AssertionError as e:
            raise self.failureException(msg) from e

    def assertModinSeriesEqual(self, a, b, msg):
        try:
            npt.assert_array_almost_equal(a, b)
        except AssertionError as e:
            raise self.failureException(msg) from e

    def assertModinDataFrameEqual(self, a, b, msg):
        try:
            npt.assert_array_almost_equal(a, b)
        except AssertionError as e:
            raise self.failureException(msg) from e

    def modinSetUp(self):
        """
        Imports modin before swifter so that we have access to modin functionality
        """
        import os

        os.environ["MODIN_ENGINE"] = "dask"
        import modin.pandas as md
        import swifter

        swifter.register_modin()
        self.addTypeEqualityFunc(md.Series, self.assertModinSeriesEqual)
        self.addTypeEqualityFunc(md.DataFrame, self.assertModinDataFrameEqual)
        return md

    def setUp(self):
        if TIMING_MODE and not getattr(getattr(self, self._testMethodName), "_swifter_timing_test", False):
            self.skipTest("not a timing test (SWIFTER_TEST_MODE=timing)")
        LOG.info(f"Version {swifter.__version__}")
        self.addTypeEqualityFunc(pd.Series, self.assertSeriesEqual)
        self.addTypeEqualityFunc(pd.DataFrame, self.assertDataFrameEqual)
        self.ncores = cpu_count()


class TestSetup(TestSwifter):
    def test_set_defaults(self):
        LOG.info("test_set_defaults")
        from swifter import set_defaults

        expected_npartitions = 2
        expected_dask_threshold = 1.5
        expected_scheduler = "threads"
        expected_progress_bar = False
        expected_progress_bar_desc = "TEST"
        expected_allow_dask_on_strings = True
        expected_force_parallel = True
        set_defaults(
            npartitions=expected_npartitions,
            dask_threshold=expected_dask_threshold,
            scheduler=expected_scheduler,
            progress_bar=expected_progress_bar,
            progress_bar_desc=expected_progress_bar_desc,
            allow_dask_on_strings=expected_allow_dask_on_strings,
            force_parallel=expected_force_parallel,
        )
        for swifter_df in [
            pd.DataFrame().swifter,
            pd.Series().swifter,
            pd.DataFrame(
                {"x": np.arange(0, 10)},
                index=pd.date_range("2019-01-1", "2020-01-1", periods=10),
            ).swifter.rolling("1d"),
            pd.DataFrame(
                {"x": np.arange(0, 10)},
                index=pd.date_range("2019-01-1", "2020-01-1", periods=10),
            ).swifter.resample("3min"),
        ]:
            swifter_df._npartitions == expected_npartitions
            swifter_df._dask_threshold == expected_dask_threshold
            swifter_df._scheduler == expected_scheduler
            swifter_df._progress_bar == expected_progress_bar
            swifter_df._progress_bar_desc == expected_progress_bar_desc
            swifter_df._allow_dask_on_strings == expected_allow_dask_on_strings
            swifter_df._force_parallel == expected_force_parallel

    def test_override_defaults(self):
        LOG.info("test_set_defaults")
        from swifter import set_defaults

        set_npartitions = 2
        set_dask_threshold = 1.5
        set_scheduler = "threads"
        set_progress_bar = False
        set_progress_bar_desc = "TEST"
        set_allow_dask_on_strings = True
        set_force_parallel = True

        expected_npartitions = 3
        expected_dask_threshold = 4.5
        expected_scheduler = "processes"
        expected_progress_bar = True
        expected_progress_bar_desc = "TEST-AGAIN"
        expected_allow_dask_on_strings = False
        expected_force_parallel = False
        set_defaults(
            npartitions=set_npartitions,
            dask_threshold=set_dask_threshold,
            scheduler=set_scheduler,
            progress_bar=set_progress_bar,
            progress_bar_desc=set_progress_bar_desc,
            allow_dask_on_strings=set_allow_dask_on_strings,
            force_parallel=set_force_parallel,
        )
        for swifter_df_1, swifter_df_2 in [
            [pd.DataFrame().swifter, pd.Series().swifter],
            [
                pd.Series().swifter,
                pd.DataFrame(
                    {"x": np.arange(0, 10)},
                    index=pd.date_range("2019-01-1", "2020-01-1", periods=10),
                ).swifter.rolling("1d"),
            ],
            [
                pd.DataFrame(
                    {"x": np.arange(0, 10)},
                    index=pd.date_range("2019-01-1", "2020-01-1", periods=10),
                ).swifter.rolling("1d"),
                pd.DataFrame(
                    {"x": np.arange(0, 10)},
                    index=pd.date_range("2019-01-1", "2020-01-1", periods=10),
                ).swifter.resample("3min"),
            ],
            [
                pd.DataFrame(
                    {"x": np.arange(0, 10)},
                    index=pd.date_range("2019-01-1", "2020-01-1", periods=10),
                ).swifter.resample("3min"),
                pd.DataFrame().swifter,
            ],
        ]:
            swifter_df_1 = (
                swifter_df_1.set_npartitions(npartitions=expected_npartitions)
                .set_dask_threshold(dask_threshold=expected_dask_threshold)
                .set_dask_scheduler(scheduler=expected_scheduler)
                .progress_bar(enable=expected_progress_bar, desc=expected_progress_bar_desc)
                .allow_dask_on_strings(enable=expected_allow_dask_on_strings)
                .force_parallel(enable=expected_force_parallel)
            )

            swifter_df_1._npartitions == expected_npartitions
            swifter_df_1._dask_threshold == expected_dask_threshold
            swifter_df_1._scheduler == expected_scheduler
            swifter_df_1._progress_bar == expected_progress_bar
            swifter_df_1._progress_bar_desc == expected_progress_bar_desc
            swifter_df_1._allow_dask_on_strings == expected_allow_dask_on_strings
            swifter_df_1._force_parallel == expected_force_parallel

            swifter_df_2._npartitions == set_npartitions
            swifter_df_2._dask_threshold == set_dask_threshold
            swifter_df_2._scheduler == set_scheduler
            swifter_df_2._progress_bar == set_progress_bar
            swifter_df_2._progress_bar_desc == set_progress_bar_desc
            swifter_df_2._allow_dask_on_strings == set_allow_dask_on_strings
            swifter_df_2._force_parallel = set_force_parallel

    def test_set_npartitions(self):
        LOG.info("test_set_npartitions")
        for swifter_df, set_npartitions, expected in zip(
            [
                pd.DataFrame().swifter,
                pd.Series().swifter,
                pd.DataFrame(
                    {"x": np.arange(0, 10)},
                    index=pd.date_range("2019-01-1", "2020-01-1", periods=10),
                ).swifter.rolling("1d"),
                pd.DataFrame(
                    {"x": np.arange(0, 10)},
                    index=pd.date_range("2019-01-1", "2020-01-1", periods=10),
                ).swifter.resample("3min"),
            ],
            [None, 1000, 1001, 1002],
            [cpu_count() * 2, 1000, 1001, 1002],
        ):
            before = swifter_df._npartitions
            swifter_df.set_npartitions(set_npartitions)
            actual = swifter_df._npartitions
            self.assertEqual(actual, expected)
            if set_npartitions is not None:
                self.assertNotEqual(before, actual)

    def test_set_dask_threshold(self):
        LOG.info("test_set_dask_threshold")
        expected = 1000
        for swifter_df in [
            pd.DataFrame().swifter,
            pd.Series().swifter,
            pd.DataFrame(
                {"x": np.arange(0, 10)},
                index=pd.date_range("2019-01-1", "2020-01-1", periods=10),
            ).swifter.rolling("1d"),
            pd.DataFrame(
                {"x": np.arange(0, 10)},
                index=pd.date_range("2019-01-1", "2020-01-1", periods=10),
            ).swifter.resample("3min"),
        ]:
            before = swifter_df._dask_threshold
            swifter_df.set_dask_threshold(expected)
            actual = swifter_df._dask_threshold
            self.assertEqual(actual, expected)
            self.assertNotEqual(before, actual)

    def test_set_dask_scheduler(self):
        LOG.info("test_set_dask_scheduler")
        expected = "my-scheduler"
        for swifter_df in [
            pd.DataFrame().swifter,
            pd.Series().swifter,
            pd.DataFrame(
                {"x": np.arange(0, 10)},
                index=pd.date_range("2019-01-1", "2020-01-1", periods=10),
            ).swifter.rolling("1d"),
            pd.DataFrame(
                {"x": np.arange(0, 10)},
                index=pd.date_range("2019-01-1", "2020-01-1", periods=10),
            ).swifter.resample("3min"),
        ]:
            before = swifter_df._scheduler
            swifter_df.set_dask_scheduler(expected)
            actual = swifter_df._scheduler
            self.assertEqual(actual, expected)
            self.assertNotEqual(before, actual)

    def test_disable_progress_bar(self):
        LOG.info("test_disable_progress_bar")
        expected = False
        for swifter_df in [
            pd.DataFrame().swifter,
            pd.Series().swifter,
            pd.DataFrame(
                {"x": np.arange(0, 10)},
                index=pd.date_range("2019-01-1", "2020-01-1", periods=10),
            ).swifter.rolling("1d"),
            pd.DataFrame(
                {"x": np.arange(0, 10)},
                index=pd.date_range("2019-01-1", "2020-01-1", periods=10),
            ).swifter.resample("3min"),
        ]:
            before = swifter_df._progress_bar
            swifter_df.progress_bar(expected)
            actual = swifter_df._progress_bar
            self.assertEqual(actual, expected)
            self.assertNotEqual(before, actual)

    def test_allow_dask_on_strings(self):
        LOG.info("test_allow_dask_on_strings")
        expected = True
        swifter_df = pd.DataFrame().swifter
        before = swifter_df._allow_dask_on_strings
        swifter_df.allow_dask_on_strings(expected)
        actual = swifter_df._allow_dask_on_strings
        self.assertEqual(actual, expected)
        self.assertNotEqual(before, actual)

    def test_force_parallel(self):
        LOG.info("test_force_parallel")
        expected = True
        swifter_df = pd.DataFrame().swifter
        before = swifter_df._force_parallel
        swifter_df.force_parallel(expected)
        actual = swifter_df._force_parallel
        self.assertEqual(actual, expected)
        self.assertNotEqual(before, actual)

    def test_groupby_respects_npartitions_and_defaults(self):
        LOG.info("test_groupby_respects_npartitions_and_defaults")
        import importlib.machinery
        import types
        from unittest.mock import patch

        df = pd.DataFrame({"g": [0, 1, 0, 1], "x": [1, 2, 3, 4]})
        fake_ray = types.ModuleType("ray")
        fake_ray.__spec__ = importlib.machinery.ModuleSpec("ray", None)
        fake_ray.remote = lambda fn: fn

        try:
            if not RAY_INSTALLED:
                with patch.dict(sys.modules, {"ray": fake_ray}), warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    importlib.reload(swifter.base)
                    importlib.reload(swifter.swifter)
                    importlib.reload(swifter)
                    self._assert_groupby_npartitions_and_defaults(df)
            else:
                self._assert_groupby_npartitions_and_defaults(df)
        finally:
            if not RAY_INSTALLED:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    importlib.reload(swifter.base)
                    importlib.reload(swifter.swifter)
                    importlib.reload(swifter)
            swifter.set_defaults()

    def _assert_groupby_npartitions_and_defaults(self, df):
        grouped = (
            df.swifter.set_npartitions(npartitions=13)
            .set_dask_threshold(2.5)
            .set_dask_scheduler("threads")
            .progress_bar(enable=False, desc="customized")
            .allow_dask_on_strings(True)
            .force_parallel(True)
            .groupby("g")
        )
        self.assertEqual(grouped._npartitions, 13)
        self.assertEqual(grouped._dask_threshold, 2.5)
        self.assertEqual(grouped._scheduler, "threads")
        self.assertEqual(grouped._progress_bar, False)
        self.assertEqual(grouped._progress_bar_desc, "customized")
        self.assertEqual(grouped._allow_dask_on_strings, True)
        self.assertEqual(grouped._force_parallel, True)

        swifter.set_defaults(
            npartitions=7,
            dask_threshold=3.5,
            scheduler="threads",
            progress_bar=False,
            progress_bar_desc="default-custom",
            allow_dask_on_strings=True,
            force_parallel=True,
        )
        df_copy = df.copy()
        self.assertEqual(df_copy.swifter._npartitions, 7)
        self.assertEqual(df_copy.swifter._progress_bar_desc, "default-custom")
        grouped_default = df_copy.swifter.groupby("g")
        self.assertEqual(grouped_default._npartitions, 7)
        self.assertEqual(grouped_default._progress_bar_desc, "default-custom")

        swifter.swifter.DEFAULT_KWARGS.update({"npartitions": 9, "progress_bar_desc": "dict-custom"})
        df_slice = df.iloc[:2]
        self.assertEqual(df_slice.swifter._npartitions, 9)
        self.assertEqual(df_slice.swifter.groupby("g")._npartitions, 9)
        self.assertEqual(df_slice.swifter.groupby("g")._progress_bar_desc, "dict-custom")

        df_large = pd.DataFrame({"g": np.arange(30), "x": np.arange(30)})
        chunks = df_large.swifter.set_npartitions(5).groupby("g")._get_chunks()
        self.assertEqual(len(chunks), 5)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _ = pd.DataFrame({"x": [1, 2]}, index=[0, 0])
        self.assertEqual(len(caught), 0)

    def test_stdout_redirected(self):
        LOG.info("test_stdout_redirected")
        print_messages = subprocess.check_output(
            [
                sys.executable,
                "-c",
                "import pandas as pd; import numpy as np; import swifter; "
                + "df = pd.DataFrame({'x': np.random.normal(size=4)}, dtype='float32'); "
                + "df.swifter.progress_bar(enable=False)"
                + ".apply(lambda x: print(x.values))",
            ],
            stderr=subprocess.STDOUT,
        )
        self.assertEqual(len(print_messages.decode("utf-8").rstrip("\n").split("\n")), 1)


class TestVectorizedSampleMatching(TestSwifter):
    def test_floats_match_within_tolerance(self):
        LOG.info("test_floats_match_within_tolerance")
        x = pd.Series([0.1, -0.16004895433202390, 1e300, 1e-300])  # nonzero: there is no absolute tolerance
        self.assertTrue(vectorized_sample_matches(x, np.nextafter(x, np.inf)))
        self.assertTrue(vectorized_sample_matches(x.to_frame(), np.nextafter(x, np.inf).to_frame()))

    def test_floats_outside_tolerance_do_not_match(self):
        LOG.info("test_floats_outside_tolerance_do_not_match")
        x = pd.Series([0.1, 2.0, 3.0])
        self.assertFalse(vectorized_sample_matches(x, x * (1 + 1e-6)))
        self.assertFalse(vectorized_sample_matches(pd.Series([0.0]), pd.Series([1e-300])))  # no absolute tolerance

    def test_nan_matches_nan(self):
        LOG.info("test_nan_matches_nan")
        self.assertTrue(vectorized_sample_matches(pd.Series([1.0, np.nan]), pd.Series([1.0, np.nan])))
        self.assertFalse(vectorized_sample_matches(pd.Series([1.0, np.nan]), pd.Series([1.0, 2.0])))

    def test_non_floats_must_match_exactly(self):
        LOG.info("test_non_floats_must_match_exactly")
        self.assertTrue(vectorized_sample_matches(pd.Series([1, 2]), pd.Series([1, 2])))
        self.assertFalse(vectorized_sample_matches(pd.Series([2**60]), pd.Series([2**60 + 1])))
        self.assertTrue(vectorized_sample_matches(pd.Series(["a", "b"]), pd.Series(["a", "b"])))
        self.assertFalse(vectorized_sample_matches(pd.Series(["a", "b"]), pd.Series(["a", "c"])))

    def test_shape_mismatch_or_scalar_does_not_match(self):
        LOG.info("test_shape_mismatch_or_scalar_does_not_match")
        self.assertFalse(vectorized_sample_matches(pd.Series([1.0, 2.0]), pd.Series([1.0])))
        self.assertFalse(vectorized_sample_matches(pd.Series([1.0, 2.0]), 1.0))

    def test_series_apply_vectorizes_despite_last_bit_differences(self):
        LOG.info("test_series_apply_vectorizes_despite_last_bit_differences")
        series = pd.Series(np.random.normal(size=10_000))
        swifter_val = series.swifter.progress_bar(enable=False).apply(double_one_ulp_up_when_vectorized)
        self.assertEqual(swifter_val, np.nextafter(series * 2.0, np.inf))  # equal to the vectorized result

    def test_series_apply_vectorizes_with_nans(self):
        LOG.info("test_series_apply_vectorizes_with_nans")
        series = pd.Series(np.random.normal(size=10_000))
        series[::7] = np.nan
        swifter_val = series.swifter.progress_bar(enable=False).apply(double_one_ulp_up_when_vectorized)
        self.assertEqual(swifter_val, np.nextafter(series * 2.0, np.inf))  # equal to the vectorized result

    def test_series_apply_does_not_vectorize_beyond_tolerance(self):
        LOG.info("test_series_apply_does_not_vectorize_beyond_tolerance")
        series = pd.Series(np.random.normal(size=10_000))
        swifter_val = series.swifter.progress_bar(enable=False).apply(double_off_by_1e6_when_vectorized)
        self.assertEqual(swifter_val, series * 2.0)  # equal to the element-by-element result

    def test_dataframe_apply_vectorizes_despite_last_bit_differences(self):
        LOG.info("test_dataframe_apply_vectorizes_despite_last_bit_differences")
        df = pd.DataFrame({"x": np.random.normal(size=10_000), "y": np.random.uniform(size=10_000)})
        swifter_val = df.swifter.progress_bar(enable=False).apply(double_rows_one_ulp_up_when_vectorized, axis=1)
        self.assertEqual(swifter_val, np.nextafter(df * 2.0, np.inf))  # equal to the vectorized result

    def test_applymap_vectorizes_despite_last_bit_differences(self):
        LOG.info("test_applymap_vectorizes_despite_last_bit_differences")
        df = pd.DataFrame({"x": np.random.normal(size=10_000), "y": np.random.uniform(size=10_000)})
        swifter_val = df.swifter.progress_bar(enable=False).applymap(double_one_ulp_up_when_vectorized)
        self.assertEqual(swifter_val, np.nextafter(df * 2.0, np.inf))  # equal to the vectorized result


class TestPandasSeries(TestSwifter):
    def test_apply_on_empty_series(self):
        LOG.info("test_apply_on_empty_series")
        series = pd.Series()
        pd_val = series.apply(math_foo, compare_to=1)
        swifter_val = series.swifter.apply(math_foo, compare_to=1)
        self.assertEqual(pd_val, swifter_val)  # equality test

    def test_nonvectorized_math_apply_on_small_series(self):
        LOG.info("test_nonvectorized_math_apply_on_small_series")
        df = pd.DataFrame({"x": np.random.normal(size=1000)})
        series = df["x"]
        tqdm.pandas(desc="Pandas Vec math apply ~ Series")
        pd_val = series.progress_apply(math_foo, compare_to=1)
        swifter_val = series.swifter.progress_bar(desc="Vec math apply ~ Series").apply(math_foo, compare_to=1)
        self.assertEqual(pd_val, swifter_val)  # equality test

    def test_nonvectorized_math_apply_on_small_series_no_progress_bar(self):
        LOG.info("test_nonvectorized_math_apply_on_small_series_no_progress_bar")
        df = pd.DataFrame({"x": np.random.normal(size=1000)})
        series = df["x"]
        pd_val = series.apply(math_foo, compare_to=1)
        swifter_val = series.swifter.progress_bar(enable=False).apply(math_foo, compare_to=1)
        self.assertEqual(pd_val, swifter_val)  # equality test

    def test_apply_on_series_with_unsorted_index_keeps_row_order(self):
        LOG.info("test_apply_on_series_with_unsorted_index_keeps_row_order")
        shuffled = pd.Series(np.random.normal(size=1000), index=np.random.permutation(1000))
        swapped = pd.Series(np.random.normal(size=1000), index=_index_with_swapped_labels(1000))
        for series in (shuffled, swapped):  # the sample of `swapped` has a sorted index
            for func in (math_foo, math_vec_square):  # the dask apply route and the map_partitions route
                pd_val = series.apply(func)
                swifter_val = (
                    series.swifter.set_npartitions(4)
                    .force_parallel(True)
                    .set_dask_scheduler("threads")
                    .progress_bar(enable=False)
                    .apply(func)
                )
                self.assertEqual(pd_val, swifter_val)  # equality test, checks the order of the index

    @timing_test
    def test_vectorized_math_apply_on_large_series(self):
        LOG.info("test_vectorized_math_apply_on_large_series")
        df = pd.DataFrame({"x": np.random.normal(size=10_000_000)})
        series = df["x"]

        tqdm.pandas(desc="Pandas Vec math apply ~ Series")
        start_pd = time.time()
        pd_val = baseline_apply(series, math_vec_square)
        end_pd = time.time()
        pd_time = end_pd - start_pd

        start_swifter = time.time()
        swifter_val = (
            series.swifter.set_npartitions(4)
            .progress_bar(enable=PROGRESS_BAR, desc="Vec math apply ~ Series")
            .apply(math_vec_square)
        )
        end_swifter = time.time()
        swifter_time = end_swifter - start_swifter

        self.assertEqual(pd_val, swifter_val)  # equality test
        if self.ncores > 1:  # speed test
            self.assertFaster(swifter_time, pd_time)

    @timing_test
    def test_nonvectorized_math_apply_on_large_series(self):
        LOG.info("test_nonvectorized_math_apply_on_large_series")
        df = pd.DataFrame({"x": np.random.normal(size=10_000_000)})
        series = df["x"]

        tqdm.pandas(desc="Pandas Nonvec math apply ~ Series")
        start_pd = time.time()
        pd_val = baseline_apply(series, math_foo, compare_to=1)
        end_pd = time.time()
        pd_time = end_pd - start_pd

        start_swifter = time.time()
        swifter_val = (
            series.swifter.set_npartitions(4)
            .progress_bar(enable=PROGRESS_BAR, desc="Nonvec math apply ~ Series")
            .apply(math_foo, compare_to=1)
        )
        end_swifter = time.time()
        swifter_time = end_swifter - start_swifter

        self.assertEqual(pd_val, swifter_val)  # equality test
        if self.ncores > 1:  # speed test
            self.assertFaster(swifter_time, pd_time)

    def test_vectorized_force_parallel_math_apply_on_large_series(self):
        LOG.info("test_vectorized_force_parallel_math_apply_on_large_series")
        df = pd.DataFrame({"x": np.random.normal(size=2_000_000)})
        series = df["x"]

        tqdm.pandas(desc="Pandas Vec math apply ~ Series")
        start_pd = time.time()
        pd_val = series.progress_apply(math_vec_square)
        end_pd = time.time()
        pd_time = end_pd - start_pd

        start_swifter = time.time()
        swifter_val = (
            series.swifter.set_npartitions(4)
            .force_parallel(True)
            .progress_bar(desc="Force Parallel - Vec math apply ~ Series")
            .apply(math_vec_square)
        )
        end_swifter = time.time()
        swifter_time = end_swifter - start_swifter

        self.assertEqual(pd_val, swifter_val)  # equality test
        if self.ncores > 1:  # speed test
            self.assertFaster(swifter_time, pd_time)

    def test_force_parallel_apply_keeps_original_values(self):
        LOG.info("test_force_parallel_apply_keeps_original_values")

        def type_name(x):
            return type(x).__name__

        for values in ([{1, 2}, (3,), 4, None], ["a", "bc", None]):
            with self.subTest(values=values):
                series = pd.Series(values * 5)
                pd_val = series.apply(type_name)
                swifter_val = (
                    series.swifter.set_npartitions(2)
                    .force_parallel(True)
                    .set_dask_scheduler("threads")
                    .progress_bar(enable=False)
                    .apply(type_name)
                )
                self.assertEqual(pd_val, swifter_val)  # equality test, checks the values and the dtype


class TestPandasDataFrame(TestSwifter):
    def test_apply_on_empty_dataframe(self):
        LOG.info("test_apply_on_empty_dataframe")
        df = pd.DataFrame(columns=["x", "y"])
        pd_val = df.apply(math_vec_multiply, axis=1)
        swifter_val = df.swifter.apply(math_vec_multiply, axis=1)
        self.assertEqual(pd_val, swifter_val)  # equality test

    def test_applymap_on_empty_dataframe(self):
        LOG.info("test_applymap_on_empty_dataframe")
        df = pd.DataFrame(columns=["x", "y"])
        pd_val = pandas_map(df, math_vec_square)
        swifter_val = df.swifter.applymap(math_vec_square)
        self.assertEqual(pd_val, swifter_val)  # equality test

    @run_if_ray_installed
    def test_groupby_apply_on_empty_dataframe(self):
        LOG.info("test_groupby_apply_on_empty_dataframe")
        df = pd.DataFrame(columns=["x", "y"])
        pd_val = df.groupby("x").apply(math_vec_square)
        swifter_val = df.swifter.groupby("x").apply(math_vec_square)
        self.assertEqual(pd_val, swifter_val)  # equality test

    @run_if_ray_installed
    def test_groupby_index_apply(self):
        LOG.info("test_groupby_index_apply")
        SIZE = GROUPBY_MAX_ROWS_PANDAS_DEFAULT * 2
        df = pd.DataFrame(
            {
                "x": np.random.normal(size=SIZE),
                "y": np.random.uniform(size=SIZE),
                "g": np.random.choice(np.arange(100), size=SIZE),
            }
        )
        pd_val = df.groupby("g")["x"].apply(lambda x: x.std())
        swifter_val = df.swifter.groupby("g")["x"].apply(lambda x: x.std())
        self.assertEqual(pd_val, swifter_val)

    def test_nonvectorized_math_apply_on_small_dataframe(self):
        LOG.info("test_nonvectorized_math_apply_on_small_dataframe")
        df = pd.DataFrame({"x": np.random.normal(size=1000), "y": np.random.uniform(size=1000)})
        tqdm.pandas(desc="Pandas Nonvec math apply ~ DF")
        pd_val = df.progress_apply(math_agg_foo)
        swifter_val = df.swifter.progress_bar(desc="Vec math apply ~ DF").apply(math_agg_foo)
        self.assertEqual(pd_val, swifter_val)  # equality test

    def test_nonvectorized_math_apply_on_small_dataframe_no_progress_bar(self):
        LOG.info("test_nonvectorized_math_apply_on_small_dataframe_no_progress_bar")
        df = pd.DataFrame({"x": np.random.normal(size=1000), "y": np.random.uniform(size=1000)})
        pd_val = df.apply(math_agg_foo)
        swifter_val = df.swifter.progress_bar(enable=False).apply(math_agg_foo)
        self.assertEqual(pd_val, swifter_val)  # equality test

    @timing_test
    def test_vectorized_math_apply_on_large_dataframe(self):
        LOG.info("test_vectorized_math_apply_on_large_dataframe")
        df = pd.DataFrame(
            {
                "x": np.random.normal(size=1_000_000),
                "y": np.random.uniform(size=1_000_000),
            }
        )

        tqdm.pandas(desc="Pandas Vec math apply ~ DF")
        start_pd = time.time()
        pd_val = baseline_apply(df, math_vec_multiply, axis=1)
        end_pd = time.time()
        pd_time = end_pd - start_pd

        start_swifter = time.time()
        swifter_val = (
            df.swifter.set_npartitions(4)
            .progress_bar(enable=PROGRESS_BAR, desc="Vec math apply ~ DF")
            .apply(math_vec_multiply, axis=1)
        )
        end_swifter = time.time()
        swifter_time = end_swifter - start_swifter

        self.assertEqual(pd_val, swifter_val)  # equality test
        if self.ncores > 1:  # speed test
            self.assertFaster(swifter_time, pd_time)

    @timing_test
    def test_nonvectorized_math_apply_on_large_dataframe_broadcast(self):
        LOG.info("test_nonvectorized_math_apply_on_large_dataframe_broadcast")
        df = pd.DataFrame({"x": np.random.normal(size=500_000), "y": np.random.uniform(size=500_000)})

        tqdm.pandas(desc="Pandas Nonvec math apply + broadcast ~ DF")
        start_pd = time.time()
        pd_val = baseline_apply(df, math_agg_foo, axis=1, result_type="broadcast")
        end_pd = time.time()
        pd_time = end_pd - start_pd

        start_swifter = time.time()
        swifter_val = (
            df.swifter.set_npartitions(4)
            .progress_bar(enable=PROGRESS_BAR, desc="Nonvec math apply + broadcast ~ DF")
            .apply(math_agg_foo, axis=1, result_type="broadcast")
        )
        end_swifter = time.time()
        swifter_time = end_swifter - start_swifter

        self.assertEqual(pd_val, swifter_val)  # equality test
        if self.ncores > 1:  # speed test
            self.assertFaster(swifter_time, pd_time)

    @timing_test
    def test_nonvectorized_math_apply_on_large_dataframe_reduce(self):
        LOG.info("test_nonvectorized_math_apply_on_large_dataframe_reduce")
        df = pd.DataFrame({"x": np.random.normal(size=250_000), "y": np.random.uniform(size=250_000)})

        tqdm.pandas(desc="Pandas Nonvec math apply + reduce ~ DF")
        start_pd = time.time()
        pd_val = baseline_apply(df, math_agg_foo, axis=1, result_type="reduce")
        end_pd = time.time()
        pd_time = end_pd - start_pd

        start_swifter = time.time()
        swifter_val = (
            df.swifter.set_npartitions(4)
            .progress_bar(enable=PROGRESS_BAR, desc="Nonvec math apply + reduce ~ DF")
            .apply(math_agg_foo, axis=1, result_type="reduce")
        )
        end_swifter = time.time()
        swifter_time = end_swifter - start_swifter

        self.assertEqual(pd_val, swifter_val)  # equality test
        if self.ncores > 1:  # speed test
            self.assertFaster(swifter_time, pd_time)

    @timing_test
    def test_nonvectorized_text_dask_apply_on_large_dataframe(self):
        LOG.info("test_nonvectorized_text_dask_apply_on_large_dataframe")
        df = pd.DataFrame(
            {
                "letter": ["A", "B", "C", "D", "E"] * 200_000,
                "value": np.random.normal(size=1_000_000),
            }
        )

        tqdm.pandas(desc="Pandas Nonvec text apply ~ DF")
        start_pd = time.time()
        pd_val = baseline_apply(df, text_foo, axis=1)
        end_pd = time.time()
        pd_time = end_pd - start_pd

        start_swifter = time.time()
        swifter_val = (
            df.swifter.allow_dask_on_strings(True)
            .set_npartitions(4)
            .progress_bar(enable=PROGRESS_BAR, desc="Nonvec Dask text apply ~ DF")
            .apply(text_foo, axis=1)
        )
        end_swifter = time.time()
        swifter_time = end_swifter - start_swifter

        self.assertEqual(pd_val, swifter_val)  # equality test
        if self.ncores > 1:  # speed test
            self.assertFaster(swifter_time, pd_time)

    def test_vectorized_force_parallel_math_apply_on_large_dataframe(self):
        LOG.info("test_vectorized_force_parallel_math_apply_on_large_dataframe")
        df = pd.DataFrame(
            {
                "x": np.random.normal(size=1_000_000),
                "y": np.random.uniform(size=1_000_000),
            }
        )

        tqdm.pandas(desc="Pandas Nonvec math apply ~ DF")
        start_pd = time.time()
        pd_val = df.progress_apply(math_vec_multiply, axis=1)
        end_pd = time.time()
        pd_time = end_pd - start_pd

        start_swifter = time.time()
        swifter_val = (
            df.swifter.set_npartitions(4)
            .force_parallel(True)
            .progress_bar(desc="Forced Parallel - Vec math apply ~ DF")
            .apply(math_vec_multiply, axis=1)
        )
        end_swifter = time.time()
        swifter_time = end_swifter - start_swifter

        self.assertEqual(pd_val, swifter_val)  # equality test
        if self.ncores > 1:  # speed test
            self.assertFaster(swifter_time, pd_time)

    @timing_test
    def test_vectorized_math_applymap_on_large_dataframe(self):
        LOG.info("test_vectorized_math_applymap_on_large_dataframe")
        df = pd.DataFrame(
            {
                "x": np.random.normal(size=2_000_000),
                "y": np.random.uniform(size=2_000_000),
            }
        )

        tqdm.pandas(desc="Pandas Vec math applymap ~ DF")
        start_pd = time.time()
        pd_val = pandas_map(df, math_vec_square)
        end_pd = time.time()
        pd_time = end_pd - start_pd

        start_swifter = time.time()
        swifter_val = (
            df.swifter.set_npartitions(4)
            .progress_bar(enable=PROGRESS_BAR, desc="Vec math applymap ~ DF")
            .applymap(math_vec_square)
        )
        end_swifter = time.time()
        swifter_time = end_swifter - start_swifter

        self.assertEqual(pd_val, swifter_val)  # equality test
        if self.ncores > 1:  # speed test
            self.assertFaster(swifter_time, pd_time)

    def test_vectorized_force_parallel_math_applymap_on_large_dataframe(self):
        LOG.info("test_vectorized_force_parallel_math_applymap_on_large_dataframe")
        df = pd.DataFrame(
            {
                "x": np.random.normal(size=2_000_000),
                "y": np.random.uniform(size=2_000_000),
            }
        )

        tqdm.pandas(desc="Pandas Vec math applymap ~ DF")
        start_pd = time.time()
        pd_val = pandas_map(df, math_vec_square)
        end_pd = time.time()
        pd_time = end_pd - start_pd

        start_swifter = time.time()
        swifter_val = (
            df.swifter.set_npartitions(4)
            .force_parallel(True)
            .progress_bar(desc="Force Parallel ~ Vec math applymap ~ DF")
            .applymap(math_vec_square)
        )
        end_swifter = time.time()
        swifter_time = end_swifter - start_swifter

        self.assertEqual(pd_val, swifter_val)  # equality test
        if self.ncores > 1:  # speed test
            self.assertFaster(swifter_time, pd_time)

    @timing_test
    def test_nonvectorized_math_applymap_on_large_dataframe(self):
        LOG.info("test_nonvectorized_math_applymap_on_large_dataframe")
        df = pd.DataFrame(
            {
                "x": np.random.normal(size=5_000_000),
                "y": np.random.uniform(size=5_000_000),
            }
        )

        tqdm.pandas(desc="Pandas Nonvec math applymap ~ DF")
        start_pd = time.time()
        pd_val = pandas_map(df, math_foo)
        end_pd = time.time()
        pd_time = end_pd - start_pd

        start_swifter = time.time()
        swifter_val = (
            df.swifter.set_npartitions(4)
            .progress_bar(enable=PROGRESS_BAR, desc="Nonvec math applymap ~ DF")
            .applymap(math_foo)
        )
        end_swifter = time.time()
        swifter_time = end_swifter - start_swifter

        self.assertEqual(pd_val, swifter_val)  # equality test
        if self.ncores > 1:  # speed test
            self.assertFaster(swifter_time, pd_time)

    def test_nonvectorized_math_applymap_on_small_dataframe(self):
        LOG.info("test_nonvectorized_math_applymap_on_small_dataframe")
        df = pd.DataFrame({"x": np.random.normal(size=1000), "y": np.random.uniform(size=1000)})
        pd_val = pandas_map(df, math_foo)
        swifter_val = df.swifter.set_npartitions(4).applymap(math_foo)
        self.assertEqual(pd_val, swifter_val)  # equality test

    def test_nonvectorized_math_applymap_on_small_dataframe_no_progress_bar(self):
        LOG.info("test_nonvectorized_math_applymap_on_small_dataframe_no_progress_bar")
        df = pd.DataFrame({"x": np.random.normal(size=1000), "y": np.random.uniform(size=1000)})
        pd_val = pandas_map(df, math_foo)
        swifter_val = df.swifter.progress_bar(enable=False).applymap(math_foo)
        self.assertEqual(pd_val, swifter_val)  # equality test

    def test_nonvectorized_force_parallel_math_applymap_on_small_dataframe(self):
        LOG.info("test_nonvectorized_force_parallel_math_applymap_on_small_dataframe")
        df = pd.DataFrame({"x": np.random.normal(size=1000), "y": np.random.uniform(size=1000)})
        pd_val = pandas_map(df, math_foo)
        swifter_val = (
            df.swifter.set_npartitions(2).force_parallel(enable=True).progress_bar(enable=False).applymap(math_foo)
        )
        self.assertEqual(pd_val, swifter_val)  # equality test

    def test_map_matches_applymap(self):
        LOG.info("test_map_matches_applymap")
        df = pd.DataFrame({"x": np.random.normal(size=1000), "y": np.random.uniform(size=1000)})
        pd_val = pandas_map(df, math_foo)
        self.assertEqual(pd_val, df.swifter.map(math_foo))  # equality test
        self.assertEqual(pd_val, df.swifter.progress_bar(enable=False).map(math_foo))  # equality test

    def test_apply_and_map_on_dataframe_with_unsorted_index_keep_row_order(self):
        LOG.info("test_apply_and_map_on_dataframe_with_unsorted_index_keep_row_order")
        for index in (np.random.permutation(1000), _index_with_swapped_labels(1000)):
            df = pd.DataFrame({"x": np.random.normal(size=1000), "y": np.random.uniform(size=1000)}, index=index)
            swifter_df = (
                df.swifter.set_npartitions(4)
                .force_parallel(True)
                .set_dask_scheduler("threads")
                .progress_bar(enable=False)
            )
            self.assertEqual(df.apply(math_vec_multiply, axis=1), swifter_df.apply(math_vec_multiply, axis=1))
            self.assertEqual(pandas_map(df, math_foo), swifter_df.map(math_foo))  # equality test

    def test_force_parallel_apply_and_map_keep_original_values(self):
        LOG.info("test_force_parallel_apply_and_map_keep_original_values")
        df = pd.DataFrame({"x": ["a"] * 50 + [None, 1]}, dtype=object)

        def is_text(x):
            return isinstance(x, str)

        def has_text(row):
            return is_text(row["x"])

        accessor = (
            df.swifter.set_npartitions(2).force_parallel(True).set_dask_scheduler("threads").progress_bar(enable=False)
        )
        accessor._SAMPLE_INDEX = [0, 1]  # the sample of the dask check contains only strings
        self.assertEqual(df.apply(has_text, axis=1), accessor.apply(has_text, axis=1))
        self.assertEqual(pandas_map(df, is_text), accessor.map(is_text))

    @run_if_ray_installed
    def test_vectorized_math_groupby_apply_on_small_dataframe(self):
        LOG.info("test_vectorized_math_groupby_apply_on_small_dataframe")
        df = pd.DataFrame(
            {
                "g": np.random.choice([0, 1, 2], size=500),
                "x": np.random.normal(size=500),
                "y": np.random.uniform(size=500),
            }
        )
        pd_val = df.groupby("g").apply(numeric_func)
        swifter_val = df.swifter.groupby("g").apply(numeric_func)
        self.assertSeriesEqual(pd_val, swifter_val, "Swifter output does not equal Pandas output")  # equality test

    @run_if_ray_installed
    def test_vectorized_force_parallel_math_groupby_apply_on_small_dataframe(self):
        LOG.info("test_vectorized_force_parallel_math_groupby_apply_on_small_dataframe")
        df = pd.DataFrame(
            {
                "g": np.random.choice([0, 1, 2], size=500),
                "x": np.random.normal(size=500),
                "y": np.random.uniform(size=500),
            }
        )
        pd_val = df.groupby("g").apply(numeric_func)
        swifter_val = df.swifter.force_parallel(True).groupby("g").apply(numeric_func)
        self.assertSeriesEqual(pd_val, swifter_val, "Swifter output does not equal Pandas output")  # equality test

    @run_if_ray_installed
    def test_vectorized_math_groupby_apply_on_large_dataframe(self):
        LOG.info("test_vectorized_math_groupby_apply_on_large_dataframe")
        df = pd.DataFrame(
            {
                "g": np.random.choice(np.arange(50000), size=500000),
                "x": np.random.normal(size=500000),
                "y": np.random.uniform(size=500000),
            }
        )
        pd_val = df.groupby("g").apply(numeric_func)
        swifter_val = df.swifter.groupby("g").apply(numeric_func)
        self.assertSeriesEqual(pd_val, swifter_val, "Swifter output does not equal Pandas output")  # equality test

    @run_if_ray_installed
    def test_vectorized_math_groupby_apply_on_large_dataframe_index(self):
        LOG.info("test_vectorized_math_groupby_apply_on_large_dataframe_index")
        df = pd.DataFrame(
            {
                "x": np.random.normal(size=500000),
                "y": np.random.uniform(size=500000),
            },
            index=np.random.choice(np.arange(50000), size=500000),
        )
        pd_val = df.groupby(df.index).apply(numeric_func)
        swifter_val = df.swifter.groupby(df.index).apply(numeric_func)
        self.assertSeriesEqual(pd_val, swifter_val, "Swifter output does not equal Pandas output")  # equality test

    @run_if_ray_installed
    def test_vectorized_force_parallel_math_groupby_apply_on_large_dataframe(self):
        LOG.info("test_vectorized_force_parallel_math_groupby_apply_on_large_dataframe")
        df = pd.DataFrame(
            {
                "g": np.random.choice(np.arange(50000), size=500000),
                "x": np.random.normal(size=500000),
                "y": np.random.uniform(size=500000),
            }
        )
        pd_val = df.groupby("g").apply(numeric_func)
        swifter_val = df.swifter.force_parallel(True).groupby("g").apply(numeric_func)
        self.assertSeriesEqual(pd_val, swifter_val, "Swifter output does not equal Pandas output")  # equality test

    @run_if_ray_installed
    def test_vectorized_text_groupby_apply_on_small_dataframe(self):
        LOG.info("test_vectorized_text_groupby_apply_on_small_dataframe")
        df = pd.DataFrame(
            {"g": np.random.choice([0, 1, 2], size=500), "text": np.random.choice(["A", "B", "C"], size=500)}
        )
        pd_val = df.groupby("g").apply(clean_text_foo)
        swifter_val = df.swifter.groupby("g").apply(clean_text_foo)
        self.assertSeriesEqual(pd_val, swifter_val, "Swifter output does not equal Pandas output")  # equality test

    @run_if_ray_installed
    def test_vectorized_force_parallel_text_groupby_apply_on_small_dataframe(self):
        LOG.info("test_vectorized_force_parallel_text_groupby_apply_on_small_dataframe")
        df = pd.DataFrame(
            {"g": np.random.choice([0, 1, 2], size=500), "text": np.random.choice(["A", "B", "C"], size=500)}
        )
        pd_val = df.groupby("g").apply(clean_text_foo)
        swifter_val = df.swifter.force_parallel(True).groupby("g").apply(clean_text_foo)
        self.assertSeriesEqual(pd_val, swifter_val, "Swifter output does not equal Pandas output")  # equality test

    @run_if_ray_installed
    def test_vectorized_text_groupby_apply_on_large_dataframe(self):
        LOG.info("test_vectorized_text_groupby_apply_on_large_dataframe")
        df = pd.DataFrame(
            {
                "g": np.random.choice(np.arange(50000), size=500000),
                "text": np.random.choice(["A", "B", "C"], size=500000),
            }
        )
        pd_val = df.groupby("g").apply(clean_text_foo)
        swifter_val = df.swifter.groupby("g").apply(clean_text_foo)
        self.assertSeriesEqual(pd_val, swifter_val, "Swifter output does not equal Pandas output")  # equality test

    @run_if_ray_installed
    def test_vectorized_force_parallel_text_groupby_apply_on_large_dataframe(self):
        LOG.info("test_vectorized_force_parallel_text_groupby_apply_on_large_dataframe")
        df = pd.DataFrame(
            {
                "g": np.random.choice(np.arange(50000), size=500000),
                "text": np.random.choice(["A", "B", "C"], size=500000),
            }
        )
        pd_val = df.groupby("g").apply(clean_text_foo)
        swifter_val = df.swifter.force_parallel(True).groupby("g").apply(clean_text_foo)
        self.assertSeriesEqual(pd_val, swifter_val, "Swifter output does not equal Pandas output")  # equality test

    @run_if_ray_installed
    def test_groupby_ray_cpu_limit(self):
        from contextlib import ExitStack
        from unittest.mock import patch

        rows = GROUPBY_MAX_ROWS_PANDAS_DEFAULT + 1
        df = pd.DataFrame({"group": np.arange(rows) % 2, "value": np.arange(rows)})
        grouped = df.swifter.progress_bar(False).groupby("group", ray_num_cpus=2)
        expected = df.groupby("group")[["value"]].sum()

        with ExitStack() as stack:
            stack.enter_context(patch("ray.is_initialized", side_effect=(False, True, True)))
            init = stack.enter_context(patch("ray.init"))
            stack.enter_context(patch("ray.cluster_resources", side_effect=({"CPU": 2}, {"CPU": 4})))
            stack.enter_context(patch.object(grouped, "_ray_submit_apply", return_value=[expected]))
            stack.enter_context(patch("ray.get", side_effect=lambda results: results))
            pd.testing.assert_frame_equal(grouped.apply(sum), expected)
            pd.testing.assert_frame_equal(grouped.apply(sum), expected)
            with self.assertRaisesRegex(RuntimeError, "already initialized"):
                grouped.apply(sum)

        init.assert_called_once_with(num_cpus=2)

    @run_if_ray_installed
    def test_groupby_ray_cpu_limit_on_small_data(self):
        from unittest.mock import patch

        df = pd.DataFrame({"group": [0, 1, 0], "value": [1, 2, 3]})
        with self.assertRaisesRegex(ValueError, "positive integer"):
            df.swifter.groupby("group", ray_num_cpus=0)
        with patch("ray.init") as init:
            grouped = df.swifter.groupby("group", ray_num_cpus=2)["value"]
            pd.testing.assert_series_equal(grouped.apply(sum), df.groupby("group")["value"].apply(sum))
        init.assert_not_called()

    def test_groupby_level_apply_over_5000_rows(self):
        LOG.info("test_groupby_level_apply_over_5000_rows")
        import importlib.machinery
        import types
        from unittest.mock import patch

        index = pd.MultiIndex.from_tuples(
            [(i, j, k) for i in range(11) for j in range(31) for k in range(15)],
            names=["level_0", "level_1", "level_2"],
        )
        df = pd.DataFrame(
            {f"col{col}": np.arange(len(index)) + col for col in range(3)},
            index=index,
        ).iloc[: GROUPBY_MAX_ROWS_PANDAS_DEFAULT + 1]

        fake_ray = types.ModuleType("ray")
        fake_ray.__spec__ = importlib.machinery.ModuleSpec("ray", None)

        def fake_remote(fn):
            fn.remote = fn
            return fn

        fake_ray.remote = fake_remote
        fake_ray.put = lambda x: x
        fake_ray.get = lambda xs: xs
        fake_ray.wait = lambda refs, num_returns=1: (refs[:num_returns], refs[num_returns:])

        try:
            if not RAY_INSTALLED:
                with patch.dict(sys.modules, {"ray": fake_ray}), warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    importlib.reload(swifter.base)
                    importlib.reload(swifter.swifter)
                    importlib.reload(swifter)
                    self._assert_groupby_level_apply(df)
            else:
                self._assert_groupby_level_apply(df)
        finally:
            if not RAY_INSTALLED:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    importlib.reload(swifter.base)
                    importlib.reload(swifter.swifter)
                    importlib.reload(swifter)

    def _assert_groupby_level_apply(self, df):
        expected = df.groupby(level=0, group_keys=False).apply(lambda x: x)
        actual = df.swifter.progress_bar(False).groupby(level=0, group_keys=False).apply(lambda x: x)
        self.assertDataFrameEqual(expected, actual, "Swifter level=0 groupby output does not equal Pandas output")

        expected_named = df.groupby(level="level_0").apply(lambda x: x.sum())
        actual_named = df.swifter.progress_bar(False).groupby(level="level_0").apply(lambda x: x.sum())
        self.assertDataFrameEqual(
            expected_named, actual_named, "Swifter level='level_0' groupby output does not equal Pandas output"
        )

        expected_multi = df.groupby(level=[0, 1]).apply(lambda x: x.sum())
        actual_multi = df.swifter.progress_bar(False).groupby(level=[0, 1]).apply(lambda x: x.sum())
        self.assertDataFrameEqual(
            expected_multi, actual_multi, "Swifter level=[0, 1] groupby output does not equal Pandas output"
        )

        small_df = df.iloc[:100]
        expected_small = small_df.groupby(level=0)["col0"].apply(lambda x: x.sum())
        actual_small = small_df.swifter.progress_bar(False).groupby(level=0)["col0"].apply(lambda x: x.sum())
        self.assertSeriesEqual(
            expected_small, actual_small, "Swifter small level=0 subset groupby output does not equal Pandas output"
        )


class TestPandasTransformation(TestSwifter):
    def test_rolling_apply_on_empty_dataframe(self):
        LOG.info("test_rolling_apply_on_empty_dataframe")
        df = pd.DataFrame(columns=["x", "y"])
        pd_val = df.rolling(1).apply(math_agg_foo, raw=True)
        swifter_val = df.swifter.set_npartitions(4).rolling(1).apply(math_agg_foo, raw=True)
        self.assertEqual(pd_val, swifter_val)  # equality test

    def test_rolling_without_axis_kwarg(self):
        LOG.info("test_rolling_without_axis_kwarg")
        df_pd = pd.DataFrame({"a": [0, 1, 2], "b": [0, 1, 2]})
        pd_val = df_pd.rolling(1).apply(math_agg_foo, raw=True)
        swifter_val = (
            df_pd.swifter.set_npartitions(2).progress_bar(enable=False).rolling(1).apply(math_agg_foo, raw=True)
        )
        swifter_parallel_val = (
            df_pd.swifter.set_npartitions(2)
            .set_dask_scheduler("threads")
            .force_parallel(True)
            .progress_bar(enable=False)
            .rolling(1, axis=0)
            .apply(math_agg_foo, raw=True)
        )
        self.assertEqual(pd_val, swifter_val)
        self.assertEqual(pd_val, swifter_parallel_val)

        series_pd = df_pd["a"]
        self.assertEqual(
            series_pd.rolling(2).apply(math_agg_foo, raw=True),
            series_pd.swifter.set_npartitions(2).progress_bar(enable=False).rolling(2).apply(math_agg_foo, raw=True),
        )

    def test_rolling_apply_on_series_with_unsorted_index_follows_row_order(self):
        LOG.info("test_rolling_apply_on_series_with_unsorted_index_follows_row_order")
        # the first rows have a sorted index, the sample of the dask check
        index = np.r_[np.arange(300), np.arange(300, 1000)[::-1]]
        series = pd.Series(np.arange(1000, dtype=float) ** 1.5, index=index)
        pd_val = series.rolling(3).apply(math_agg_foo, raw=True)
        swifter_val = (
            series.swifter.set_npartitions(4)
            .force_parallel(True)
            .set_dask_scheduler("threads")
            .progress_bar(enable=False)
            .rolling(3)
            .apply(math_agg_foo, raw=True)
        )
        self.assertEqual(pd_val, swifter_val)  # equality test, checks the order of the index and the values

    def test_resample_apply_on_empty_dataframe(self):
        LOG.info("test_resample_apply_on_empty_dataframe")
        df = pd.DataFrame(columns=["x", "y"], index=pd.date_range(start="2020/01/01", periods=0))
        pd_val = df.resample("1d").apply(math_agg_foo)
        swifter_val = df.swifter.set_npartitions(4).resample("1d").apply(math_agg_foo)
        self.assertEqual(pd_val, swifter_val)  # equality test

    def test_nonvectorized_math_apply_on_small_rolling_dataframe(self):
        LOG.info("test_nonvectorized_math_apply_on_small_rolling_dataframe")
        df = pd.DataFrame(
            {"x": np.arange(0, 1000)},
            index=pd.date_range("2019-01-1", "2020-01-1", periods=1000),
        )
        pd_val = df.rolling("1d").apply(math_agg_foo, raw=True)
        swifter_val = (
            df.swifter.set_npartitions(4)
            .rolling("1d")
            .progress_bar(desc="Nonvec math apply ~ Rolling DF")
            .apply(math_agg_foo, raw=True)
        )
        self.assertEqual(pd_val, swifter_val)  # equality test

    def test_nonvectorized_math_apply_on_small_rolling_dataframe_no_progress_bar(self):
        LOG.info("test_nonvectorized_math_apply_on_small_rolling_dataframe_no_progress_bar")
        df = pd.DataFrame(
            {"x": np.arange(0, 1000)},
            index=pd.date_range("2019-01-1", "2020-01-1", periods=1000),
        )
        pd_val = df.rolling("1d").apply(math_agg_foo, raw=True)
        swifter_val = (
            df.swifter.set_npartitions(4).rolling("1d").progress_bar(enable=False).apply(math_agg_foo, raw=True)
        )
        self.assertEqual(pd_val, swifter_val)  # equality test

    def test_vectorized_math_apply_on_large_rolling_dataframe(self):
        LOG.info("test_vectorized_math_apply_on_large_rolling_dataframe")
        df = pd.DataFrame(
            {"x": np.arange(0, 1_000_000)},
            index=pd.date_range("2019-01-1", "2020-01-1", periods=1_000_000),
        )
        pd_val = df.rolling("1d").apply(max, raw=True)
        swifter_val = (
            df.swifter.set_npartitions(4)
            .rolling("1d")
            .progress_bar(desc="Vec math apply ~ Rolling DF")
            .apply(max, raw=True)
        )
        self.assertEqual(pd_val, swifter_val)  # equality test

    @timing_test
    def test_nonvectorized_math_apply_on_large_rolling_dataframe(self):
        LOG.info("test_nonvectorized_math_apply_on_large_rolling_dataframe")
        df = pd.DataFrame(
            {"x": np.arange(0, 10_000_000)},
            index=pd.date_range("2019-01-1", "2020-01-1", periods=10_000_000),
        )

        start_pd = time.time()
        pd_val = df.rolling("3min").apply(math_agg_foo, raw=True)
        end_pd = time.time()
        pd_time = end_pd - start_pd

        start_swifter = time.time()
        swifter_val = (
            df.swifter.set_npartitions(10)
            .rolling("3min")
            .progress_bar(enable=PROGRESS_BAR, desc="Nonvec math apply ~ Rolling DF")
            .apply(math_agg_foo, raw=True)
        )
        end_swifter = time.time()
        swifter_time = end_swifter - start_swifter

        self.assertEqual(pd_val, swifter_val)  # equality test
        if self.ncores > 1:  # speed test
            self.assertFaster(swifter_time, pd_time)

    def test_vectorized_force_parallel_math_apply_on_large_rolling_dataframe(self):
        LOG.info("test_vectorized_force_parallel_math_apply_on_large_rolling_dataframe")
        df = pd.DataFrame(
            {"x": np.arange(0, 1_000_000)},
            index=pd.date_range("2019-01-1", "2020-01-1", periods=1_000_000),
        )
        pd_val = df.rolling("1d").apply(max, raw=True)
        swifter_val = (
            df.swifter.set_npartitions(4)
            .force_parallel(True)
            .rolling("1d")
            .progress_bar(desc="Force Parallel ~ Vec math apply ~ Rolling DF")
            .apply(max, raw=True)
        )
        self.assertEqual(pd_val, swifter_val)  # equality test

    def test_force_parallel_resample_apply_keeps_original_values(self):
        LOG.info("test_force_parallel_resample_apply_keeps_original_values")
        # the first rows, the sample of the dask check, contain only strings
        series = pd.Series(
            ["a"] * 999 + [None], index=pd.date_range("2020-01-01", periods=1000, freq="h"), dtype=object
        )

        def count_none(values):
            return sum(value is None for value in values)

        pd_val = series.resample("1D").apply(count_none)
        swifter_val = (
            series.swifter.set_npartitions(2)
            .force_parallel(True)
            .set_dask_scheduler("threads")
            .progress_bar(enable=False)
            .resample("1D")
            .apply(count_none)
        )
        self.assertEqual(pd_val, swifter_val)  # equality test

    def test_nonvectorized_math_apply_on_small_resampler_dataframe(self):
        LOG.info("test_nonvectorized_math_apply_on_small_resampler_dataframe")
        df = pd.DataFrame(
            {"x": np.arange(0, 1000)},
            index=pd.date_range("2019-01-1", "2020-01-1", periods=1000),
        )
        pd_val = df.resample(f"1{MONTH_END}").apply(math_agg_foo)
        swifter_val = (
            df.swifter.set_npartitions(4)
            .resample(f"1{MONTH_END}")
            .progress_bar(desc="Nonvec math apply ~ Resample DF")
            .apply(math_agg_foo)
        )
        self.assertEqual(pd_val, swifter_val)  # equality test

    @timing_test
    def test_nonvectorized_math_apply_on_large_resampler_dataframe(self):
        LOG.info("test_nonvectorized_math_apply_on_large_resampler_dataframe")
        df = pd.DataFrame(
            {"x": np.arange(0, 1_000_000)},
            index=pd.date_range("2019-01-1", "2020-01-1", periods=1_000_000),
        )

        start_pd = time.time()
        pd_val = df.resample("3min").apply(math_agg_foo)
        end_pd = time.time()
        pd_time = end_pd - start_pd

        start_swifter = time.time()
        swifter_val = (
            df.swifter.set_npartitions(4)
            .resample("3min")
            .progress_bar(enable=PROGRESS_BAR, desc="Nonvec math apply ~ Resample DF")
            .apply(math_agg_foo)
        )
        end_swifter = time.time()
        swifter_time = end_swifter - start_swifter

        self.assertEqual(pd_val, swifter_val)  # equality test
        if self.ncores > 1:  # speed test
            self.assertFaster(swifter_time, pd_time)

    def test_nonvectorized_force_parallel_math_apply_on_large_resampler_dataframe(self):
        LOG.info("test_nonvectorized_force_parallel_math_apply_on_large_resampler_dataframe")
        df = pd.DataFrame(
            {"x": np.arange(0, 1_000_000)},
            index=pd.date_range("2019-01-1", "2020-01-1", periods=1_000_000),
        )

        start_pd = time.time()
        pd_val = df.resample("3min").apply(math_agg_foo)
        end_pd = time.time()
        pd_time = end_pd - start_pd

        start_swifter = time.time()
        swifter_val = (
            df.swifter.set_npartitions(4)
            .force_parallel(True)
            .resample("3min")
            .progress_bar(desc="Force Parallel ~ Nonvec math apply ~ Resample DF")
            .apply(math_agg_foo)
        )
        end_swifter = time.time()
        swifter_time = end_swifter - start_swifter

        self.assertEqual(pd_val, swifter_val)  # equality test
        if self.ncores > 1:  # speed test
            self.assertFaster(swifter_time, pd_time)


@run_if_modin_installed
class TestModinSeries(TestSwifter):
    def test_modin_series_warns_on_missing_attributes(self):
        LOG.info("test_modin_series_warns_on_missing_attributes")
        md = self.modinSetUp()
        series = md.Series()
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            series.swifter.set_dask_threshold(1)
            self.assertEqual(len(w), 1)

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            series.swifter.set_dask_scheduler("threads")
            self.assertEqual(len(w), 1)

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            series.swifter.allow_dask_on_strings(True)
            self.assertEqual(len(w), 1)

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            series.swifter.progress_bar(False)
            self.assertEqual(len(w), 1)

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            series.swifter.force_parallel(False)
            self.assertEqual(len(w), 1)

    def test_modin_series_errors_on_missing_transformations(self):
        LOG.info("test_modin_series_errors_on_missing_transformations")
        md = self.modinSetUp()
        series = md.Series()
        with self.assertRaises(NotImplementedError):
            series.swifter.rolling(1)

        with self.assertRaises(NotImplementedError):
            series.swifter.resample(1)

    def test_apply_on_empty_modin_series(self):
        LOG.info("test_apply_on_empty_series")
        md = self.modinSetUp()
        series = md.Series()
        md_val = series.apply(math_foo, compare_to=1)
        swifter_val = series.swifter.apply(math_foo, compare_to=1)
        self.assertEqual(md_val, swifter_val)  # equality test

    def test_nonvectorized_modin_apply_on_small_series(self):
        LOG.info("test_nonvectorized_modin_apply_on_small_series")
        md = self.modinSetUp()
        df = md.Series(np.random.normal(size=200_000), name="x")
        md_val = df.apply(math_foo)
        swifter_val = df.swifter.set_npartitions(4).apply(math_foo)
        self.assertEqual(md_val, swifter_val)  # equality test

    def test_vectorized_modin_apply_on_large_series(self):
        LOG.info("test_vectorized_modin_apply_on_large_series")
        md = self.modinSetUp()
        df = md.Series(np.random.uniform(size=10_000_000), name="x")

        md_val = df.apply(math_vec_square, axis=0)
        md_pd_val = md_val._to_pandas()  # We have to bring it into pandas to confirm swifter apply speed is quicker

        swifter_val = df.swifter.set_npartitions(4).apply(math_vec_square)
        swifter_pd_val = (
            swifter_val._to_pandas()
        )  # We have to bring it into pandas to confirm swifter apply speed is quicker

        self.assertEqual(md_val, swifter_val)  # equality test
        self.assertEqual(md_pd_val, swifter_pd_val)  # equality test after converting to pandas


@run_if_modin_installed
class TestModinDataFrame(TestSwifter):
    def test_modin_dataframe_warns_on_missing_attributes(self):
        LOG.info("test_modin_dataframe_warns_on_missing_attributes")
        md = self.modinSetUp()
        df = md.DataFrame()
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            df.swifter.set_dask_threshold(1)
            self.assertEqual(len(w), 1)

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            df.swifter.set_dask_scheduler("threads")
            self.assertEqual(len(w), 1)

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            df.swifter.allow_dask_on_strings(True)
            self.assertEqual(len(w), 1)

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            df.swifter.progress_bar(False)
            self.assertEqual(len(w), 1)

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            df.swifter.force_parallel(False)
            self.assertEqual(len(w), 1)

    def test_modin_dataframe_errors_on_missing_transformations(self):
        LOG.info("test_modin_dataframe_errors_on_missing_transformations")
        md = self.modinSetUp()
        df = md.DataFrame()
        with self.assertRaises(NotImplementedError):
            df.swifter.rolling(1)

        with self.assertRaises(NotImplementedError):
            df.swifter.resample(1)

    def test_apply_on_empty_modin_dataframe(self):
        LOG.info("test_apply_on_empty_series")
        md = self.modinSetUp()
        df = md.DataFrame()
        md_val = df.apply(math_foo, compare_to=1)
        swifter_val = df.swifter.apply(math_foo, compare_to=1)
        self.assertEqual(md_val, swifter_val)  # equality test

    def test_nonvectorized_modin_apply_on_small_dataframe(self):
        LOG.info("test_nonvectorized_modin_apply_on_small_dataframe")
        md = self.modinSetUp()
        df = md.DataFrame(
            {
                "letter": ["A", "B", "C", "D", "E"] * 200_000,
                "value": np.random.normal(size=1_000_000),
            }
        )
        md_val = df.apply(text_foo, axis=1)
        swifter_val = df.swifter.set_npartitions(4).apply(text_foo, axis=1)
        self.assertEqual(md_val, swifter_val)  # equality test

    @timing_test
    def test_vectorized_modin_apply_on_large_dataframe(self):
        LOG.info("test_vectorized_modin_apply_on_large_dataframe")
        md = self.modinSetUp()
        df = md.DataFrame(
            {
                "x": np.random.normal(size=1_000_000),
                "y": np.random.uniform(size=1_000_000),
            }
        )
        start_md = time.time()
        md_val = df.apply(math_vec_square, axis=1)
        md_pd_val = md_val._to_pandas()  # We have to bring it into pandas to confirm swifter apply speed is quicker
        end_md = time.time()
        md_time = end_md - start_md

        start_swifter = time.time()
        swifter_val = df.swifter.set_npartitions(4).apply(math_vec_square, axis=1)
        swifter_pd_val = (
            swifter_val._to_pandas()
        )  # We have to bring it into pandas to confirm swifter apply speed is quicker
        end_swifter = time.time()
        swifter_time = end_swifter - start_swifter

        self.assertEqual(md_val, swifter_val)  # equality test
        self.assertEqual(md_pd_val, swifter_pd_val)  # equality test after converting to pandas
        self.assertFaster(swifter_time, md_time)  # speed test
