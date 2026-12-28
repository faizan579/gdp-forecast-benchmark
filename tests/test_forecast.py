import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src"))
from forecast import load_growth, make_features


def test_features_do_not_leak_the_future():
    df = load_growth()
    changed = df.copy()
    changed.iloc[100:] = 999
    a, b = make_features(df), make_features(changed)
    assert a.iloc[:101].equals(b.iloc[:101])
