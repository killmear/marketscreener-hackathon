"""Run a small comparison without private files, network access or saved models."""
from src.showcase import series
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from src.common import CFG
from src.data.prepare import examples
from src.models.core import choose, rule, scores
from PatternLab.patterns import patterns, GROUPS, NAMES


def make_sample(n, seed):
    t, x = series(n, seed)
    ends, base, labels = next(examples(np.column_stack((t, x))))
    indices = np.searchsorted(t, ends)[:, None] + np.arange(1 - CFG["lookback"], 1)
    extra = patterns(x[indices])
    cols = [NAMES.index(name) for name in GROUPS["indicators"]]
    return base, np.column_stack((base, extra[:, cols])), labels


def run():
    train = make_sample(5000, 42)
    test = make_sample(2000, 43)
    print("SYNTHETIC ONLY | train", len(train[-1]), "| test", len(test[-1]))
    print("rule", round(scores(test[-1], rule(test[0]))["macro_f1"], 4))
    for k, name in enumerate(("base", "indicators")):
        model = HistGradientBoostingClassifier(max_iter=25, max_leaf_nodes=15,
                                               early_stopping=False, random_state=42)
        model.fit(train[k], train[-1])
        y = choose(model.predict_proba(test[k]), 3.4)
        print(name, test[k].shape[1], "features | macro-F1", round(scores(test[-1], y)["macro_f1"], 4))


if __name__ == "__main__":
    run()
