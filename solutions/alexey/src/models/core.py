import numpy as np
from src.common import CFG, NAMES


def rule(x):
    return (x[:, 2] > CFG["deadband"]).astype("int8") - (x[:, 2] < -CFG["deadband"]).astype("int8")


def choose(p, weight):
    # Keep model probabilities intact. Cost-sensitive classification for macro F1.
    return (p * [weight, 1, weight]).argmax(axis=1).astype("int8") - 1


def scores(y, pred):
    cm = np.bincount((y+1)*3+pred+1, minlength=9).reshape(3,3)
    tp = np.diag(cm)
    support = cm.sum(1)
    precision = tp/np.maximum(cm.sum(0),1)
    recall = tp/np.maximum(support,1)
    f1 = 2*tp/np.maximum(support+cm.sum(0),1)
    return dict(n=len(y), macro_f1=f1.mean(), accuracy=tp.sum()/len(y),
                balanced_accuracy=recall[support>0].mean(), confusion=cm.tolist(),
                classes={name:dict(precision=precision[i], recall=recall[i],
                         f1=f1[i], support=int(support[i])) for i,name in enumerate(NAMES)})
