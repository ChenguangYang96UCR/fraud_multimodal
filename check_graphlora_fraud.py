"""NumPy smoke checks for the design, not model training."""
import numpy as np
rng = np.random.default_rng(4)

def unit(x):
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    if np.any(n < 1e-10):
        raise ValueError("zero vector")
    return x / n

def softmax(x):
    e = np.exp(x - x.max(axis=-1,keepdims=True))
    return e / e.sum(axis=-1,keepdims=True)

def transition(x):
    a = unit(x) @ unit(x).T / .1
    np.fill_diagonal(a, -np.inf)
    return softmax(a)

def scores(mu, descriptions, words, prototypes, threshold=.5, m=3):
    values = []
    for w in descriptions:
        if not len(words) or np.linalg.norm(w)<1e-10:
            continue
        s = unit(words) @ unit(w)
        idx = s.argsort()[::-1][:m]
        if s[idx[0]] < threshold:
            continue
        p = softmax(s[idx]/.1) @ prototypes[idx]
        if np.linalg.norm(p)>1e-10 and np.linalg.norm(mu)>1e-10:
            values.append(unit(mu) @ unit(p))
    if not values:
        return np.array([0.,0.,1.])
    return np.array([max(values),np.mean(sorted(values)[-3:]),0.])

if __name__ == '__main__':
    x = rng.normal(size=(6,256))
    W = rng.normal(size=(256,128))
    B,A = rng.normal(size=(256,8)),np.zeros((8,128))
    assert np.allclose(x@W+x@B@A,x@W)
    assert 2*(B.size+A.size)==6144
    P=transition(x)
    assert np.allclose(P.sum(1),1) and np.allclose(P.diagonal(),0)
    assert np.all((P@P).diagonal()>0)
    words=np.eye(4)
    prototypes=np.eye(4,6)
    w=np.array([1.,1.,0.,0.])
    mu=np.array([1.,1.,0.,0.,0.,0.])
    assert np.allclose(scores(mu,[w],words,prototypes,m=2),[1,1,0])
    for desc in [[],[-w],[w*0]]:
        assert np.allclose(scores(mu,desc,words,prototypes),[0,0,1])
    assert np.allclose(scores(mu,[w],words[:0],prototypes[:0]),[0,0,1])
    print('PASS: zero adapter, parameter count, transition, two-hop, reconstruction, fallback')
