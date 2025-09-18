from hyperopt import hp, fmin, tpe, Trials

def objective(x):
    return x ** 2

space = hp.uniform('x', -10, 10)
trials = Trials()
best = fmin(objective, space, algo=tpe.suggest, max_evals=100, trials=trials)
print(best)
