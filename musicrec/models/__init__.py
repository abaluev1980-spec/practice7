"""Алгоритмы с общим интерфейсом fit / recommend."""
from .popular import Popular
from .content import Content
from .svd import ExplicitSVD
from .bpr import ImplicitBPR
from .itemknn import ItemKNN


def create_model(name, factors=50, seed=73, svd_epochs=25, bpr_iterations=100, neighbors=50):
    factories = {
        "popular": lambda: Popular(),
        "content": lambda: Content(),
        "svd": lambda: ExplicitSVD(factors, svd_epochs, seed),
        "bpr": lambda: ImplicitBPR(factors, bpr_iterations, seed),
        "itemknn": lambda: ItemKNN(neighbors),
    }
    return factories[name]()
