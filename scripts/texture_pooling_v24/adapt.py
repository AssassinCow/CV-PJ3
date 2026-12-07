from types import FunctionType
from contextlib import contextmanager


def namespace_for(module, replacements):
    namespace = {**module.__dict__, **replacements}
    for name, value in list(namespace.items()):
        if isinstance(value, FunctionType) and value.__module__ == module.__name__:
            original = getattr(value, '__wrapped__', value)
            cloned = FunctionType(original.__code__, namespace, name, original.__defaults__, original.__closure__)
            cloned.__kwdefaults__ = original.__kwdefaults__
            if original is not value:
                cloned = contextmanager(cloned)
            namespace[name] = cloned
    return namespace
