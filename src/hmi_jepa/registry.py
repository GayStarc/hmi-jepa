"""Orthogonal component registries for config-driven experimentation."""

from __future__ import annotations

from typing import Any, Callable, Dict, Generic, List, TypeVar

T = TypeVar("T")


class Registry(Generic[T]):
    """Simple, explicit name -> factory registry."""

    def __init__(self, namespace: str) -> None:
        self.namespace = namespace
        self._items: Dict[str, Callable[..., T]] = {}

    def register(self, name: str) -> Callable[[Callable[..., T]], Callable[..., T]]:
        def decorator(fn: Callable[..., T]) -> Callable[..., T]:
            if name in self._items:
                raise KeyError(f"Duplicate registration '{name}' in registry '{self.namespace}'.")
            self._items[name] = fn
            return fn

        return decorator

    def build(self, name: str, **kwargs: Any) -> T:
        if name not in self._items:
            available = ", ".join(sorted(self._items.keys()))
            raise KeyError(
                f"Unknown '{name}' in registry '{self.namespace}'. Available: [{available}]"
            )
        return self._items[name](**kwargs)

    def get(self, name: str) -> Callable[..., T]:
        if name not in self._items:
            available = ", ".join(sorted(self._items.keys()))
            raise KeyError(
                f"Unknown '{name}' in registry '{self.namespace}'. Available: [{available}]"
            )
        return self._items[name]

    def list(self) -> List[str]:
        return sorted(self._items.keys())

    def __contains__(self, name: str) -> bool:
        return name in self._items


ENV_REGISTRY: Registry[Any] = Registry("env")
ENCODER_REGISTRY: Registry[Any] = Registry("encoder")
REGULARIZER_REGISTRY: Registry[Any] = Registry("regularizer")
TRANSPORT_REGISTRY: Registry[Any] = Registry("transport")
CONTROLLER_REGISTRY: Registry[Any] = Registry("controller")
SAMPLER_REGISTRY: Registry[Any] = Registry("sampler")
GEOMETRY_REGISTRY: Registry[Any] = Registry("geometry")
