from collections.abc import MutableMapping
from typing import TypeAlias

from ._types import OptionValue, SolverStatus
from .base import matrix, spmatrix

SolverValue: TypeAlias = (
    SolverStatus
    | matrix
    | spmatrix
    | list[matrix]
    | list[spmatrix]
    | dict[str, OptionValue]
    | float
    | int
    | None
)
SolverResult: TypeAlias = dict[str, SolverValue]

options: MutableMapping[str, OptionValue]


def conelp(*args: matrix | spmatrix | float | int | str, **kwargs: matrix | spmatrix | float | int | str | dict[str, OptionValue]) -> SolverResult: ...
def coneqp(*args: matrix | spmatrix | float | int | str, **kwargs: matrix | spmatrix | float | int | str | dict[str, OptionValue]) -> SolverResult: ...
def lp(c: matrix, G: matrix | spmatrix | None = ..., h: matrix | None = ..., A: matrix | spmatrix | None = ..., b: matrix | None = ..., kktsolver: str | None = ..., solver: str | None = ..., primalstart: dict[str, matrix] | SolverResult | None = ..., dualstart: dict[str, matrix] | SolverResult | None = ..., lb: matrix | float | None = ..., ub: matrix | float | None = ..., **kwargs: dict[str, OptionValue]) -> SolverResult: ...
def socp(*args: matrix | spmatrix | float | int | str, **kwargs: matrix | spmatrix | float | int | str | dict[str, OptionValue]) -> SolverResult: ...
def sdp(*args: matrix | spmatrix | float | int | str, **kwargs: matrix | spmatrix | float | int | str | dict[str, OptionValue]) -> SolverResult: ...
def qp(*args: matrix | spmatrix | float | int | str, **kwargs: matrix | spmatrix | float | int | str | dict[str, OptionValue]) -> SolverResult: ...
def cp(*args: matrix | spmatrix | float | int | str, **kwargs: matrix | spmatrix | float | int | str | dict[str, OptionValue]) -> SolverResult: ...
def cpl(*args: matrix | spmatrix | float | int | str, **kwargs: matrix | spmatrix | float | int | str | dict[str, OptionValue]) -> SolverResult: ...
def gp(*args: matrix | spmatrix | float | int | str, **kwargs: matrix | spmatrix | float | int | str | dict[str, OptionValue]) -> SolverResult: ...
