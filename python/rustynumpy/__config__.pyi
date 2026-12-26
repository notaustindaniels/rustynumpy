from enum import Enum
from types import ModuleType
from typing import (
    Final,
    Literal as L,
    NotRequired,
    TypedDict,
    overload,
    type_check_only,
)

_CompilerConfigDictValue = TypedDict(
    "_CompilerConfigDictValue",
    {
        "name": str,
        "version": NotRequired[str],
        "profile": NotRequired[str],
    },
)
_CompilerConfigDict = TypedDict(
    "_CompilerConfigDict",
    {"rust": _CompilerConfigDictValue},
)
_MachineInformationDict = TypedDict(
    "_MachineInformationDict",
    {
        "host": _MachineInformationDictValue,
        "target": NotRequired[_MachineInformationDictValue],
        "build": NotRequired[_MachineInformationDictValue],
    },
)

@type_check_only
class _MachineInformationDictValue(TypedDict):
    cpu: str
    family: NotRequired[str]
    endian: NotRequired[L["little", "big"]]
    system: str

_BuildDependenciesDictValue = TypedDict(
    "_BuildDependenciesDictValue",
    {
        "name": str,
        "found": NotRequired[L[True]],
        "version": str,
    },
)

class _BuildDependenciesDict(TypedDict):
    blas: _BuildDependenciesDictValue
    lapack: _BuildDependenciesDictValue

class _PythonInformationDict(TypedDict):
    path: str
    version: str

_SIMDExtensionsDict = TypedDict(
    "_SIMDExtensionsDict",
    {
        "baseline": list[str],
        "found": list[str],
        "not found": list[str],
    },
)

_ConfigDict = TypedDict(
    "_ConfigDict",
    {
        "Compilers": _CompilerConfigDict,
        "Machine Information": _MachineInformationDict,
        "Build Dependencies": _BuildDependenciesDict,
        "Python Information": _PythonInformationDict,
        "SIMD Extensions": _SIMDExtensionsDict,
    },
)

###

__all__ = ["show_config"]

CONFIG: Final[_ConfigDict] = ...

class DisplayModes(Enum):
    stdout = "stdout"
    dicts = "dicts"

def _check_pyyaml() -> ModuleType: ...

@overload
def show(mode: L["stdout"] = "stdout") -> None: ...
@overload
def show(mode: L["dicts"]) -> _ConfigDict: ...

@overload
def show_config(mode: L["stdout"] = "stdout") -> None: ...
@overload
def show_config(mode: L["dicts"]) -> _ConfigDict: ...
