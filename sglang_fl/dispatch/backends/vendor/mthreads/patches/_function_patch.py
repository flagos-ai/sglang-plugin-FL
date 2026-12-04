# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import ast
import inspect
import textwrap
from types import CodeType, FunctionType


def _compile_body(function, change, name):
    try:
        lines, lineno = inspect.getsourcelines(function)
    except (OSError, TypeError):
        return None
    module = ast.parse(textwrap.dedent("".join(lines)))
    if len(module.body) != 1 or not isinstance(module.body[0], ast.FunctionDef):
        return None
    definition = module.body[0]
    if definition.name != function.__name__ or not change(definition.body, name):
        return None
    # The installed function object retains its existing wrappers.
    definition.decorator_list = []
    ast.fix_missing_locations(module)
    ast.increment_lineno(module, lineno - 1)
    root = compile(module, function.__code__.co_filename, "exec")
    return next(
        value
        for value in root.co_consts
        if isinstance(value, CodeType) and value.co_name == function.__name__
    )


def install_body_patches(patches):
    """Prepare every body before publishing any change to upstream functions."""
    planned = []
    for function, change, callback in patches:
        if not isinstance(function, FunctionType) or function.__closure__ is not None:
            return False
        name = f"_sglang_fl_musa_{function.__name__}"
        scope = function.__globals__
        if name in scope:
            if scope[name] is not callback:
                return False
            continue
        code = _compile_body(function, change, name)
        if code is None:
            return False
        planned.append((function, name, callback, code))

    installed = []
    try:
        for function, name, callback, code in planned:
            function.__globals__[name] = callback
            installed.append((function, name, function.__code__))
            function.__code__ = code
    except (TypeError, ValueError):
        for function, name, original in reversed(installed):
            function.__code__ = original
            del function.__globals__[name]
        raise
    return True


def install_body_patch(function, change, callback):
    """Retain the function object, defaults, globals and imported references."""
    return install_body_patches(((function, change, callback),))
