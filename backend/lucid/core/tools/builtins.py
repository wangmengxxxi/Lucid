"""Phase 1 零依赖安全内置验证工具（用于端到端验证工具调用与透明审计链路）。"""

import ast
from datetime import datetime
import operator
from typing import Callable

from langchain_core.tools import BaseTool, tool

_BIN_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_MAX_EXPONENT = 1000
_WEEKDAYS_CN = ("星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日")


def _eval_ast_node(node: ast.AST) -> float | int:
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return node.value
        raise ValueError(f"不支持的常量类型: {type(node.value).__name__}")
    if isinstance(node, ast.BinOp):
        op_fn = _BIN_OPS.get(type(node.op))
        if op_fn is None:
            raise ValueError(f"不支持的二元运算符: {type(node.op).__name__}")
        left = _eval_ast_node(node.left)
        right = _eval_ast_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > _MAX_EXPONENT:
            raise ValueError(f"指数过大（绝对值不可超过 {_MAX_EXPONENT}）")
        return op_fn(left, right)
    if isinstance(node, ast.UnaryOp):
        op_fn = _UNARY_OPS.get(type(node.op))
        if op_fn is None:
            raise ValueError(f"不支持的一元运算符: {type(node.op).__name__}")
        return op_fn(_eval_ast_node(node.operand))
    raise ValueError(f"不允许的表达式节点: {type(node).__name__}")


def safe_calculate(expression: str) -> float | int:
    """基于 AST 白名单的安全算术求值，彻底杜绝 eval 代码注入与超大幂次 DoS。"""
    stripped = expression.strip()
    if not stripped:
        raise ValueError("表达式不能为空")
    tree = ast.parse(stripped, mode="eval")
    return _eval_ast_node(tree)


@tool
def get_current_time() -> str:
    """获取宿主机当前的本地日期、时间与星期。当用户询问现在几点、今天几号或需要推算相对时间时调用。"""
    now = datetime.now()
    weekday = _WEEKDAYS_CN[now.weekday()]
    return f"当前本地时间：{now.strftime('%Y-%m-%d %H:%M:%S')}（{weekday}）"


@tool
def calculator(expression: str) -> str:
    """安全算术计算器，支持加减乘除、整除、取模、幂运算与括号，例如 '(12 + 8) * 3' 或 '2 ** 10'。"""
    try:
        result = safe_calculate(expression)
        return f"表达式 `{expression}` 的计算结果是：{result}"
    except Exception as exc:
        return f"计算失败：{exc}"


def get_builtin_tools() -> list[BaseTool]:
    """返回 Phase 1 内置只读验证工具列表。"""
    return [get_current_time, calculator]
