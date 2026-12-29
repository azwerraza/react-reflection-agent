import pytest

from agent.tools import ToolError, calculator


@pytest.mark.parametrize("expression", ["1 / 0", "10 % 0", "5 // 0"])
def test_divide_by_zero(expression):
    with pytest.raises(ToolError):
        calculator(expression)


@pytest.mark.parametrize("expression", ["", "   ", "2 +", "abc", "hello world"])
def test_invalid_input(expression):
    with pytest.raises(ToolError):
        calculator(expression)