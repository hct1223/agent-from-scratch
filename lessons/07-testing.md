# 第 7 课：测试与扩展

## 学习目标

完成本课后，你应该能够：

1. 使用假模型测试完整智能体流程。
2. 区分单元测试、循环测试和真实接口测试。
3. 按照工具边界新增一个安全工具。

## 核心概念

测试智能体时，不必每次调用真实模型。测试关心的是程序逻辑：

- 收到普通文本时是否直接结束？
- 收到工具请求时是否执行正确工具？
- 工具失败后是否把错误交回模型？
- 多个工具是否按顺序配对？
- 达到轮次上限是否回滚并终止？

`FakeModel` 按脚本依次返回预设响应，因此结果稳定、免费且可重复。

## 对应代码

打开 `tests/test_loop.py`：

- `FakeModel`
- `model_reply()`
- `test_one_tool_call_then_final_answer`
- `test_tool_error_is_returned_to_model_for_correction`
- `test_round_limit_rolls_back_partial_turn`

假模型的核心是：

```python
class FakeModel:
    def __init__(self, responses):
        self._responses = iter(responses)

    def complete(self, messages, tools):
        return next(self._responses)
```

它遵守与真实模型相同的 `complete(messages, tools)` 接口，所以 `AgentRunner` 不需要知道自己拿到的是真模型还是假模型。

## 运行方式

运行全部离线测试：

```bash
pytest -v
```

真实模型测试默认跳过。需要显式配置并启用：

```bash
AGENT_RUN_LIVE_TESTS=1 pytest tests/test_live.py -v
```

真实接口测试只验证最小冒烟路径，不应替代离线测试。

## 代码导读

测试金字塔可以理解为：

```text
         真实模型冒烟测试
                ▲
         智能体循环测试
                ▲
     工具和配置单元测试
```

越靠下的测试越多、越快、越稳定。真实模型可能变化，不应成为每项功能的主要断言来源。

## 小练习：新增词数统计工具

目标工具：

```json
{
  "name": "word_count",
  "arguments": {
    "text": "hello agent world"
  }
}
```

结果：

```json
{
  "ok": true,
  "result": {
    "count": 3
  }
}
```

先在 `tests/test_tools.py` 写失败测试：

```python
def test_word_count_returns_word_total(tmp_path: Path) -> None:
    registry = build_default_registry(tmp_path)
    result = registry_result(
        registry.execute(
            "word_count",
            {"text": "hello agent world"},
        )
    )

    assert result["ok"] is True
    assert result["result"]["count"] == 3
```

运行并确认失败：

```bash
pytest tests/test_tools.py::test_word_count_returns_word_total -v
```

在 `tools.py` 添加处理器：

```python
def word_count(arguments: Mapping[str, Any]) -> dict[str, int]:
    text = _required_string(arguments, "text")
    return {"count": len(text.split())}
```

在 `build_default_registry()` 中添加：

```python
word_count_spec = {
    "type": "function",
    "function": {
        "name": "word_count",
        "description": "统计一段文本中由空白分隔的词数。",
        "parameters": {
            "type": "object",
            "properties": {
                "text": {"type": "string"}
            },
            "required": ["text"],
            "additionalProperties": False,
        },
    },
}
```

并注册：

```python
ToolDefinition(
    name="word_count",
    spec=word_count_spec,
    handler=word_count,
),
```

最后重新运行：

```bash
pytest -v
```

## 完成检查

- 你能解释假模型为什么不会削弱循环测试价值。
- 你知道真实模型测试必须显式启用。
- 新工具同时具备说明、JSON Schema 和处理器。
- 新工具通过 `ToolRegistry.execute()` 调用，而不是绕过注册表。
- 你先写失败测试，再实现，再跑全套测试。
