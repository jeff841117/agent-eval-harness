"""JSON Schema 的精簡子集：只支援評測需要的關鍵字，不引入外部套件。

`check_schema` 檢查 schema 本身只用了支援的關鍵字（載入資料集時就擋掉，避免評分時被默默忽略）；
`validate` 回傳實例違反的項目清單，空清單代表合規。
"""

from __future__ import annotations

import re
from typing import Any

TYPE_NAMES = frozenset({"object", "array", "string", "integer", "number", "boolean", "null"})

# 每個關鍵字可出現在哪些 type 下；None 代表任何 type 都可用。
SUPPORTED_KEYWORDS: dict[str, frozenset[str] | None] = {
    "type": None,
    "enum": None,
    "description": None,
    "title": None,
    "properties": frozenset({"object"}),
    "required": frozenset({"object"}),
    "additionalProperties": frozenset({"object"}),
    "items": frozenset({"array"}),
    "minItems": frozenset({"array"}),
    "maxItems": frozenset({"array"}),
    "minLength": frozenset({"string"}),
    "maxLength": frozenset({"string"}),
    "pattern": frozenset({"string"}),
    "minimum": frozenset({"integer", "number"}),
    "maximum": frozenset({"integer", "number"}),
}


def check_schema(schema: Any, path: str = "$") -> list[str]:
    """回傳 schema 本身的問題；空清單代表 schema 可被 `validate` 完整執行。"""
    if not isinstance(schema, dict):
        return [f"{path}: schema 必須是 object"]
    errors: list[str] = []
    schema_type = schema.get("type")
    if schema_type not in TYPE_NAMES:
        return [f"{path}: 必須宣告 type，且為 {sorted(TYPE_NAMES)} 之一"]

    for key, allowed_types in SUPPORTED_KEYWORDS.items():
        if key in schema and allowed_types is not None and schema_type not in allowed_types:
            errors.append(f"{path}: 關鍵字 {key!r} 不適用於 type {schema_type!r}")
    unknown = sorted(set(schema) - set(SUPPORTED_KEYWORDS))
    if unknown:
        errors.append(f"{path}: 不支援的關鍵字 {unknown}")

    if "enum" in schema and (not isinstance(schema["enum"], list) or not schema["enum"]):
        errors.append(f"{path}.enum: 必須是非空陣列")

    if schema_type == "object":
        props = schema.get("properties", {})
        if not isinstance(props, dict):
            errors.append(f"{path}.properties: 必須是 object")
            props = {}
        for name, sub in props.items():
            errors.extend(check_schema(sub, f"{path}.properties.{name}"))
        required = schema.get("required", [])
        if not isinstance(required, list) or not all(isinstance(r, str) for r in required):
            errors.append(f"{path}.required: 必須是字串陣列")
        else:
            missing = [r for r in required if r not in props]
            if missing:
                errors.append(f"{path}.required: {missing} 未在 properties 中定義")
        if not isinstance(schema.get("additionalProperties", True), bool):
            errors.append(f"{path}.additionalProperties: 只支援布林值")

    if schema_type == "array":
        if "items" in schema:
            errors.extend(check_schema(schema["items"], f"{path}.items"))
        for key in ("minItems", "maxItems"):
            if key in schema and not _is_non_negative_int(schema[key]):
                errors.append(f"{path}.{key}: 必須是非負整數")

    if schema_type == "string":
        for key in ("minLength", "maxLength"):
            if key in schema and not _is_non_negative_int(schema[key]):
                errors.append(f"{path}.{key}: 必須是非負整數")
        if "pattern" in schema:
            try:
                re.compile(schema["pattern"])
            except (re.error, TypeError) as exc:
                errors.append(f"{path}.pattern: 不是合法的正規表示式（{exc}）")

    if schema_type in ("integer", "number"):
        for key in ("minimum", "maximum"):
            if key in schema and not _is_number(schema[key]):
                errors.append(f"{path}.{key}: 必須是數字")

    return errors


def validate(instance: Any, schema: dict[str, Any], path: str = "$") -> list[str]:
    """回傳 instance 違反 schema 的項目；schema 須先通過 `check_schema`。"""
    errors: list[str] = []
    expected = schema["type"]
    if not _matches_type(instance, expected):
        return [f"{path}: 型別應為 {expected}，實際為 {_type_name(instance)}"]

    if "enum" in schema and instance not in schema["enum"]:
        errors.append(f"{path}: 值 {instance!r} 不在允許清單 {schema['enum']}")

    if expected == "object":
        props: dict[str, Any] = schema.get("properties", {})
        for name in schema.get("required", []):
            if name not in instance:
                errors.append(f"{path}: 缺少必要欄位 {name!r}")
        for name, value in instance.items():
            if name in props:
                errors.extend(validate(value, props[name], f"{path}.{name}"))
            elif schema.get("additionalProperties", True) is False:
                errors.append(f"{path}: 不允許的額外欄位 {name!r}")

    elif expected == "array":
        if "minItems" in schema and len(instance) < schema["minItems"]:
            errors.append(f"{path}: 至少需要 {schema['minItems']} 筆，實際 {len(instance)} 筆")
        if "maxItems" in schema and len(instance) > schema["maxItems"]:
            errors.append(f"{path}: 最多 {schema['maxItems']} 筆，實際 {len(instance)} 筆")
        if "items" in schema:
            for index, item in enumerate(instance):
                errors.extend(validate(item, schema["items"], f"{path}[{index}]"))

    elif expected == "string":
        if "minLength" in schema and len(instance) < schema["minLength"]:
            errors.append(f"{path}: 長度至少 {schema['minLength']}")
        if "maxLength" in schema and len(instance) > schema["maxLength"]:
            errors.append(f"{path}: 長度最多 {schema['maxLength']}")
        if "pattern" in schema and re.search(schema["pattern"], instance) is None:
            errors.append(f"{path}: 不符合格式 {schema['pattern']!r}")

    elif expected in ("integer", "number"):
        if "minimum" in schema and instance < schema["minimum"]:
            errors.append(f"{path}: 不可小於 {schema['minimum']}")
        if "maximum" in schema and instance > schema["maximum"]:
            errors.append(f"{path}: 不可大於 {schema['maximum']}")

    return errors


def _matches_type(value: Any, type_name: str) -> bool:
    # bool 是 int 的子類別，必須先排除，否則 true 會被當成 integer。
    if type_name == "boolean":
        return isinstance(value, bool)
    if isinstance(value, bool):
        return False
    return {
        "object": isinstance(value, dict),
        "array": isinstance(value, list),
        "string": isinstance(value, str),
        "integer": isinstance(value, int),
        "number": isinstance(value, int | float),
        "null": value is None,
    }[type_name]


def _type_name(value: Any) -> str:
    for name in ("boolean", "null", "integer", "number", "string", "array", "object"):
        if _matches_type(value, name):
            return name
    return type(value).__name__


def _is_non_negative_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _is_number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)
