from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_env_example_contains_only_empty_future_names() -> None:
    lines = [
        line.strip()
        for line in (ROOT / ".env.example").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    assert lines == [
        "LLM_BASE_URL=",
        "LLM_API_KEY=",
        "LLM_MODEL=",
        "TELEGRAM_BOT_TOKEN=",
        "TELEGRAM_CHAT_ID=",
        "GOOGLE_SHEETS_ID=",
        "GOOGLE_SERVICE_ACCOUNT_FILE=",
    ]
    assert not (ROOT / ".env").exists()


def test_project_files_do_not_embed_real_tokens_or_contacts() -> None:
    files = [ROOT / "README.md", ROOT / "CLAUDE.md", ROOT / ".env.example"]
    files.extend((ROOT / "src").rglob("*.py"))
    files.extend((ROOT / "knowledge_base").glob("*.md"))
    files.extend((ROOT / "demo_data").glob("*.json"))
    files.extend((ROOT / "n8n").glob("*.json"))
    needles = ["ghp_", "gho_", "sk-proj-", "BEGIN PRIVATE KEY", "+7 (", "8 (912)"]
    for path in files:
        text = path.read_text(encoding="utf-8")
        for needle in needles:
            assert needle not in text, f"{path}: найден запрещённый маркер {needle}"
    assert len(files) >= 15


def test_every_knowledge_document_is_marked_synthetic() -> None:
    docs = sorted((ROOT / "knowledge_base").glob("*.md"))
    assert len(docs) == 6
    for path in docs:
        text = path.read_text(encoding="utf-8")
        assert text.startswith("# ")
        assert "Синтетический регламент для демонстрационной базы знаний" in text


def test_n8n_workflow_is_valid_linear_template() -> None:
    workflow = json.loads((ROOT / "n8n" / "workflow.json").read_text(encoding="utf-8"))
    assert workflow["name"].startswith("Ops Brief Assistant")
    assert workflow["active"] is False
    assert workflow["settings"] == {"executionOrder": "v1"}
    nodes = workflow["nodes"]
    names = [node["name"] for node in nodes]
    assert len(names) == len(set(names)) == 6
    expected_types = {
        "n8n-nodes-base.webhook",
        "n8n-nodes-base.code",
        "n8n-nodes-base.httpRequest",
        "n8n-nodes-base.telegram",
        "n8n-nodes-base.googleSheets",
    }
    assert {node["type"] for node in nodes} == expected_types
    assert all(node["id"] for node in nodes)
    assert all("credentials" not in node for node in nodes)  # никаких встроенных ключей

    connections = workflow["connections"]
    assert set(connections) == set(names[:-1])
    for source, outputs in connections.items():
        assert source in names
        targets = outputs["main"][0]
        assert len(targets) == 1 and targets[0]["type"] == "main" and targets[0]["index"] == 0
        assert targets[0]["node"] in names
    chain = [names[0]]
    while chain[-1] in connections:
        chain.append(connections[chain[-1]]["main"][0][0]["node"])
    assert chain == names

    webhook = nodes[0]["parameters"]
    assert webhook["httpMethod"] == "POST" and webhook["path"] == "ops-brief-ask"
    http_node = next(node for node in nodes if node["type"] == "n8n-nodes-base.httpRequest")
    assert http_node["parameters"]["url"] == "http://127.0.0.1:8000/ask"
    assert "query" in http_node["parameters"]["jsonBody"]
    sheets = next(node for node in nodes if node["type"] == "n8n-nodes-base.googleSheets")
    assert sheets["parameters"]["documentId"]["value"] == "REPLACE_WITH_GOOGLE_SHEETS_ID"
    assert sheets["parameters"]["sheetName"]["value"] == "ops_assistant_log"
    assert "escalate_to_human" in sheets["parameters"]["columns"]["value"]
    code_blocks = [
        node["parameters"]["jsCode"] for node in nodes if node["type"] == "n8n-nodes-base.code"
    ]
    assert len(code_blocks) == 2
    assert "Поле query обязательно" in code_blocks[0]
    assert "НУЖЕН ОПЕРАТОР" in code_blocks[1] and "АВТООТВЕТ" in code_blocks[1]


def test_demo_queries_include_grounded_and_escalated_cases() -> None:
    payload = json.loads(
        (ROOT / "demo_data" / "assistant_queries.json").read_text(encoding="utf-8")
    )
    assert len(payload["queries"]) == 8
    texts = " ".join(item["text"].lower() for item in payload["queries"])
    assert "травме" in texts and "без согласования" in texts and "погода" in texts
    ids = [item["query_id"] for item in payload["queries"]]
    assert ids == [f"Q-{index:03d}" for index in range(1, 9)]
