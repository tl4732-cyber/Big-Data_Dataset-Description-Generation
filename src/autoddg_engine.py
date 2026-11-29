"""Turn the Spark profile into a search-focused and a user-focused description."""

from __future__ import annotations

import csv
import io
import json
import os

from src.config import (
    GEMINI_MODEL,
    LLM_PROVIDER,
    LOCAL_LLM_BASE_URL,
    LOCAL_LLM_MODEL,
    OPENAI_MODEL,
    PROCESSED,
    read_json,
    write_json,
)

def _schema_csv(profile: dict) -> str:
    """Provide SDK CSV input without sending raw records to the model."""
    names = [column["name"] for column in profile.get("columns", []) if column.get("name")]
    if not names:
        raise ValueError("The Spark profile must contain column names for AutoDDG.")
    output = io.StringIO(newline="")
    csv.writer(output).writerow(names)
    return output.getvalue()


def _clean_json_str(raw: str) -> str:
    raw = raw.strip()
    if raw.startswith("```"):
        lines = raw.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        raw = "\n".join(lines).strip()
    return raw


def _resolve_llm(provider: str | None = None, model: str | None = None):
    prov = (provider or os.getenv("LLM_PROVIDER", LLM_PROVIDER)).lower()
    from openai import OpenAI

    if prov == "gemini":
        gemini_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not gemini_key:
            raise RuntimeError(
                "GEMINI_API_KEY (or GOOGLE_API_KEY) is missing. "
                "Copy .env.example to .env, set GEMINI_API_KEY, and restart the kernel."
            )
        resolved_model = model or os.getenv("GEMINI_MODEL", GEMINI_MODEL)
        client = OpenAI(
            api_key=gemini_key,
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        )
        return client, resolved_model, "gemini"

    elif prov == "local":
        base_url = os.getenv("LOCAL_LLM_BASE_URL", LOCAL_LLM_BASE_URL)
        api_key = os.getenv("LOCAL_LLM_API_KEY", "ollama")
        resolved_model = model or os.getenv("LOCAL_LLM_MODEL", LOCAL_LLM_MODEL)
        client = OpenAI(base_url=base_url, api_key=api_key)
        return client, resolved_model, "local"

    elif prov == "openai":
        openai_key = os.getenv("OPENAI_API_KEY")
        if not openai_key:
            raise RuntimeError(
                "OPENAI_API_KEY is missing. "
                "Copy .env.example to .env, set OPENAI_API_KEY (or use LLM_PROVIDER='gemini'), and restart the kernel."
            )
        resolved_model = model or os.getenv("OPENAI_MODEL", OPENAI_MODEL)
        client = OpenAI(api_key=openai_key)
        return client, resolved_model, "openai"

    else:
        raise ValueError(
            f"Unsupported LLM provider: '{prov}'. Supported options are: 'gemini', 'local', 'openai'."
        )


def _client(provider: str | None = None):
    client, _, _ = _resolve_llm(provider)
    return client


def load_profile(path=None) -> dict:
    path = path or (PROCESSED / "content_profile.json")
    if not path.exists():
        raise FileNotFoundError(f"{path.name} is missing. Build the Spark profile first.")
    return read_json(path)


def _write_descriptions(artifact: dict, output_path) -> dict:
    write_json(output_path, artifact)
    text_path = output_path.with_suffix(".txt")
    text_path.write_text(
        "SEARCH-FOCUSED DESCRIPTION\n\n"
        + artifact["sfd"]
        + "\n\nUSER-FOCUSED DESCRIPTION\n\n"
        + artifact["ufd"]
        + "\n"
    )
    artifact["path"] = str(output_path)
    return artifact


def generate_descriptions(
    profile: dict | None = None,
    model: str | None = None,
    provider: str | None = None,
    output_path=None,
) -> dict:
    profile = profile or load_profile()
    output_path = output_path or (PROCESSED / "autoddg_descriptions.json")
    from autoddg import AutoDDG

    client, resolved_model, resolved_provider = _resolve_llm(provider, model)
    pipeline = AutoDDG(client=client, model_name=resolved_model, description_words=150)
    profile_text = json.dumps(profile, indent=2, default=str)
    instructions = (
        "The CSV contains column names only, not example records. Use only facts "
        "in the Spark profile. Do not invent values, statistics, or coverage. "
        "If is_sample is true, explicitly limit coverage to the sample window. "
        "Explain the row, coverage, join key, and a supported use in two paragraphs."
    )
    _, ufd = pipeline.describe_dataset(
        dataset_sample=_schema_csv(profile),
        dataset_profile=profile_text + "\n\n" + instructions,
        use_profile=True,
    )
    if not isinstance(ufd, str) or not ufd.strip():
        raise RuntimeError("AutoDDG returned an empty user-focused description.")
    search_context = (
        "Use only facts supported by the following Spark profile; do not invent "
        "categories, columns, statistics, or coverage. Include relevant dataset "
        "name, source ID, columns and join keys. For a sample, preserve its coverage limit.\n"
        + profile_text
    )
    _, sfd = pipeline.expand_description_for_search(ufd, search_context)
    if not isinstance(sfd, str) or not sfd.strip():
        raise RuntimeError("AutoDDG returned an empty search-focused description.")
    artifact = {
        "provider": resolved_provider,
        "model": resolved_model,
        "dataset_name": profile.get("dataset_name"),
        "dataset_id": profile.get("source_dataset_id"),
        "sfd": sfd.strip(),
        "ufd": ufd.strip(),
        "generator": "autoddg",
    }
    return _write_descriptions(artifact, output_path)


def judge_description(
    profile: dict | None = None,
    descriptions: dict | None = None,
    model: str | None = None,
    provider: str | None = None,
    human_text: str | None = None,
    label: str = "generated",
    output_path=None,
) -> dict:
    profile = profile or load_profile()
    if human_text is None and descriptions is None:
        path = PROCESSED / "autoddg_descriptions.json"
        if not path.exists():
            raise FileNotFoundError("autoddg_descriptions.json is missing. Generate descriptions first.")
        descriptions = read_json(path)
    described = (
        {"kind": "human_portal", "text": human_text}
        if human_text is not None
        else {"kind": "generated", "sfd": descriptions.get("sfd"), "ufd": descriptions.get("ufd")}
    )
    prompt = {
        "instructions": (
            "Score the description against the profile. Use only the profile as ground truth. "
            "Return JSON with integer scores faithfulness, completeness, and searchability from 1 to 5, "
            "plus unsupported_claims (array of strings), missing_elements (array of strings), and rationale."
        ),
        "rubric": {
            "faithfulness": "5 means every concrete claim is supported by the profile. 1 means invented numbers or columns.",
            "completeness": "5 means the grain, coverage, join keys, and main columns are present.",
            "searchability": "5 means a query using this dataset's topics, places, or column names would match this text.",
        },
        "profile": profile,
        "description": described,
    }
    client, resolved_model, resolved_provider = _resolve_llm(provider, model)
    response = client.chat.completions.create(
        model=resolved_model,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[{"role": "user", "content": json.dumps(prompt)}],
    )
    raw = response.choices[0].message.content or "{}"
    parsed = json.loads(_clean_json_str(raw))
    artifact = {
        "provider": resolved_provider,
        "model": resolved_model,
        "label": label,
        "dataset_id": profile.get("source_dataset_id"),
        "dataset_name": profile.get("dataset_name"),
        "scores": parsed,
    }
    write_json(output_path or (PROCESSED / "eval_judge.json"), artifact)
    return artifact


def human_description(dataset_id: str) -> str:
    catalog = read_json(PROCESSED / "catalog.json")["datasets"]
    match = next((row for row in catalog if row.get("id") == dataset_id), None)
    if not match or not match.get("human_description"):
        raise FileNotFoundError(f"No human description for {dataset_id} in catalog.json")
    return match["human_description"]


def score_against_baseline(
    profile: dict,
    generated: dict,
    human_text: str,
    stem: str,
    model: str | None = None,
    provider: str | None = None,
) -> dict:
    """Score generated SFD/UFD and the human portal text against the same Spark profile."""
    generated_judgment = judge_description(
        profile,
        generated,
        model=model,
        provider=provider,
        label="generated",
        output_path=PROCESSED / f"eval_judge_{stem}_generated.json",
    )
    human_judgment = judge_description(
        profile,
        human_text=human_text,
        model=model,
        provider=provider,
        label="human",
        output_path=PROCESSED / f"eval_judge_{stem}_human.json",
    )
    return {
        "dataset_id": profile.get("source_dataset_id"),
        "dataset_name": profile.get("dataset_name"),
        "generated": generated_judgment["scores"],
        "human": human_judgment["scores"],
    }


def write_scorecard(rows: list[dict]) -> dict:
    flat = []
    for row in rows:
        for kind in ("generated", "human"):
            scores = row[kind]
            flat.append(
                {
                    "dataset": row["dataset_name"],
                    "dataset_id": row["dataset_id"],
                    "text": kind,
                    "faithfulness": scores.get("faithfulness"),
                    "completeness": scores.get("completeness"),
                    "searchability": scores.get("searchability"),
                }
            )
    artifact = {"rows": flat, "detail": rows}
    write_json(PROCESSED / "eval_judge_comparison.json", artifact)
    return artifact
