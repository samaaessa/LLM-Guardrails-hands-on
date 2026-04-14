# LLM Guardrails — AI TechTalk Session 2

Hands-on notebooks and reference configurations for building safe, reliable LLM systems using guardrails.

## Notebooks

### 1. [LangChain Middlewares](./LangChain%20Middlewares.ipynb)
Implements guardrails using LangChain's middleware system:
- **PII detection & masking** — redact emails, mask credit cards, block API keys
- **Human-in-the-loop** — require human approval before destructive tool calls
- **Custom before-agent guardrails** — deterministic keyword/content filtering
- **Custom after-agent guardrails** — model-based safety evaluation
- **Stacked multi-layer guardrails** — combining all of the above

### 2. [NeMo Guardrails](./Nemo%20Guardrails.ipynb)
Implements guardrails using NVIDIA's NeMo Guardrails library with config-driven Colang flows:
- **Sensitive data masking** — PII detection on input/output/retrieval using Presidio
- **Topic control** — keep the LLM on-domain using a dedicated NIM model
- **Jailbreak protection** — model-based and heuristic jailbreak detection
- **Hallucination & fact-checking** — custom RAG output rail with `self_check_facts`
- **Agent middleware** — `GuardrailsMiddleware` integrated directly into LangChain agents

## Setup

### 1. Clone the repo
```bash
git clone <repo-url>
cd <repo-folder>
```

### 2. Install dependencies
```bash
pip install langchain langgraph langchain-openai nemoguardrails[nvidia] \
            presidio-analyzer presidio-anonymizer python-dotenv
python -m spacy download en_core_web_lg
```

### 3. Configure environment variables
```bash
cp .env.example .env
```
Then fill in your keys in `.env`:

| Variable | Required for |
|---|---|
| `OPENAI_API_KEY` | Both notebooks |
| `NVIDIA_API_KEY` | NeMo jailbreak detection (model-based) |
| `TOGETHER_API_KEY` | NeMo notebook — optional demo cells |

### 4. NeMo configuration files
Two config folders are included:

| Folder | Used for |
|---|---|
| [`config/`](./config/) | PII masking, topic control, jailbreak detection |
| [`config2/`](./config2/) | RAG hallucination / fact-checking with custom actions |

## Slide Deck
The full presentation is available as `LinkedIn-LLM-Guardrails (1).pdf` — covering the theory behind all three guardrail layers (Input, Output, Flow) and the async guardrails pattern.

## References
- [Guardrails | LangChain](https://docs.langchain.com/oss/python/langchain/guardrails)
- [NeMo Guardrails | NVIDIA](https://docs.nvidia.com/nemo/guardrails/latest/)
- [Supported LLMs | NeMo Guardrails](https://docs.nvidia.com/nemo/guardrails/latest/about/supported-llms.html)
