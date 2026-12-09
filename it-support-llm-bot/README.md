# HelpDesk-GPT — an industry-specific LLM bot for IT support

A conversational assistant for an IT service desk, built by fine-tuning a pre-trained Hugging Face model (`Qwen/Qwen2.5-1.5B-Instruct`) with **QLoRA** on IT-support data and grounding its answers with **retrieval-augmented generation (RAG)** over a curated helpdesk knowledge base. Trains on a free Google Colab T4 GPU.

**Industry:** Technology and Information Technology (IT) — service desk / technical support

## What the bot does
- Answers employees' IT questions in plain language with numbered, step-by-step fixes (passwords & MFA, Outlook, Wi-Fi/VPN, printers, Windows/macOS, Teams/OneDrive, security incidents, hardware, access requests, ITIL process)
- Cites the knowledge-base articles it used
- Escalates to the service desk when a fix needs admin rights, repair or a security response
- Politely declines non-IT questions instead of hallucinating

## Pipeline
```
Public tickets (HF) ─┐
Curated KB (47) ─────┼─► clean · PII-mask · filter · augment ─► chat-format SFT set ─► QLoRA fine-tune (T4, ≤25 epochs)
Out-of-domain (30) ──┘                                                                       │
                                                                                             ▼
User ─► Gradio chat ─► MiniLM retrieval over KB (top-3, similarity gate) ─► fine-tuned Qwen2.5-1.5B ─► answer + sources
```

## Repository
| Path | Contents |
|---|---|
| `IT_Support_LLM_Bot.ipynb` | Main Colab notebook: data → EDA → cleaning → fine-tuning → RAG → evaluation → live Gradio demo |
| `data/it_kb.jsonl` | 47 curated IT helpdesk articles (11 categories) — training data and RAG corpus |
| `data/out_of_domain_train.jsonl` | 30 non-IT questions used to teach polite refusal |
| `data/eval_questions.jsonl` | Held-out test set: 25 paraphrased IT questions (with expected keywords and gold article) + 5 out-of-domain |
| `scripts/` | Scripts that regenerate the data files and the notebook |
| `docs/video_script.md` | Outline and live-demo plan for the presentation video |

## Data
- **[Tobi-Bueck/customer-support-tickets](https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets)** (CC BY-NC 4.0, used for non-commercial education): filtered to English and the Technical Support / IT Support / Product Support / Service Outages queues, de-duplicated, PII-masked, greetings and sign-offs stripped, length-filtered; 2,000 sampled.
- **Curated knowledge base** of 47 articles, each added with 5–6 augmented phrasings (casual, terse, urgent, typo).
- **30 out-of-domain prompts** paired with a fixed refusal.

## Model & training
- Base (GPU mode): `Qwen/Qwen2.5-1.5B-Instruct` loaded in 4-bit NF4 (bitsandbytes)
- Base (CPU mode): `HuggingFaceTB/SmolLM2-135M-Instruct` in fp32
- LoRA: r=16, α=32, dropout 0.05 on all attention and MLP projections (<2% of parameters trainable)
- Loss on assistant tokens only; 512-token window
- GPU: 3 epochs with early stopping (cap: 25), lr 2e-4 cosine, effective batch 16, fp16, gradient checkpointing
- CPU: 2 epochs with early stopping and a 60-minute time budget, 256-token window

## Evaluation
Base model vs fine-tuned vs fine-tuned + RAG on the held-out set: keyword coverage, semantic similarity to the gold article, retrieval Hit@1/Hit@3/MRR, out-of-domain refusal rate and latency. Results are written to `outputs/eval_results-<model>.csv` when the notebook runs.

## How to run
1. Upload this folder to Google Drive (or push to GitHub).
2. Open `IT_Support_LLM_Bot.ipynb` in Colab and pick **Runtime → T4 GPU**.
3. Set `PROJECT_DIR` (Drive) or `REPO_URL` (GitHub) in the setup cell and choose **Run all**. Training takes about 45–60 minutes on a GPU.

**No GPU?** The notebook detects this and switches to **CPU mode**: `SmolLM2-135M-Instruct` with LoRA in fp32, 300 tickets, 256-token window, 2 epochs and a 60-minute training time budget. Answers are less fluent, so the retrieval layer carries more of the factual load.

**Kaggle (free GPU):** upload this folder as a private dataset, create a notebook, attach the dataset with *Add Input*, set *Accelerator → GPU T4 x2 or P100* and turn *Internet* on (needs a phone-verified account). The notebook finds the data automatically and writes outputs to `/kaggle/working/outputs`.
4. **If the session disconnects**, choose Run all again: training resumes from the last checkpoint saved to Drive, and once the adapter is saved, training and evaluation are skipped and load in seconds.
5. The last cell starts the Gradio chat with a public link for the live demo.

## Limitations
The ticket dataset is synthetic and the KB is generic rather than tied to one organisation; the bot advises but cannot take actions (reset passwords, open tickets); automatic metrics are proxies for human judgement.
