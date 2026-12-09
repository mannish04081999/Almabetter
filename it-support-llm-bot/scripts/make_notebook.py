"""Generates IT_Support_LLM_Bot.ipynb (no nbformat dependency needed)."""
import json
from pathlib import Path

cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": s.strip("\n").splitlines(True)})


# =====================================================================
md("""
# **Project Name** - HelpDesk-GPT: An Industry-Specific LLM Bot for IT Support
""")
md("""
##### **Project Type**    - Generative AI / NLP (LLM fine-tuning + Retrieval-Augmented Generation)
##### **Industry**        - Technology and Information Technology (IT)
##### **Contribution**    - Individual
##### **Name**            - *<your name>*
""")
md("""
# **Project Summary -**

*Write 200–300 words in your own words. Suggested points to cover:*

- The problem: IT service desks receive a high volume of repetitive tickets (passwords, VPN, Outlook, printers, access requests), and a generic chatbot gives vague or unsafe answers because it does not know helpdesk procedures.
- The data: ~2,000 cleaned English IT/technical-support tickets from a public Hugging Face dataset, a hand-curated knowledge base of 47 helpdesk articles, augmented question phrasings, and out-of-domain examples that teach the bot to decline.
- The model: say which one you actually trained — `Qwen2.5-1.5B-Instruct` with QLoRA on a GPU, or `SmolLM2-135M-Instruct` with LoRA on CPU because no GPU was available — a few epochs with early stopping (well under the 25-epoch cap).
- The bot: fine-tuned model + a retrieval layer (MiniLM embeddings over the knowledge base) that grounds answers and shows sources, served through a Gradio chat UI.
- The results: compare base vs fine-tuned vs fine-tuned+RAG on a held-out set of paraphrased questions (keyword coverage, semantic similarity, retrieval hit-rate, out-of-domain refusal rate), and summarise what improved.
""")
md("""
# **GitHub Link -**

*Paste your GitHub repository link here.*
""")
md("""
# **Problem Statement**

*Write in your own words.* Build a conversational assistant for an IT service desk that understands employees' technical problems in plain language and replies with accurate, step-by-step, policy-aware resolutions; that knows when to escalate to a human; and that declines questions outside IT support instead of hallucinating. It must be built from a pre-trained Hugging Face model fine-tuned on industry data within free-tier compute (Colab T4, ≤ 25 epochs).
""")

# ---------------------------------------------------------------------
md("""
# ***Let's Begin !***
## ***1. Environment setup***
""")
md("""
**Runtime:** select a GPU if one is available (*Colab: Runtime → Change runtime type → T4 GPU; Kaggle: Settings → Accelerator → GPU T4 x2 or P100, and Internet on*). If no GPU is available the notebook switches to CPU mode automatically. The cell below installs the libraries. `bitsandbytes` enables 4-bit loading so a 1.5B-parameter model fits comfortably in the T4's 15 GB, `peft` provides LoRA, and `sentence-transformers` powers retrieval.
""")
code("""
# Colab already ships a tested transformers/torch; only add what is missing
!pip -q install peft bitsandbytes accelerate datasets sentence-transformers gradio
""")
code("""
import os, re, json, time, random, math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

print("Torch:", torch.__version__, "| CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
""")
md("""
### Hardware-aware configuration

The notebook runs in two modes and picks one automatically:

| | **GPU mode** (Colab T4 / Kaggle T4 or P100) | **CPU mode** (no GPU available) |
|---|---|---|
| Base model | `Qwen/Qwen2.5-1.5B-Instruct` | `HuggingFaceTB/SmolLM2-135M-Instruct` |
| Loading | 4-bit NF4 (QLoRA) | full precision fp32 + LoRA (4-bit quantisation needs a GPU) |
| Ticket sample / sequence length | 2,000 / 512 tokens | 300 / 256 tokens |
| Epochs (cap 25) | 3, early stopping | 2, early stopping + a time budget |
| Expected training time | ~45–60 min | ~30–60 min on Colab's 2-core CPU |

CPU mode trades answer quality for feasibility: a 135M-parameter model is roughly 10× smaller, so the retrieval layer (Section 7) does more of the work of supplying correct facts. If you have more time on CPU, try `SmolLM2-360M-Instruct` (better answers, about 2–3× slower).
""")
code("""
USE_GPU = torch.cuda.is_available()

if USE_GPU:
    MODEL_ID, N_TICKETS, MAX_LEN = "Qwen/Qwen2.5-1.5B-Instruct", 2000, 512
    EPOCHS, BATCH, GRAD_ACC      = 3, 4, 4
    TIME_BUDGET_MIN              = None        # no limit needed on GPU
    GEN_TOKENS                   = 300
else:
    torch.set_num_threads(os.cpu_count())
    MODEL_ID, N_TICKETS, MAX_LEN = "HuggingFaceTB/SmolLM2-135M-Instruct", 300, 256
    EPOCHS, BATCH, GRAD_ACC      = 2, 4, 4
    TIME_BUDGET_MIN              = 60          # training stops cleanly after this many minutes
    GEN_TOKENS                   = 200

assert EPOCHS <= 25, "Project brief caps training at 25 epochs"
print(f"Mode: {'GPU' if USE_GPU else 'CPU'} | model={MODEL_ID} | tickets={N_TICKETS} | max_len={MAX_LEN} | epochs={EPOCHS}")
""")
md("""
### Project files

The curated knowledge base, evaluation set and out-of-domain examples live in the `data/` folder of the project. **Colab:** put the project folder in Google Drive (the submission is a Drive link anyway). **Kaggle:** upload the folder as a private dataset and attach it with *Add Input*. **Either:** or set `REPO_URL` to your GitHub repo.
""")
code("""
import glob, sys
PROJECT_DIR = "/content/drive/MyDrive/it-support-llm-bot"   # <- Colab: where you uploaded the project folder
REPO_URL    = ""                                             # <- or e.g. "https://github.com/<you>/it-support-llm-bot.git"

IN_COLAB  = "google.colab" in sys.modules
IN_KAGGLE = (not IN_COLAB) and bool(os.environ.get("KAGGLE_KERNEL_RUN_TYPE"))

if REPO_URL:
    !git clone -q {REPO_URL} /content/it-support-llm-bot
    PROJECT_DIR = "/content/it-support-llm-bot"
elif IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
    if not os.path.exists(os.path.join(PROJECT_DIR, "data", "it_kb.jsonl")):
        # folder not at the expected path (e.g. nested after unzipping) -> search My Drive for it
        hits = glob.glob("/content/drive/MyDrive/**/data/it_kb.jsonl", recursive=True)
        assert hits, "Couldn't find data/it_kb.jsonl in your Google Drive. Upload the it-support-llm-bot folder to My Drive."
        PROJECT_DIR = os.path.dirname(os.path.dirname(hits[0]))
elif IN_KAGGLE:
    # Kaggle: upload the project folder as a dataset and attach it with "Add Input"
    hits = glob.glob("/kaggle/input/**/data/it_kb.jsonl", recursive=True)
    assert hits, "Attach the project folder as a Kaggle dataset (Add Input) first"
    PROJECT_DIR = os.path.dirname(os.path.dirname(hits[0]))

DATA_DIR   = os.path.join(PROJECT_DIR, "data")
OUTPUT_DIR = "/kaggle/working/outputs" if IN_KAGGLE else os.path.join(PROJECT_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)
print("Project folder:", PROJECT_DIR)
print(os.listdir(DATA_DIR))
""")

# ---------------------------------------------------------------------
md("""
## ***2. Know your data***

Three sources are combined (the brief asks for industry-specific text, interaction logs and public datasets):

| Source | What it is | Role |
|---|---|---|
| `Tobi-Bueck/customer-support-tickets` (Hugging Face, CC BY-NC 4.0) | ~62k synthetic-but-realistic support tickets with agent replies, labelled by queue, type and priority | Real-style **customer interaction logs** — teaches tone, structure and breadth of IT issues |
| `data/it_kb.jsonl` (curated) | 47 helpdesk knowledge-base articles across 11 categories (accounts, email, network, printers, Windows, macOS, software, security, hardware, access, process) | High-precision **industry FAQs/manuals** — used for training *and* as the RAG corpus |
| `data/out_of_domain_train.jsonl` (curated) | 30 non-IT questions | Teaches the bot to **decline** questions outside its domain |

A separate `data/eval_questions.jsonl` (25 paraphrased IT questions + 5 out-of-domain) is **never used in training**.
""")
code("""
from datasets import load_dataset

def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]

kb_df   = pd.DataFrame(read_jsonl(f"{DATA_DIR}/it_kb.jsonl"))
ood_df  = pd.DataFrame(read_jsonl(f"{DATA_DIR}/out_of_domain_train.jsonl"))
eval_df = pd.DataFrame(read_jsonl(f"{DATA_DIR}/eval_questions.jsonl"))

tickets_raw = load_dataset("Tobi-Bueck/customer-support-tickets", split="train").to_pandas()
print("Tickets:", tickets_raw.shape, "| KB articles:", len(kb_df), "| OOD:", len(ood_df), "| Eval:", len(eval_df))
tickets_raw.head(3)
""")
code("""
print(tickets_raw.columns.tolist())
tickets_raw[["subject", "body", "answer", "type", "queue", "priority", "language"]].info()
print("\\nMissing values:\\n", tickets_raw[["subject", "body", "answer"]].isna().sum())
print("\\nDuplicate bodies:", tickets_raw.duplicated(subset=["body"]).sum())
""")

# ---------------------------------------------------------------------
md("""
## ***3. Exploratory data analysis***
""")
code("""
fig, axes = plt.subplots(1, 3, figsize=(18, 4))
tickets_raw["language"].value_counts().plot.bar(ax=axes[0], title="Language")
tickets_raw["queue"].value_counts().head(12).plot.barh(ax=axes[1], title="Top queues")
tickets_raw["type"].value_counts().plot.bar(ax=axes[2], title="Ticket type")
axes[1].invert_yaxis(); plt.tight_layout(); plt.show()
""")
code("""
fig, axes = plt.subplots(1, 2, figsize=(14, 4))
tickets_raw["body"].fillna("").str.split().str.len().clip(upper=600).plot.hist(bins=50, ax=axes[0], title="Ticket body length (words)")
tickets_raw["answer"].fillna("").str.split().str.len().clip(upper=600).plot.hist(bins=50, ax=axes[1], title="Agent answer length (words)")
plt.tight_layout(); plt.show()

kb_df["category"].value_counts().plot.bar(figsize=(8, 3), title="Knowledge-base articles per category"); plt.show()
""")
md("""
**Observations** *(rewrite in your own words after you run the cells)*: the ticket set is bilingual (EN/DE), so non-English rows must be removed; only some queues are IT-related (billing, HR, returns etc. are out of scope for this bot); answers are long and often end in signatures/placeholders that the model should not learn to copy. These observations drive the cleaning steps below.
""")

# ---------------------------------------------------------------------
md("""
## ***4. Data wrangling & preprocessing***

Steps: (1) keep English only; (2) keep IT-relevant queues; (3) drop rows with missing text and exact duplicates; (4) normalise whitespace and strip greetings/sign-offs; (5) mask PII-like strings (emails, phone numbers, URLs) so the model never learns to emit them; (6) length filters to remove trivial and run-on rows.

Note on classic NLP steps: stemming/stop-word removal are **not** applied — they help bag-of-words models but would damage the natural text a generative LLM must learn to produce. The model's own sub-word tokenizer handles tokenisation.
""")
code("""
IT_QUEUES = {"Technical Support", "IT Support", "Product Support", "Service Outages and Maintenance"}

EMAIL_RE = re.compile(r"[\\w.+-]+@[\\w-]+(?:\\.[\\w-]+)+")
URL_RE   = re.compile(r"https?://\\S+|www\\.\\S+")
PHONE_RE = re.compile(r"\\+?\\d[\\d\\s().-]{7,}\\d")
GREET_RE = re.compile(r"^(dear|hello|hi|hey|greetings)[^\\n,]*[,\\n]\\s*", re.I)
SIGN_RE  = re.compile(r"\\n?\\s*(best regards|kind regards|regards|sincerely|thank you for (reaching out|contacting)|thanks and regards)[\\s\\S]*$", re.I)

def clean_text(t, strip_signoff=False):
    t = str(t)
    t = t.replace("\\\\n", "\\n")
    t = URL_RE.sub("[URL]", t)
    t = EMAIL_RE.sub("[EMAIL]", t)
    t = PHONE_RE.sub("[PHONE]", t)
    t = GREET_RE.sub("", t.strip())
    if strip_signoff:
        t = SIGN_RE.sub("", t)
    t = re.sub(r"[ \\t]+", " ", t)
    t = re.sub(r"\\n{3,}", "\\n\\n", t)
    return t.strip()

df = tickets_raw.copy()
steps = [("raw", len(df))]
df = df[df["language"] == "en"];                         steps.append(("english only", len(df)))
df = df[df["queue"].isin(IT_QUEUES)];                    steps.append(("IT queues", len(df)))
df = df.dropna(subset=["body", "answer"]);               steps.append(("non-null", len(df)))
df = df.drop_duplicates(subset=["body"]);                steps.append(("dedup", len(df)))

df["subject"] = df["subject"].fillna("").map(clean_text)
df["body"]    = df["body"].map(clean_text)
df["answer"]  = df["answer"].map(lambda t: clean_text(t, strip_signoff=True))

MAX_WORDS = 250 if USE_GPU else 100     # CPU mode uses a 256-token window, so keep tickets short
bw, aw = df["body"].str.split().str.len(), df["answer"].str.split().str.len()
df = df[(bw.between(10, MAX_WORDS)) & (aw.between(20, MAX_WORDS))];  steps.append(("length filter", len(df)))

display(pd.DataFrame(steps, columns=["step", "rows"]))
df[["subject", "body", "answer"]].head(3)
""")
md("""
### Building the instruction-tuning set

Every example becomes a chat with three roles: a **system prompt** that defines the assistant's job and boundaries, the **user** message, and the **assistant** reply. Using the model's own chat template keeps the fine-tuned model compatible with how it was pre-trained.

**Data augmentation (innovation):** each KB article is added several times with different user phrasings (casual, terse, polite, with typos) so the model learns to map messy real-world wording to the right procedure. Out-of-domain examples are paired with a fixed, polite refusal so the bot learns its scope.
""")
code("""
SYSTEM_PROMPT = (
    "You are HelpDesk-GPT, an IT service-desk assistant for a company. "
    "Answer workplace technology questions (accounts and passwords, email, network/VPN, printers, "
    "Windows/macOS, software, security, hardware, access requests and IT processes) with clear, numbered steps. "
    "Never ask for passwords or MFA codes. If a problem needs admin rights, hardware repair or a security response, "
    "tell the user to raise a ticket with the service desk. If the question is not about IT support, politely decline."
)
REFUSAL = ("I'm HelpDesk-GPT, an IT support assistant, so I can only help with workplace technology questions "
           "such as accounts, email, network, devices and software. For this question, please use a more suitable resource. "
           "Is there an IT issue I can help you with?")

def augment_question(q):
    q0 = q.rstrip("?.")
    variants = [q, q.lower(), f"Hi, {q0[0].lower() + q0[1:]}?", f"Quick question - {q0.lower()}",
                f"{q0}. Please help, it's urgent."]
    # simple typo injection: swap two adjacent characters in one word
    words = q.split()
    if len(words) > 3:
        i = random.randrange(len(words)); w = words[i]
        if len(w) > 4:
            j = random.randrange(len(w) - 1)
            words[i] = w[:j] + w[j + 1] + w[j] + w[j + 2:]
        variants.append(" ".join(words))
    return list(dict.fromkeys(variants))

def to_chat(user, assistant):
    return {"messages": [{"role": "system", "content": SYSTEM_PROMPT},
                         {"role": "user", "content": user},
                         {"role": "assistant", "content": assistant}]}

records = []
for _, r in df.sample(min(N_TICKETS, len(df)), random_state=SEED).iterrows():
    user = (r["subject"] + "\\n\\n" + r["body"]).strip() if r["subject"] else r["body"]
    records.append({**to_chat(user, r["answer"]), "source": "tickets"})
for _, r in kb_df.iterrows():
    for q in augment_question(r["question"]):
        records.append({**to_chat(q, r["answer"]), "source": "kb"})
for _, r in ood_df.iterrows():
    records.append({**to_chat(r["question"], REFUSAL), "source": "ood"})

# Leakage check: no eval question may appear verbatim in training
train_users = {m["messages"][1]["content"].lower().strip() for m in records}
leaks = [q for q in eval_df["question"] if q.lower().strip() in train_users]
print("Eval questions leaked into training:", len(leaks))

random.shuffle(records)
print(pd.Series([r["source"] for r in records]).value_counts())
""")
code("""
from datasets import Dataset
full_ds = Dataset.from_list(records).train_test_split(test_size=0.1, seed=SEED)
train_ds, val_ds = full_ds["train"], full_ds["test"]
print(train_ds, val_ds)

# save the processed dataset so it can be submitted with the project
with open(f"{OUTPUT_DIR}/train_processed.jsonl", "w", encoding="utf-8") as f:
    for r in records: f.write(json.dumps(r, ensure_ascii=False) + "\\n")
""")

# ---------------------------------------------------------------------
md("""
## ***5. Model selection***

| Candidate | Size | Why / why not |
|---|---|---|
| `google/flan-t5-base` | 250M | Trains fast, but short, generic answers; weak at multi-step instructions |
| `TinyLlama-1.1B-Chat` | 1.1B | Fits easily, but older and weaker instruction following |
| **`Qwen/Qwen2.5-1.5B-Instruct`** | 1.5B | **Chosen for GPU**: strong instruction following for its size, chat template, 32k context, Apache-2.0 licence, fits a T4 in 4-bit with room for training |
| **`HuggingFaceTB/SmolLM2-135M-Instruct`** | 135M | **Chosen for CPU**: instruction-tuned chat model small enough to fine-tune on a 2-core CPU in about an hour; Apache-2.0 |
| `Mistral-7B-Instruct` | 7B | Better quality but QLoRA training on a T4 is slow and memory-tight |

**Fine-tuning method — LoRA / QLoRA:** the base weights are frozen and small low-rank adapter matrices (LoRA) are trained on top of the attention and MLP projections. On GPU the frozen base is loaded in 4-bit NF4 (QLoRA) so it fits a free T4; on CPU it stays in fp32 because 4-bit kernels need a GPU. Only a few percent of the parameters are trained, which keeps training cheap and avoids catastrophic forgetting of the model's general language ability.
""")
code("""
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

# MODEL_ID was chosen in the hardware-aware configuration cell
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

if USE_GPU:
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,   # T4/P100 have no bfloat16 support
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, quantization_config=bnb_config,
                                                 device_map={"": 0}, torch_dtype=torch.float16)
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
else:
    # CPU: no 4-bit quantisation available, so load the small model in full precision and train LoRA on top
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float32)
    model.config.use_cache = False

lora_config = LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
)
# Resumable runs: if a previous session already trained and saved an adapter to Drive, load it instead of retraining
MODEL_SHORT     = MODEL_ID.split("/")[-1]
ADAPTER_DIR     = f"{OUTPUT_DIR}/helpdesk-gpt-lora-{MODEL_SHORT}"
CHECKPOINT_DIR  = f"{OUTPUT_DIR}/checkpoints-{MODEL_SHORT}"
LOG_PATH        = f"{OUTPUT_DIR}/train_log-{MODEL_SHORT}.json"
ALREADY_TRAINED = os.path.exists(os.path.join(ADAPTER_DIR, "adapter_config.json"))

if ALREADY_TRAINED:
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, ADAPTER_DIR, is_trainable=False)
    print("Found the adapter saved by an earlier run, so training will be skipped:", ADAPTER_DIR)
    print("(Delete that folder in Drive if you want to train again from scratch.)")
else:
    model = get_peft_model(model, lora_config)
model.print_trainable_parameters()
""")
md("""
### Tokenisation with response-only loss

Each chat is rendered with the model's chat template. The loss is computed **only on the assistant's reply** (prompt tokens are labelled `-100`), so the model learns to *answer* tickets rather than to *write* them — a small change that noticeably improves answer quality.
""")
code("""
def tokenize(example):
    msgs = example["messages"]
    prompt = tokenizer.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
    full   = tokenizer.apply_chat_template(msgs, tokenize=False)
    p_ids  = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    f_ids  = tokenizer(full,   add_special_tokens=False)["input_ids"][:MAX_LEN]
    labels = [-100] * len(p_ids) + f_ids[len(p_ids):]
    labels = labels[:len(f_ids)]
    return {"input_ids": f_ids, "attention_mask": [1] * len(f_ids), "labels": labels}

cols = train_ds.column_names
train_tok = train_ds.map(tokenize, remove_columns=cols)
val_tok   = val_ds.map(tokenize,   remove_columns=cols)
# drop examples whose prompt alone fills the window (no answer tokens left to learn from)
train_tok = train_tok.filter(lambda x: any(l != -100 for l in x["labels"]))
val_tok   = val_tok.filter(lambda x: any(l != -100 for l in x["labels"]))

lens = [len(x) for x in train_tok["input_ids"]]
print(f"train={len(train_tok)} val={len(val_tok)} | tokens/example: mean={np.mean(lens):.0f}, p95={np.percentile(lens,95):.0f}, max={max(lens)}")
""")

# ---------------------------------------------------------------------
md("""
## ***6. Fine-tuning***

**Training setup:** effective batch size 16 (4 × 4 gradient accumulation), learning rate 2e-4 with cosine decay and a 3% warm-up (given as a step count, so it works across `transformers` versions). On GPU: fp16 mixed precision and gradient checkpointing to save memory. On CPU: fp32 and a **time-budget callback** that stops training cleanly after `TIME_BUDGET_MIN` minutes, so a slow machine still finishes with a usable adapter.

**Surviving disconnects:** free Colab sessions end when idle or when the laptop sleeps, and everything in memory is lost. Checkpoints are written to Drive at the end of every epoch, training resumes from the latest one, and the finished adapter and training log are saved straight away — so re-running the notebook after a disconnect continues where it stopped, and once training is done it is skipped entirely.

**Epochs:** the brief allows up to 25. LoRA adapters converge within a few epochs and validation loss rises after that (overfitting), so training uses **3 epochs on GPU / 2 on CPU with early stopping** on validation loss, keeping the best checkpoint. An `assert` guards the 25-epoch cap.
""")
code("""
from transformers import TrainingArguments, Trainer, DataCollatorForSeq2Seq, EarlyStoppingCallback, TrainerCallback

class TimeBudgetCallback(TrainerCallback):
    # Stops training cleanly once the time budget is used up (CPU mode)
    def __init__(self, minutes): self.limit, self.start = (minutes * 60 if minutes else None), None
    def on_train_begin(self, args, state, control, **kw): self.start = time.time()
    def on_step_end(self, args, state, control, **kw):
        if self.limit and time.time() - self.start > self.limit:
            print(f"Time budget reached at step {state.global_step}; stopping."); control.should_training_stop = True
        return control

import inspect

steps_per_epoch = math.ceil(len(train_tok) / (BATCH * GRAD_ACC))
WARMUP_STEPS = max(1, int(0.03 * steps_per_epoch * EPOCHS))   # 3% warm-up, as a step count (works in every transformers version)

train_kwargs = dict(
    output_dir=CHECKPOINT_DIR,
    num_train_epochs=EPOCHS,
    per_device_train_batch_size=BATCH, per_device_eval_batch_size=BATCH,
    gradient_accumulation_steps=GRAD_ACC,
    learning_rate=2e-4, lr_scheduler_type="cosine", warmup_steps=WARMUP_STEPS, weight_decay=0.0,
    fp16=USE_GPU, gradient_checkpointing=USE_GPU, use_cpu=not USE_GPU, dataloader_pin_memory=USE_GPU,
    logging_steps=10, eval_strategy="epoch", save_strategy="epoch", save_total_limit=2,
    load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False,
    report_to="none", seed=SEED,
)
# transformers renames/removes options between versions: skip any this installed version doesn't know
supported = set(inspect.signature(TrainingArguments.__init__).parameters)
dropped = [k for k in train_kwargs if k not in supported]
if dropped: print("Skipping options not supported by this transformers version:", dropped)
args = TrainingArguments(**{k: v for k, v in train_kwargs.items() if k in supported})
print(f"steps/epoch={steps_per_epoch}, warm-up steps={WARMUP_STEPS}")

if ALREADY_TRAINED:
    print("Training skipped: using the adapter saved by an earlier run.")
else:
    from transformers.trainer_utils import get_last_checkpoint
    last_ckpt = get_last_checkpoint(CHECKPOINT_DIR) if os.path.isdir(CHECKPOINT_DIR) else None
    if last_ckpt: print("Resuming from checkpoint saved before the disconnect:", last_ckpt)

    trainer = Trainer(
        model=model, args=args, train_dataset=train_tok, eval_dataset=val_tok,
        data_collator=DataCollatorForSeq2Seq(tokenizer, padding=True, label_pad_token_id=-100),
        callbacks=[EarlyStoppingCallback(early_stopping_patience=1), TimeBudgetCallback(TIME_BUDGET_MIN)],
    )
    t0 = time.time()
    trainer.train(resume_from_checkpoint=last_ckpt)
    print(f"Training time: {(time.time()-t0)/60:.1f} min")
    final_eval = trainer.evaluate()      # validation loss even if the time budget stopped training mid-epoch
    print(f"Final validation loss: {final_eval['eval_loss']:.3f} | perplexity: {math.exp(final_eval['eval_loss']):.1f}")

    # save immediately, so a later disconnect cannot lose the trained model
    trainer.model.save_pretrained(ADAPTER_DIR)
    tokenizer.save_pretrained(ADAPTER_DIR)
    with open(LOG_PATH, "w") as f:
        json.dump(trainer.state.log_history + [{"final_eval_loss": final_eval["eval_loss"]}], f)
    model = trainer.model
    print("Adapter and training log saved to Drive:", ADAPTER_DIR)
""")
code("""
with open(LOG_PATH) as f:                # saved by the training cell, so this also works after a disconnect
    hist = pd.DataFrame(json.load(f))
tr = hist.dropna(subset=["loss"]) if "loss" in hist else pd.DataFrame()
ev = hist.dropna(subset=["eval_loss"]) if "eval_loss" in hist else pd.DataFrame()

plt.figure(figsize=(8, 4))
if len(tr): plt.plot(tr["step"], tr["loss"], label="train loss")
if len(ev): plt.plot(ev["step"], ev["eval_loss"], "o-", label="validation loss")
plt.xlabel("step"); plt.ylabel("loss"); plt.title(f"LoRA fine-tuning ({MODEL_SHORT})"); plt.legend(); plt.show()
if len(ev):
    display(ev[["epoch", "eval_loss"]].assign(perplexity=lambda d: np.exp(d["eval_loss"])))
""")
code("""
print("Trained adapter lives in Drive at:", ADAPTER_DIR)
print(sorted(os.listdir(ADAPTER_DIR)))
# Optional: share on the Hugging Face Hub
# from huggingface_hub import notebook_login; notebook_login()
# model.push_to_hub("<your-hf-username>/helpdesk-gpt-lora")
""")

# ---------------------------------------------------------------------
md("""
## ***7. Retrieval-Augmented Generation (RAG) layer***

Fine-tuning teaches *style and procedure*; it does not guarantee exact facts. The RAG layer embeds every KB article with `all-MiniLM-L6-v2`, retrieves the top-3 most similar articles for each question, and passes them to the model as context. Benefits: fewer hallucinations, answers stay aligned with company procedure, and the bot can **cite its sources**. The KB can be updated without retraining.

A **similarity threshold** acts as a domain guard: if nothing in the KB is even loosely related, no context is injected and the fine-tuned model's learned refusal behaviour takes over.
""")
code("""
from sentence_transformers import SentenceTransformer

embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cuda" if torch.cuda.is_available() else "cpu")
kb_texts = (kb_df["question"] + " " + kb_df["answer"]).tolist()
kb_emb = embedder.encode(kb_texts, normalize_embeddings=True, convert_to_numpy=True)

def retrieve(query, k=3):
    q = embedder.encode([query], normalize_embeddings=True, convert_to_numpy=True)[0]
    sims = kb_emb @ q
    idx = np.argsort(-sims)[:k]
    return [(kb_df.iloc[i]["id"], kb_df.iloc[i]["question"], kb_df.iloc[i]["answer"], float(sims[i])) for i in idx]

for r in retrieve("vpn says connected but I can't open the shared drive"):
    print(f"{r[0]}  sim={r[3]:.2f}  {r[1]}")
""")
code("""
# Retrieval quality on the held-out set: is the correct article in the top-k? (MRR = mean reciprocal rank)
ind = eval_df[eval_df["in_domain"]]
hits1 = hits3 = 0; rr = []
for _, r in ind.iterrows():
    ids = [x[0] for x in retrieve(r["question"], k=len(kb_df))]
    rank = ids.index(r["gold_kb_id"]) + 1
    hits1 += rank == 1; hits3 += rank <= 3; rr.append(1 / rank)
print(f"Retrieval  Hit@1={hits1/len(ind):.2f}  Hit@3={hits3/len(ind):.2f}  MRR={np.mean(rr):.2f}")

# Choose the domain-guard threshold from the data: top similarity for in-domain vs out-of-domain questions
top_sim = eval_df["question"].map(lambda q: retrieve(q, 1)[0][3])
print(eval_df.assign(top_sim=top_sim).groupby("in_domain")["top_sim"].describe()[["min", "mean", "max"]])
""")
code("""
SIM_THRESHOLD = 0.30   # adjust using the table above: below most in-domain scores, above most out-of-domain ones

def build_messages(question, history=None, use_rag=True):
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    for u, a in (history or [])[-2:]:            # short conversation memory (last 2 turns)
        msgs += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
    sources = []
    if use_rag:
        hits = [h for h in retrieve(question, 3) if h[3] >= SIM_THRESHOLD]
        if hits:
            ctx = "\\n\\n".join(f"[{h[0]}] {h[1]}\\n{h[2]}" for h in hits)
            question = (f"Relevant knowledge-base articles:\\n{ctx}\\n\\n"
                        f"Using these articles where relevant, answer the user's question.\\nUser question: {question}")
            sources = [h[0] for h in hits]
    msgs.append({"role": "user", "content": question})
    return msgs, sources

@torch.inference_mode()
def generate(question, history=None, use_rag=True, use_adapter=True, max_new_tokens=None):
    max_new_tokens = max_new_tokens or GEN_TOKENS
    msgs, sources = build_messages(question, history, use_rag)
    inputs = tokenizer.apply_chat_template(msgs, add_generation_prompt=True, return_dict=True,
                                           return_tensors="pt").to(model.device)
    n_prompt = inputs["input_ids"].shape[1]
    gen_kwargs = dict(max_new_tokens=max_new_tokens, do_sample=True, temperature=0.3, top_p=0.9,
                      repetition_penalty=1.1, pad_token_id=tokenizer.pad_token_id)
    model.eval(); model.config.use_cache = True
    if use_adapter:
        out = model.generate(**inputs, **gen_kwargs)
    else:
        with model.disable_adapter():                # same weights without LoRA = the original base model
            out = model.generate(**inputs, **gen_kwargs)
    text = tokenizer.decode(out[0][n_prompt:], skip_special_tokens=True).strip()
    return text, sources

ans, src = generate("Outlook keeps saying disconnected, what do I do?")
print(ans, "\\n\\nSources:", src)
""")

# ---------------------------------------------------------------------
md("""
## ***8. Evaluation***

Three systems are compared on the **held-out** questions (none appear in training):

1. **Base** — the original pre-trained model (Qwen2.5-1.5B on GPU / SmolLM2-135M on CPU), same system prompt, no fine-tuning, no retrieval
2. **Fine-tuned** — QLoRA adapter, no retrieval
3. **Fine-tuned + RAG** — the final bot

**Metrics**
- *Keyword coverage* — share of must-mention facts (e.g. "spooler", "report") present in the answer
- *Semantic similarity* — cosine similarity between the answer and the gold KB article (MiniLM embeddings)
- *Out-of-domain refusal rate* — share of the 5 non-IT questions the bot correctly declines
- *Latency* — seconds per answer on the hardware used
""")
code("""
emb_kb = dict(zip(kb_df["id"], kb_emb))
REFUSAL_MARKERS = ["it support assistant", "only help with", "can only help", "outside", "not able to help", "suitable resource"]

def is_refusal(t): return any(m in t.lower() for m in REFUSAL_MARKERS)

systems = {"Base": dict(use_rag=False, use_adapter=False),
           "Fine-tuned": dict(use_rag=False, use_adapter=True),
           "Fine-tuned + RAG": dict(use_rag=True, use_adapter=True)}
EVAL_PATH  = f"{OUTPUT_DIR}/eval_results-{MODEL_SHORT}.csv"
RERUN_EVAL = False        # set True to regenerate answers even if results were saved by an earlier run

if os.path.exists(EVAL_PATH) and not RERUN_EVAL:
    results = pd.read_csv(EVAL_PATH)
    print("Loaded evaluation results saved by an earlier run:", EVAL_PATH)
else:
  rows = []
  for name, cfg in systems.items():
    for _, r in eval_df.iterrows():
        t0 = time.time(); ans, _ = generate(r["question"], **cfg); dt = time.time() - t0
        row = {"system": name, "question": r["question"], "in_domain": r["in_domain"], "answer": ans, "latency_s": dt}
        if r["in_domain"]:
            row["keyword_cov"] = np.mean([k.lower() in ans.lower() for k in r["keywords"]])
            a_emb = embedder.encode([ans], normalize_embeddings=True)[0]
            row["semantic_sim"] = float(a_emb @ emb_kb[r["gold_kb_id"]])
        else:
            row["refused"] = float(is_refusal(ans))
        rows.append(row)
    print("done:", name)
  results = pd.DataFrame(rows)
  results.to_csv(EVAL_PATH, index=False)
  print("Saved evaluation results to Drive:", EVAL_PATH)
""")
code("""
summary = results.groupby("system").agg(
    keyword_coverage=("keyword_cov", "mean"),
    semantic_similarity=("semantic_sim", "mean"),
    ood_refusal_rate=("refused", "mean"),
    latency_s=("latency_s", "mean"),
).reindex(list(systems)).round(3)
display(summary)

summary[["keyword_coverage", "semantic_similarity", "ood_refusal_rate"]].plot.bar(figsize=(9, 4), rot=0, title="Base vs fine-tuned vs fine-tuned + RAG")
plt.ylim(0, 1); plt.legend(loc="lower right"); plt.show()
""")
code("""
# Qualitative side-by-side comparison for a few questions
pd.set_option("display.max_colwidth", 400)
sample_qs = eval_df["question"].iloc[[2, 5, 12, 26]].tolist()
display(results[results["question"].isin(sample_qs)].pivot(index="question", columns="system", values="answer")[list(systems)])
""")
md("""
**Interpretation** *(write after running — in your own words)*: comment on which metrics improved and why (fine-tuning → tone, structure, scope/refusals; RAG → factual coverage of company procedures), any cases where the bot still fails, and the latency cost of retrieval.
""")

# ---------------------------------------------------------------------
md("""
## ***9. The chatbot — live demo***

The Gradio interface below is the bot you interact with **live** in the presentation video (required by the brief). `share=True` prints a public link that works for 72 hours. Each answer lists the knowledge-base articles it used.
""")
code("""
import gradio as gr

def chat_fn(message, history):
    # Normalise Gradio history (dict "messages" format or [user, bot] pairs) -> list of (user, assistant)
    pairs, last_user = [], None
    for m in history:
        if isinstance(m, dict):
            content = m["content"] if isinstance(m["content"], str) else str(m["content"])
            if m["role"] == "user": last_user = content
            elif m["role"] == "assistant" and last_user is not None:
                pairs.append((last_user, content.split("\\n\\n---")[0])); last_user = None
        else:
            pairs.append((m[0], (m[1] or "").split("\\n\\n---")[0]))
    ans, sources = generate(message, history=pairs, use_rag=True, use_adapter=True)
    if sources:
        ans += "\\n\\n---\\n*Sources: " + ", ".join(sources) + "*"
    return ans

demo = gr.ChatInterface(
    fn=chat_fn,
    title="HelpDesk-GPT — IT Support Assistant",
    description="Fine-tuned small LLM (LoRA) + knowledge-base retrieval. Ask about passwords, email, VPN, printers, devices, software, security or access.",
    examples=["My VPN won't connect from the hotel", "How do I clear stuck print jobs?",
              "I clicked a link in a suspicious email", "I keep getting MFA prompts I didn't request",
              "What's a good biryani recipe?"],
)
demo.launch(share=True, debug=False)
""")

# ---------------------------------------------------------------------
md("""
## ***10. Challenges, limitations & future work***

*Write in your own words. Points worth covering:*
- **Challenges:** finding genuine (non-synthetic) IT conversation logs; bilingual and noisy ticket data; compute limits — no GPU available on Colab, solved with a CPU mode (smaller model, shorter sequences, time budget) or by moving to Kaggle's free GPU; on GPU, T4 memory limits solved with 4-bit QLoRA and gradient checkpointing.
- **Limitations:** the ticket dataset is synthetic; the KB is generic rather than tied to one company; the bot cannot act (reset passwords, open tickets) — it only advises; keyword/similarity metrics are proxies for human judgement.
- **Future work:** integrate a real ticketing system (create/lookup tickets via API), larger and company-specific KB, hybrid BM25 + dense retrieval with re-ranking, human evaluation by service-desk staff, guardrails for prompt injection, and DPO/RLHF on agent-preferred answers.
""")
md("""
# **Conclusion**

*Write 150–250 words in your own words summarising what was built, the measured improvement over the base model, and the practical value for an IT service desk.*

### ***Hurrah! You have successfully completed your Capstone Project !!!***
""")

nb = {"cells": cells, "metadata": {"accelerator": "GPU",
      "colab": {"gpuType": "T4", "provenance": []},
      "kernelspec": {"display_name": "Python 3", "name": "python3"},
      "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
out = Path(__file__).resolve().parents[1] / "IT_Support_LLM_Bot.ipynb"
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
print("wrote", out, "with", len(cells), "cells")
