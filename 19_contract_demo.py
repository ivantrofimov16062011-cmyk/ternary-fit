#!/usr/bin/env python3
"""
19_contract_demo.py — демо для плана «маленькая модель на сервере клиента».

Что показывает: маленькая языковая модель на этом компьютере читает начало настоящего
договора и вытаскивает три поля: название договора, стороны, дату. Мы меряем точность
дважды: до дообучения и после. Дообучение идёт здесь же, на компьютере.

Данные: CUAD, 510 настоящих договоров, размеченных юристами (открытая лицензия CC BY 4.0).
Скачиваются один раз (18 МБ). Модель тоже скачивается один раз. Потом всё работает без интернета.

В настоящем продукте образцовые ответы даёт большая модель («учитель»), а человек их проверяет.
В этом демо вместо учителя взята готовая разметка юристов: так проверка честнее.

Запуск:   python3 19_contract_demo.py                 (примерно 15-20 минут)
Крупнее:  python3 19_contract_demo.py --model Qwen/Qwen2.5-1.5B-Instruct
Проверка, что скрипт вообще работает (без скачивания модели):
          python3 19_contract_demo.py --selftest
"""
import argparse
import io
import json
import os
import random
import re
import string
import time
import urllib.request
import zipfile

import torch
import torch.nn as nn

CUAD_URL = "https://github.com/TheAtticusProject/cuad/raw/main/data.zip"
FIELDS = {
    "Document Name": ("название договора", "the name (title) of the contract"),
    "Parties": ("стороны", "the parties to the contract: every party name and role label, in order, separated by \"; \""),
    "Agreement Date": ("дата договора", "the date of the contract"),
}
SYSTEM = "You extract fields from contracts. Reply with the exact words from the contract and nothing else."


def pick_device():
    if torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"


def squash(s):
    return re.sub(r"\s+", " ", s).strip()


def load_cuad(path):
    if not path:
        path = os.path.join("data", "cuad", "CUADv1.json")
        if not os.path.exists(path):
            print("Скачиваю договоры CUAD (18 МБ, один раз)...", flush=True)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            raw = urllib.request.urlopen(CUAD_URL, timeout=120).read()
            with zipfile.ZipFile(io.BytesIO(raw)) as z:
                with z.open("CUADv1.json") as src, open(path, "wb") as dst:
                    dst.write(src.read())
    with open(path, encoding="utf-8") as f:
        return json.load(f)["data"]


def build_examples(docs, max_chars):
    """Из каждого договора берём начало и те поля, ответ на которые лежит в этом начале."""
    out = []
    for doc in docs:
        par = doc["paragraphs"][0]
        text = squash(par["context"][:max_chars])
        for qa in par["qas"]:
            field = qa["id"].split("__")[-1]
            if field not in FIELDS:
                continue
            ans = sorted((a["answer_start"], squash(a["text"])) for a in qa["answers"]
                         if a["answer_start"] + len(a["text"]) <= max_chars and squash(a["text"]))
            gold = []
            for _, t in ans:
                if t not in gold:
                    gold.append(t)
            if not gold:
                continue
            target = "; ".join(gold) if field == "Parties" else gold[0]
            out.append(dict(title=doc["title"], field=field, text=text, gold=gold, target=target))
    return out


def norm_tokens(s):
    s = s.lower().translate(str.maketrans(string.punctuation, " " * len(string.punctuation)))
    return s.split()


def f1(pred, gold):
    p, g = norm_tokens(pred), norm_tokens(gold)
    if not p or not g:
        return 0.0
    common = 0
    rest = list(g)
    for t in p:
        if t in rest:
            rest.remove(t)
            common += 1
    if common == 0:
        return 0.0
    pr, rc = common / len(p), common / len(g)
    return 2 * pr * rc / (pr + rc)


def is_correct(ex, pred):
    """Верно, если ответ совпадает с разметкой юристов по словам хотя бы наполовину (F1 >= 0.5)."""
    if ex["field"] == "Parties":
        return f1(pred, ex["target"]) >= 0.5
    return max(f1(pred, g) for g in ex["gold"]) >= 0.5


def clean(field, pred, finished, text):
    """Для списка сторон убираем повторы, оборванный последний пункт и всё, чего нет в договоре слово в слово.
    Задача состоит в том, чтобы выписать слова из договора, поэтому пункт, которого в договоре нет, заведомо выдуман.
    Правило одно и то же для ответов до и после дообучения."""
    if field != "Parties":
        return pred
    parts = [p.strip() for p in pred.split(";")]
    if not finished and len(parts) > 1:
        parts = parts[:-1]
    doc = squash(text).lower()
    items, seen = [], set()
    for it in parts:
        key = squash(it).lower().strip(" .,")
        if key and key not in seen and key in doc:
            seen.add(key)
            items.append(it)
    return "; ".join(items)


def prompt_ids(tok, ex):
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Contract (beginning):\n{ex['text']}\n\nExtract: {FIELDS[ex['field']][1]}."}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return tok(text, add_special_tokens=False)["input_ids"]


def find_blocks(model):
    """Список слоёв модели: самый длинный ModuleList внутри неё."""
    best = None
    for m in model.modules():
        if isinstance(m, nn.ModuleList) and (best is None or len(m) > len(best)):
            best = m
    return best


@torch.no_grad()
def evaluate(model, tok, examples, device, max_new=64):
    model.eval()
    hits = {f: [0, 0] for f in FIELDS}
    preds, n_new, t0 = [], 0, time.time()
    for i, ex in enumerate(examples):
        ids = torch.tensor([prompt_ids(tok, ex)], device=device)
        out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=max_new,
                             do_sample=False, eos_token_id=tok.eos_token_id,
                             pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
        new = out[0, ids.shape[1]:]
        n_new += len(new)
        finished = len(new) > 0 and new[-1].item() == tok.eos_token_id
        pred = clean(ex["field"], squash(tok.decode(new, skip_special_tokens=True)), finished, ex["text"])
        ok = is_correct(ex, pred)
        hits[ex["field"]][0] += ok
        hits[ex["field"]][1] += 1
        preds.append(pred)
        if (i + 1) % 30 == 0:
            print(f"    проверено {i+1} из {len(examples)}", flush=True)
    dt = time.time() - t0
    acc = {f: (h[0] / h[1] if h[1] else float("nan")) for f, h in hits.items()}
    total = sum(h[0] for h in hits.values()) / max(1, sum(h[1] for h in hits.values()))
    return dict(acc=acc, total=total, preds=preds, tok_s=n_new / dt, sec_per_q=dt / max(1, len(examples)))


def finetune(model, tok, examples, device, steps, lr, last_k, seed):
    for p in model.parameters():
        p.requires_grad_(False)
    blocks = find_blocks(model)
    train_params = [p for b in blocks[-last_k:] for p in b.parameters()]
    for p in train_params:
        p.requires_grad_(True)
    n_all = sum(p.numel() for p in model.parameters())
    n_tr = sum(p.numel() for p in train_params)
    print(f"  учим последние {last_k} слоя из {len(blocks)}: {n_tr/1e6:.1f} млн весов из {n_all/1e6:.0f} млн", flush=True)
    opt = torch.optim.AdamW(train_params, lr=lr, weight_decay=0.0)
    rng = random.Random(seed)
    order, run, t0 = [], [], time.time()
    model.train()
    for step in range(1, steps + 1):
        if not order:
            order = list(range(len(examples)))
            rng.shuffle(order)
        ex = examples[order.pop()]
        p_ids = prompt_ids(tok, ex)
        a_ids = tok(ex["target"], add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
        ids = torch.tensor([p_ids + a_ids], device=device)
        labels = torch.tensor([[-100] * len(p_ids) + a_ids], device=device)
        for g in opt.param_groups:
            g["lr"] = lr * min(1.0, step / 20)
        loss = model(input_ids=ids, labels=labels).loss
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(train_params, 1.0)
        opt.step()
        run.append(loss.item())
        if step % 50 == 0 or step == steps:
            print(f"    шаг {step:4d} из {steps}  ошибка {sum(run)/len(run):.3f}  ({time.time()-t0:.0f} с)", flush=True)
            run = []
    model.eval()


def tiny_model_for_selftest(examples):
    """Крошечная необученная модель и свой словарь: только чтобы проверить, что всё запускается."""
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers, decoders
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast
    tk = Tokenizer(models.BPE(unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=1500, special_tokens=["<unk>", "<pad>", "<|im_start|>", "<|im_end|>"],
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tk.train_from_iterator([e["text"] for e in examples] + [SYSTEM], trainer)
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, eos_token="<|im_end|>", pad_token="<pad>", unk_token="<unk>")
    tok.chat_template = ("{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
                         "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")
    model = GPT2LMHeadModel(GPT2Config(vocab_size=len(tok), n_positions=4096, n_embd=64, n_layer=4, n_head=4))
    return model, tok


def load_model(name):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    try:
        tok = AutoTokenizer.from_pretrained(name, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(name, local_files_only=True)
        print("  модель взята с диска, интернет не нужен")
    except Exception:
        print("  скачиваю модель (один раз)...", flush=True)
        tok = AutoTokenizer.from_pretrained(name)
        model = AutoModelForCausalLM.from_pretrained(name)
    return model.float(), tok


def show(title, r):
    cells = "  ".join(f"{FIELDS[f][0]} {r['acc'][f]*100:5.1f}%" for f in FIELDS)
    print(f"  {title:<18s} {cells}   всего {r['total']*100:5.1f}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--data", default="", help="путь к CUADv1.json, если он уже скачан")
    ap.add_argument("--n_train", type=int, default=440, help="договоров для обучения")
    ap.add_argument("--n_test", type=int, default=60, help="договоров для проверки")
    ap.add_argument("--max_chars", type=int, default=3000, help="сколько символов от начала договора читать")
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--last_k", type=int, default=4, help="сколько последних слоёв учить")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        args.n_train, args.n_test, args.steps, args.max_chars, args.last_k = 24, 8, 40, 700, 2
    torch.manual_seed(args.seed)

    docs = load_cuad(args.data)
    random.Random(args.seed).shuffle(docs)
    test = build_examples(docs[:args.n_test], args.max_chars)
    train = build_examples(docs[args.n_test:args.n_test + args.n_train], args.max_chars)
    print(f"\nДоговоров в наборе: {len(docs)}. Для обучения {args.n_train} ({len(train)} вопросов), "
          f"для проверки {args.n_test} ({len(test)} вопросов). Проверочные договоры в обучении не участвуют.")

    device = "cpu" if args.selftest else pick_device()
    print(f"\n1. Модель: {'крошечная необученная (самопроверка)' if args.selftest else args.model}, устройство: {device}")
    model, tok = tiny_model_for_selftest(train + test) if args.selftest else load_model(args.model)
    model.to(device)
    lens = [len(prompt_ids(tok, e)) for e in test[:20]]
    print(f"  весов: {sum(p.numel() for p in model.parameters())/1e6:.0f} млн, "
          f"один вопрос вместе с договором занимает около {sum(lens)//len(lens)} токенов")

    print("\n2. Проверка ДО дообучения")
    before = evaluate(model, tok, test, device)
    show("до дообучения", before)

    print(f"\n3. Дообучение на {len(train)} примерах, {args.steps} шагов")
    t0 = time.time()
    finetune(model, tok, train, device, args.steps, args.lr, args.last_k, args.seed)
    train_time = time.time() - t0

    print("\n4. Проверка ПОСЛЕ дообучения")
    after = evaluate(model, tok, test, device)

    print("\nИтог (точность на договорах, которых модель не видела)")
    show("до дообучения", before)
    show("после дообучения", after)
    print(f"  скорость: {after['sec_per_q']:.2f} с на один вопрос, {after['tok_s']:.0f} токенов ответа в секунду")
    print(f"  дообучение заняло {train_time/60:.1f} мин на этом компьютере")
    print("  Ответ считается верным, если он совпадает с разметкой юристов по словам хотя бы наполовину.")

    os.makedirs("results", exist_ok=True)
    path = os.path.join("results", "19_examples.txt")
    with open(path, "w", encoding="utf-8") as f:
        for ex, b, a in list(zip(test, before["preds"], after["preds"]))[:45]:
            f.write(f"Договор: {ex['title'][:70]}\nПоле: {FIELDS[ex['field']][0]}\n"
                    f"  юристы: {ex['target']}\n  до:     {b}\n  после:  {a}\n\n")
    with open(os.path.join("results", "19_predictions.json"), "w", encoding="utf-8") as f:
        json.dump([dict(title=e["title"], field=e["field"], gold=e["target"], before=b, after=a)
                   for e, b, a in zip(test, before["preds"], after["preds"])], f, ensure_ascii=False, indent=1)
    print(f"  примеры ответов до и после: {path}")
    if args.selftest:
        print("\nСамопроверка пройдена: данные читаются, обучение и проверка запускаются.")
        print("Цифры точности здесь ничего не значат: модель крошечная и необученная.")


if __name__ == "__main__":
    main()
