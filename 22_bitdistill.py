#!/usr/bin/env python3
"""
22_bitdistill.py — перевод готовой модели в веса -1/0/+1 по методу BitDistill
(Microsoft Research, arXiv:2510.13998, 15 октября 2025), стадии 1 и 3, без дорогой стадии 2.

Что сделано по статье:
  Стадия 1 (SubLN).   Перед выходной проекцией внимания (o_proj) и перед выходной проекцией
                      блока FFN (down_proj) добавлена нормализация.
  Квантизация.        Все таблицы весов во всех слоях: -1/0/+1 с одним множителем на таблицу
                      (absmean). Входы этих таблиц: 8 бит (absmax по токену). Градиент — STE.
  Стадия 3.           Ошибка = CE + lambda * KD + gamma * AD, где
                      CE — cross-entropy по правильным ответам,
                      KD — KL между вероятностями учителя и ученика при температуре 5,
                      AD — сверка отношений внутри внимания (Q, K, V) на одном позднем слое, по MiniLM.

Чего в статье нет и что добавлено здесь (всё отключается флагами):
  * SubLN при вставке получает множитель, равный типичной величине входа (--subln_init calib),
    чтобы модель не «ломалась» в момент вставки. В статье эту роль играет стадия 2.
  * Ученик стартует с весов дообученного учителя, а не с исходной модели.
  * --extra_text: часть шагов идёт на кусках договоров без ответов (только KD и AD).
  * Значения lambda и gamma взяты из статьи, но масштаб AD у них может считаться иначе;
    скрипт печатает вклад каждого слагаемого, чтобы это было видно.
  * Скорость обучения и число эпох в статье не указаны, здесь они подобраны по смыслу.

Задачи:
  --task contracts   наши договоры (CUAD), три поля, ответ текстом. Главный опыт.
  --task sst2|mnli   задачи из статьи (классификация). Контроль: верно ли реализован метод.

Изготовленные входы (--synth): когда настоящих примеров мало, ученику дают много новых входов,
ответы на которые даёт учитель. Виды: mix, lex, ood, both (склейки и чужой текст, опыт D)
и gen, genlex (фразы пишет сама исходная модель до дообучения, опыт F).

Запуск на сервере с видеокартой:   bash run.sh <режим>   (режимы перечислены в начале run.sh)
Самопроверка без скачивания:       python3 22_bitdistill.py --selftest
Проверка, что пишет модель:        python3 22_bitdistill.py --task sst2 --n_train 1163 --synth gen --gen_only 200
"""
import argparse
import contextlib
import copy
import gc
import importlib.util
import inspect
import json
import math
import os
import random
import re
import time

# Настройки, без которых запуск на арендованном сервере падал 8 декабря:
# новая версия transformers пыталась скачать «hub kernels» и получала отказ 429.
os.environ.setdefault("USE_HUB_KERNELS", "NO")
os.environ.setdefault("DISABLE_KERNEL_MAPPING", "1")
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))


def load_demo19():
    spec = importlib.util.spec_from_file_location("demo19", os.path.join(HERE, "19_contract_demo.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# Слои: SubLN и таблица с весами -1/0/+1
# ---------------------------------------------------------------------------
class SubLN(nn.Module):
    """Нормализация перед выходной проекцией (стадия 1 статьи). По устройству это RMSNorm."""

    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (y * self.weight).to(x.dtype)


# Какие значения разрешены весам: от LEVELS[0] до LEVELS[1]. [-1, 1] — это -1/0/+1 (1.58 бита);
# [-1, 2] — четыре значения -1/0/+1/+2 (2 бита); [-2, 2] — пять значений (2.32 бита).
LEVELS = [-1, 1]
FIT_FIRST = False       # послойная подгонка: учитывать ли в ошибке первый токен (на нём у Qwen огромный постоянный выход)


class BitLinear(nn.Module):
    """Таблица весов, которая в расчёте использует только -1/0/+1 (и один множитель).

    «В уме» хранятся обычные дробные веса: их сдвигает обучение. В расчёт идёт округлённая копия.
    Градиент считается так, будто округления нет (straight-through estimator, STE).
    """

    def __init__(self, lin, subln=False, act_bits=8):
        super().__init__()
        self.weight = lin.weight
        self.bias = lin.bias
        self.in_features, self.out_features = lin.in_features, lin.out_features
        self.subln = SubLN(lin.in_features).to(lin.weight.device) if subln else None
        self.act_bits = act_bits
        self.lo, self.hi = LEVELS[0], LEVELS[1]
        self.div = LEVELS[2] if len(LEVELS) > 2 else 1   # шаг сетки = absmean / div; 1 — обычные -1/0/+1 (нужно для диагностики 23)
        self.baked = False          # True: дробные веса выброшены, в weight лежат -1/0/+1 с множителем
        self.frozen_w = None        # округлённые веса, посчитанные один раз на время проверки

    def quant_w(self):
        w = self.weight
        scale = w.abs().mean().clamp(min=1e-8) / self.div       # absmean: типичная величина веса
        wq = (w / scale).round().clamp(self.lo, self.hi) * scale
        return w + (wq - w).detach()

    def quant_x(self, x):
        if not self.act_bits:
            return x
        q = 2 ** (self.act_bits - 1) - 1                        # 127 для 8 бит
        xf = x.float()
        s = q / xf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-5)
        xq = (xf * s).round().clamp(-q - 1, q) / s
        return x + (xq.to(x.dtype) - x).detach()

    def forward(self, x):
        if self.subln is not None:
            x = self.subln(x)
        x = self.quant_x(x)
        if self.baked:
            w = self.weight
        elif self.frozen_w is not None:
            w = self.frozen_w
        else:
            w = self.quant_w()
        return F.linear(x, w, self.bias)


def autocast_for(device):
    """На видеокарте считаем в 16 битах (bfloat16): это вдвое быстрее и вдвое меньше памяти."""
    if device == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    if os.environ.get("BITDISTILL_TEST_AMP"):          # только для самопроверки этого режима без видеокарты
        return torch.autocast("cpu", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def bit_layers(model):
    return [m for m in model.modules() if isinstance(m, BitLinear)]


def convert(blocks, use_subln, act_bits):
    """Заменяет все таблицы весов в слоях на BitLinear. SubLN ставится перед o_proj и down_proj."""
    n = 0
    for block in blocks:
        for parent in list(block.modules()):
            for name, child in list(parent.named_children()):
                if isinstance(child, nn.Linear):
                    sub = use_subln and name in ("o_proj", "down_proj")
                    setattr(parent, name, BitLinear(child, subln=sub, act_bits=act_bits))
                    n += 1
    return n


@contextlib.contextmanager
def frozen(model):
    """На время проверки считаем округлённые веса один раз, а не на каждом токене."""
    layers = [m for m in bit_layers(model) if not m.baked]
    for m in layers:
        m.frozen_w = m.quant_w().detach()
    try:
        yield
    finally:
        for m in layers:
            m.frozen_w = None


def bake(model):
    """Выбрасывает дробные веса. Проверяет, что остались только разрешённые целые значения с множителем."""
    zeros, total = 0, 0
    for m in bit_layers(model):
        w = m.weight.data
        scale = w.abs().mean().clamp(min=1e-8)
        trits = (w / scale).round().clamp(m.lo, m.hi)
        m.weight.data = trits * scale
        m.baked = True
        check = (m.weight.data / scale).round()
        assert torch.allclose(check * scale, m.weight.data, atol=float(scale) * 1e-3), "в таблице остались дробные веса"
        assert set(check.unique().tolist()) <= set(float(v) for v in range(m.lo, m.hi + 1))
        zeros += int((trits == 0).sum())
        total += w.numel()
    return 100.0 * zeros / max(1, total)


# ---------------------------------------------------------------------------
# Данные
# ---------------------------------------------------------------------------
CLS = {
    "sst2": dict(hf=("nyu-mll/glue", "sst2"), val="validation",
                 fmt=lambda r: f"Review: {r['sentence'].strip()}\nSentiment (positive or negative):",
                 labels=["negative", "positive"]),
    "mnli": dict(hf=("nyu-mll/glue", "mnli"), val="validation_matched",
                 fmt=lambda r: (f"Premise: {r['premise'].strip()}\nHypothesis: {r['hypothesis'].strip()}\n"
                                f"Does the premise support the hypothesis (yes, maybe or no)?\nAnswer:"),
                 labels=["yes", "maybe", "no"]),       # 0 entailment, 1 neutral, 2 contradiction
    "qnli": dict(hf=("nyu-mll/glue", "qnli"), val="validation",
                 fmt=lambda r: (f"Question: {r['question'].strip()}\nSentence: {r['sentence'].strip()}\n"
                                f"Does the sentence answer the question (yes or no)?\nAnswer:"),
                 labels=["yes", "no"]),                # 0 entailment (отвечает), 1 not_entailment
}


def label_ids(tok, words):
    """Один токен на каждую метку. Сначала пробуем с пробелом впереди, потом без него."""
    for prefix in (" ", ""):
        ids = [tok(prefix + w, add_special_tokens=False)["input_ids"][0] for w in words]
        if len(set(ids)) == len(ids):
            return ids, prefix
    raise SystemExit("Метки классов начинаются с одного и того же токена, выбери другие слова.")


def cls_examples(rows, spec, tok, lab_ids, prefix, max_len=256):
    out = []
    for r in rows:
        text = spec["fmt"](r) + ("" if prefix == " " else " ")
        p = tok(text, add_special_tokens=False)["input_ids"][-max_len:]
        out.append(dict(p_ids=p, a_ids=[lab_ids[int(r["label"])]], label=int(r["label"])))
    return out


def read_local_sst2(folder):
    """Файлы SST-2 в формате «метка пробел текст» (stsa.binary.*, набор Stanford Sentiment Treebank)."""
    def read(name):
        rows = []
        with open(os.path.join(folder, name), encoding="utf-8") as f:
            for line in f:
                line = line.rstrip("\n")
                if len(line) > 2 and line[0] in "01" and line[1] in " \t":
                    rows.append({"sentence": line[2:], "label": int(line[0])})
        return rows
    return read("stsa.binary.phrases.train"), read("stsa.binary.dev")


def read_cls_rows(task):
    """Откуда брать данные: Hugging Face (как в статье); если он недоступен — файлы из архива."""
    spec = CLS[task]
    local = os.path.join(HERE, "data", "sst2")
    err = ""
    if os.environ.get("BITDISTILL_LOCAL_DATA") != "1":
        try:
            keep = os.environ.pop("HF_HUB_OFFLINE", None)      # данные качаем, даже если модели берём с диска
            from datasets import load_dataset
            ds = load_dataset(*spec["hf"])
            if keep is not None:
                os.environ["HF_HUB_OFFLINE"] = keep
            return list(ds["train"]), list(ds[spec["val"]]), f"Hugging Face {spec['hf'][0]} / {spec['hf'][1]} (как в статье)"
        except Exception as e:                                  # нет сети, отказ 429, нет библиотеки
            err = f"{type(e).__name__}: {str(e)[:120]}"
    if task == "sst2" and os.path.isdir(local):
        tr, te = read_local_sst2(local)
        note = f" Hugging Face не ответил ({err})." if err else ""
        return tr, te, (f"файлы из архива data/sst2: {len(tr)} учебных фраз, {len(te)} проверочных предложений."
                        f"{note} Учебный набор чуть шире, чем в GLUE (там 67349), проверочный тот же.")
    raise SystemExit(f"Не удалось получить данные для {task}: {err}")


def load_cls(task, tok, n_train, n_test, seed, selftest):
    spec = CLS[task]
    lab_ids, prefix = label_ids(tok, spec["labels"])
    if selftest:
        rng = random.Random(seed)
        good, bad = ["good", "great", "fine", "strong"], ["bad", "poor", "weak", "wrong"]
        rows = []
        for _ in range(160):
            y = rng.randrange(len(spec["labels"]))
            w = rng.choice([bad, good, good][y] if task == "mnli" else [bad, good][y])
            rows.append({"sentence": f"the agreement is {w}", "premise": f"it is {w}", "hypothesis": "it is good",
                         "question": "is it good", "label": y})
        train_rows, test_rows = rows[:64], rows[64:96]
        load_cls.rest = rows[96:]                 # «остальные настоящие примеры» для --synth real
    else:
        train_rows, test_rows, source = read_cls_rows(task)
        print(f"  данные: {source}")
        random.Random(seed).shuffle(train_rows)
        load_cls.rest = train_rows[n_train:] if n_train else []   # настоящие примеры, не попавшие в учебные
        if n_train:
            train_rows = train_rows[:n_train]
        if n_test:
            test_rows = test_rows[:n_test]
    return (cls_examples(train_rows, spec, tok, lab_ids, prefix),
            cls_examples(test_rows, spec, tok, lab_ids, prefix), lab_ids, train_rows, prefix)


# ---------------------------------------------------------------------------
# Изготовленные входы: из немногих настоящих примеров делаем много новых, ответы даёт учитель
# ---------------------------------------------------------------------------
def synth_sentences(kind, n, train_rows, seed, ood_texts=None, lexicon=None):
    """kind: 'mix' — склейка и порча настоящих фраз, слова для замены берутся из них же;
    'lex' — то же, но половина замен — случайные слова из словаря токенизатора (новые слова без новых данных);
    'ood' — чужой текст (предложения из договоров); 'both' — пополам lex и ood.
    Возвращает n строк текста. Настоящих ответов у них нет."""
    rng = random.Random(seed + 77)
    if kind == "both":
        half = n // 2
        return synth_sentences("lex", half, train_rows, seed, ood_texts, lexicon) + \
            synth_sentences("ood", n - half, train_rows, seed + 1, ood_texts, lexicon)
    out = []
    if kind in ("mix", "lex"):
        sents = [r["sentence"].split() for r in train_rows if r["sentence"].strip()]
        vocab = [w for s_ in sents for w in s_]                      # слова с повторами: частые выпадают чаще
        lex = lexicon if (kind == "lex" and lexicon) else None
        while len(out) < n:
            a = rng.choice(sents)
            if rng.random() < 0.5:                                   # склейка: начало одной фразы + конец другой
                b = rng.choice(sents)
                w = a[:rng.randint(1, len(a))] + b[rng.randint(0, len(b) - 1):]
            else:
                w = list(a)
            res = []
            for x in w:
                u = rng.random()
                if u < 0.10:
                    continue                                         # слово выброшено
                if u < 0.25:                                         # слово заменено случайным
                    x = rng.choice(lex) if (lex and rng.random() < 0.5) else rng.choice(vocab)
                res.append(x)
            if len(res) >= 2:
                out.append(" ".join(res[:60]))
    elif kind == "ood":
        pool = []
        for text in ood_texts:
            for piece in text.replace("\n", ". ").split(". "):
                w = piece.split()
                if 4 <= len(w) <= 30:
                    pool.append(" ".join(w))
        rng.shuffle(pool)
        while len(out) < n:
            out += pool[:n - len(out)]
    else:
        raise SystemExit(f"Неизвестный вид изготовленных входов: {kind}")
    return out


@torch.no_grad()
def cls_predict(model, examples, lab_ids, tok, device, batch=128):
    """Что отвечает модель на каждый пример: номер метки и уверенность."""
    model.eval()
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    amp = autocast_for(device)
    labs = torch.tensor(lab_ids, device=device)
    preds, confs = [0] * len(examples), [0.0] * len(examples)
    order = sorted(range(len(examples)), key=lambda j: len(examples[j]["p_ids"]))
    for i in range(0, len(order), batch):
        idx = order[i:i + batch]
        exs = [dict(p_ids=examples[j]["p_ids"], a_ids=[]) for j in idx]
        ids, mask, _ = collate(exs, pad_id, device)
        with amp:
            h = model.base_model(input_ids=ids, attention_mask=mask.long()).last_hidden_state
            last = mask.sum(1) - 1
            logits = model.get_output_embeddings()(h[torch.arange(len(exs), device=device), last]).float()
        prob = logits[:, labs].softmax(-1)
        c, p_ = prob.max(-1)
        for j, pp, cc in zip(idx, p_.tolist(), c.tolist()):
            preds[j], confs[j] = pp, cc
    return preds, confs


def tokenizer_lexicon(tok):
    """Английские слова из словаря токенизатора: токены, которые начинаются с пробела и состоят из букв."""
    out = set()
    for t in tok.get_vocab():
        if len(t) >= 4 and t[0] in ("Ġ", "▁") and t[1:].isascii() and t[1:].isalpha():
            out.add(t[1:].lower())
    return sorted(out)


# ---------------------------------------------------------------------------
# Входы, которые модель пишет сама (опыт F): исходная модель до дообучения продолжает список фраз
# ---------------------------------------------------------------------------
GEN_HEAD = "Short phrases taken from movie reviews, one per line:\n"
GEN_HEAD_LEX = "Short phrases taken from movie reviews. Each line starts with one word from the phrase in brackets:\n"
_BULLET = re.compile(r"^\s*(\[[^\]\n]{0,40}\]|[-*•]+|\d{1,3}[.)])\s*")


def parse_written(text, done):
    """Разбирает продолжение, написанное моделью, на отдельные фразы.
    done=False значит, что текст оборван по длине: последняя строка неполная, её выбрасываем."""
    pieces = text.split("\n")
    if not done:
        pieces = pieces[:-1]
    out = []
    for piece in pieces:
        piece = _BULLET.sub("", piece.strip(), count=1).strip().strip('"“”').strip()
        w = piece.split()
        if 2 <= len(w) <= 30 and any(ch.isalpha() for ch in piece):    # длинные строки — обычно сбой жанра
            out.append(" ".join(w).lower())                            # настоящие фразы SST-2 все строчными буквами
    return out


class BadNumbers(RuntimeError):
    """Модель выдала NaN или бесконечность вместо баллов следующего токена."""


@torch.no_grad()
def sample_continuations(model, ids, max_new, temperature, top_p, stops, device):
    """Дописывает к каждой строке ids до max_new токенов: sampling с temperature и top-p.
    Свой простой цикл вместо model.generate: без пустых (pad) позиций и с выбором токена на процессоре,
    если это не CUDA. 9 декабря model.generate на Mac (mps) с пачкой, выровненной pad-токенами слева,
    выдал NaN. Возвращает таблицу токенов на процессоре; после остановки строка заполнена первым из stops."""
    amp = autocast_for(device)
    B = ids.shape[0]
    stop_list = sorted(stops)
    out = torch.full((B, max_new), stop_list[0], dtype=torch.long)
    alive = torch.ones(B, dtype=torch.bool)
    stop_t = torch.tensor(stop_list)
    inp, past = ids.to(device), None
    # память уже прочитанного (KV cache): в старых версиях transformers аргумент называется past_key_values, в новых cache
    key = "cache" if "cache" in inspect.signature(getattr(model, "forward", model)).parameters else "past_key_values"
    for t in range(max_new):
        with amp:
            o = model(input_ids=inp, use_cache=True, **{key: past})
        past = getattr(o, key)
        logits = o.logits[:, -1].float()
        if device != "cuda":
            logits = logits.cpu()
        if not torch.isfinite(logits).all():
            raise BadNumbers(f"на шаге {t} модель выдала NaN или бесконечность (устройство {device})")
        probs = (logits / temperature).softmax(-1)
        sp, si = probs.sort(-1, descending=True)
        sp[sp.cumsum(-1) - sp > top_p] = 0.0             # top-p: оставляем самые вероятные токены с суммой до top_p
        nxt = si.gather(-1, torch.multinomial(sp, 1)).squeeze(1).cpu()
        out[alive, t] = nxt[alive]
        alive &= ~torch.isin(nxt, stop_t)
        if not alive.any():
            break
        inp = nxt.unsqueeze(1).to(device)
    return out


def write_inputs(kind, n, train_rows, model, tok, device, seed, lexicon=None, batch=128, max_new=96,
                 temperature=1.0, top_p=0.95, shots=3, max_rounds=0):
    """kind: 'gen' — модель видит 3 настоящие фразы и дописывает список новыми;
    'genlex' — то же, но каждая строка начинается со слова в скобках, и первое слово для новой строки
    берётся случайно из словаря токенизатора (так в тексты попадают слова, которых нет в настоящих примерах).
    Модель здесь — исходная, ещё не дообученная на задаче. Ответы на эти входы потом даёт учитель.
    Возвращает n разных фраз, которых нет среди настоящих. Если модель пишет слишком мало годных фраз,
    недостающие добираются склейками (вид lex), и об этом печатается строка."""
    rng = random.Random(seed + 99)
    real = [" ".join(r["sentence"].split()) for r in train_rows if len(r["sentence"].split()) >= 2]
    seen = {s_.lower() for s_ in real}
    if kind == "genlex" and not lexicon:                 # в самопроверке словарь крошечный: берём слова из самих фраз
        lexicon = sorted({w for s_ in real for w in s_.split() if w.isalpha()})
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    stops = {tok.eos_token_id, pad_id}
    fill = tok("\n", add_special_tokens=False)["input_ids"][-1]   # короткие затравки дополняются слева пустыми строками
    home = device
    if device != "cuda":
        batch = min(batch, 32)                           # на Mac выбор токена идёт на процессоре: пачка поменьше
    was_training = model.training
    model.eval()
    out, made, dup, rounds, t0 = [], 0, 0, 0, time.time()
    limit = max_rounds or (n // batch + 6)               # хватит, даже если с каждой затравки выйдет одна фраза
    queue = []
    while len(out) < n and rounds < limit:
        if not queue:                                    # затравки готовим с запасом и раскладываем по длине:
            prompts = []                                 # в одной пачке длины почти равны, дополнять почти нечем
            for _ in range(batch * 8):
                ex = rng.sample(real, min(shots, len(real)))
                if kind == "genlex":
                    lines = []
                    for s_ in ex:
                        ws = [w for w in s_.split() if w.isalpha() and len(w) >= 4] or s_.split()
                        lines.append(f"[{rng.choice(ws)}] {s_}")
                    text = GEN_HEAD_LEX + "\n".join(lines) + f"\n[{rng.choice(lexicon)}]"
                else:
                    text = GEN_HEAD + "\n".join("- " + s_ for s_ in ex) + "\n-"
                prompts.append(tok(text, add_special_tokens=False)["input_ids"][-400:])
            prompts.sort(key=len)
            queue = [prompts[i:i + batch] for i in range(0, len(prompts), batch)]
            rng.shuffle(queue)
        group = queue.pop()
        T = max(len(p) for p in group)
        ids = torch.full((len(group), T), fill, dtype=torch.long)
        for i, p in enumerate(group):                    # затравки прижаты к правому краю: продолжение идёт сразу за ними
            ids[i, T - len(p):] = torch.tensor(p)
        try:
            res = sample_continuations(model, ids, max_new, temperature, top_p, stops, device)
        except BadNumbers as e:
            if device == "cpu":
                raise
            print(f"  {e}. Пересчитываю написание входов на процессоре: это медленнее, но надёжно.", flush=True)
            model.to("cpu")
            device = "cpu"
            res = sample_continuations(model, ids, max_new, temperature, top_p, stops, device)
        for row in res.tolist():
            cut = min((row.index(x) for x in stops if x in row), default=None)
            done = cut is not None
            if done:
                row = row[:cut]
            for phrase in parse_written(tok.decode(row, skip_special_tokens=True), done):
                made += 1
                key = phrase.lower()
                if key in seen:
                    dup += 1
                    continue
                seen.add(key)
                out.append(phrase)
        rounds += 1
        if rounds == 1 or rounds % 10 == 0:
            sec = time.time() - t0
            print(f"    пачка {rounds}: годных разных фраз {len(out)} из {n}, прошло {sec:.0f} с "
                  f"({sec/rounds:.1f} с на пачку из {batch} затравок)", flush=True)
    if device != home:
        model.to(home)
    model.train(was_training)
    sec = time.time() - t0
    words = sum(len(x.split()) for x in out) / max(1, len(out))
    real_words = {w.lower() for s_ in real for w in s_.split()}
    new_words = {w.lower() for x in out for w in x.split()} - real_words
    print(f"  модель написала {made} фраз за {sec/60:.1f} мин ({rounds} пачек по {batch} затравок); "
          f"повторов и совпадений с настоящими {dup} ({100*dup/max(1,made):.0f}%); разных новых {len(out)}; "
          f"в среднем {words:.1f} слова; слов, которых нет в настоящих примерах: {len(new_words)}")
    out = out[:n]
    if len(out) < n:
        lack = n - len(out)
        print(f"  ВНИМАНИЕ: модель написала меньше, чем нужно. Недостающие {lack} входов сделаны склейками (вид lex).")
        out += synth_sentences("lex" if lexicon else "mix", lack, train_rows, seed, None, lexicon)
    return out


def synth_examples(kind, n, train_rows, spec, tok, lab_ids, prefix, teacher, device, seed, ood_texts, texts=None):
    """Изготовленные входы с ответами учителя, в том же виде, что обычные примеры."""
    lexicon = tokenizer_lexicon(tok) if (kind in ("lex", "both") and texts is None) else None
    if lexicon is not None:
        print(f"  слов в словаре токенизатора, пригодных для подстановки: {len(lexicon)}")
    if texts is None:
        texts = synth_sentences(kind, n, train_rows, seed, ood_texts, lexicon)
    rows = [{"sentence": t, "premise": t, "hypothesis": t, "label": 0} for t in texts]
    exs = cls_examples(rows, spec, tok, lab_ids, prefix)
    preds, confs = cls_predict(teacher, exs, lab_ids, tok, device)
    for e, p_ in zip(exs, preds):
        e["a_ids"], e["label"] = [lab_ids[p_]], p_
    share = [sum(1 for p_ in preds if p_ == k) / max(1, len(preds)) for k in range(len(lab_ids))]
    print(f"  изготовлено входов ({kind}): {len(exs)}; ответы учителя по меткам: "
          + ", ".join(f"{spec['labels'][k]} {share[k]*100:.0f}%" for k in range(len(lab_ids)))
          + f"; средняя уверенность учителя {sum(confs)/max(1,len(confs))*100:.0f}%")
    for r in rows[:3]:
        print(f"    пример: {r['sentence'][:110]}")
    return exs


def contract_examples(d19, tok, exs):
    out = []
    for ex in exs:
        a = tok(ex["target"], add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
        out.append(dict(p_ids=d19.prompt_ids(tok, ex), a_ids=a))
    return out


def batches(examples, batch, rng):
    """Перемешивает примеры и собирает их в пачки похожей длины (меньше пустого места в пачке)."""
    order = list(range(len(examples)))
    rng.shuffle(order)
    out = []
    for i in range(0, len(order), batch * 32):
        chunk = sorted(order[i:i + batch * 32], key=lambda j: len(examples[j]["p_ids"]) + len(examples[j]["a_ids"]))
        out += [chunk[k:k + batch] for k in range(0, len(chunk), batch)]
    rng.shuffle(out)
    return out


def collate(exs, pad_id, device):
    T = max(len(e["p_ids"]) + len(e["a_ids"]) for e in exs)
    ids = torch.full((len(exs), T), pad_id, dtype=torch.long)
    mask = torch.zeros((len(exs), T), dtype=torch.bool)
    labels = torch.full((len(exs), T), -100, dtype=torch.long)
    for i, e in enumerate(exs):
        seq = e["p_ids"] + e["a_ids"]
        ids[i, :len(seq)] = torch.tensor(seq)
        mask[i, :len(seq)] = True
        labels[i, len(e["p_ids"]):len(seq)] = torch.tensor(e["a_ids"])
    return ids.to(device), mask.to(device), labels.to(device)


# ---------------------------------------------------------------------------
# Сверка внимания (MiniLM) и общий цикл обучения
# ---------------------------------------------------------------------------
class Tap:
    """Запоминает выходы q_proj, k_proj, v_proj одного слоя."""

    def __init__(self, block):
        self.store, self.handles = {}, []
        for name in ("q_proj", "k_proj", "v_proj"):
            mod = getattr(block.self_attn, name)
            self.handles.append(mod.register_forward_hook(lambda m, a, out, n=name: self.store.__setitem__(n, out)))

    def close(self):
        for h in self.handles:
            h.remove()


def relation_kl(s, t, mask, head_dim):
    """KL между «отношениями» учителя и ученика: кто из токенов на кого похож (по MiniLM).

    Векторы делятся на головы, нормируются; отношение — softmax от попарных скалярных произведений.
    """
    B, T, D = s.shape
    H = max(1, D // head_dim)
    keep = mask[:, None, None, :]

    def rel(x):
        x = F.normalize(x.float().view(B, T, H, D // H).transpose(1, 2), dim=-1)
        r = (x @ x.transpose(-1, -2)).masked_fill(~keep, -1e4)
        return F.log_softmax(r, dim=-1)

    ls, lt = rel(s), rel(t)
    diff = torch.where(keep, lt - ls, torch.zeros_like(lt))
    kl = (torch.where(keep, lt.exp(), torch.zeros_like(lt)) * diff).sum(-1)          # B, H, T
    return (kl * mask[:, None, :]).sum() / (mask.sum() * H).clamp(min=1)


def answer_logits(model, ids, mask, labels, extra_pos=None):
    """Логиты только там, где модель должна написать ответ (и, если надо, в заданных позициях)."""
    h = model.base_model(input_ids=ids, attention_mask=mask.long()).last_hidden_state
    pos = torch.zeros_like(mask)
    pos[:, :-1] = labels[:, 1:] != -100
    if extra_pos is not None:
        pos = pos | extra_pos
    logits = model.get_output_embeddings()(h[pos]).float()
    target = torch.roll(labels, -1, dims=1)[pos]
    return logits, target


def train(model, teacher, examples, tok, device, args, mode, epochs, lr, batch, head_dim,
          ad_layer=-1, extra_texts=None, d19=None, eval_fn=None, title="", train_blocks=None):
    """mode: 'fp' — обычное дообучение; 'sft' — веса -1/0/+1 и только CE; 'bitdistill' — CE + KD + AD."""
    blocks = find_blocks(model)
    for p in model.parameters():
        p.requires_grad_(False)
    params = [p for b in (train_blocks or blocks) for p in b.parameters()]
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    rng = random.Random(args.seed + 1)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    per_epoch = math.ceil(len(examples) / batch)
    steps = epochs * per_epoch
    if args.max_steps:
        steps = min(steps, args.max_steps)
    warm = max(1, int(0.05 * steps))
    amp = autocast_for(device)
    distill = mode == "bitdistill"
    if distill:
        tap_s, tap_t = Tap(blocks[ad_layer]), Tap(find_blocks(teacher)[ad_layer])
    print(f"  {title}: {steps} шагов по {batch} примеров ({epochs} проходов по {len(examples)} примерам), "
          f"учим {sum(p.numel() for p in params)/1e6:.1f} млн весов", flush=True)

    queue, step, t0 = [], 0, time.time()
    run = dict(ce=[], kd=[], ad=[])
    curve = []
    model.train()
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    try:
      while step < steps:
          if not queue:
              queue = batches(examples, batch, rng)
          step += 1
          for g in opt.param_groups:
              g["lr"] = lr * min(1.0, step / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / steps)))

          unlabeled = distill and extra_texts and step % 2 == 0
          if unlabeled:
              # Куски учебных договоров без ответа: только подражание учителю (KD в случайных местах и AD).
              chunk_ids = []
              for _ in range(batch):
                  text = rng.choice(extra_texts)
                  start = rng.randrange(0, max(1, len(text) - args.max_chars))
                  ex = dict(text=d19.squash(text[start:start + args.max_chars]), field=rng.choice(list(d19.FIELDS)))
                  chunk_ids.append(dict(p_ids=d19.prompt_ids(tok, ex)[:args.max_tokens], a_ids=[]))
              ids, mask, labels = collate(chunk_ids, pad_id, device)
              extra_pos = mask & (torch.rand(mask.shape, device=device) < args.kd_positions / max(1, int(mask.sum())))
          else:
              ids, mask, labels = collate([examples[j] for j in queue.pop()], pad_id, device)
              extra_pos = None

          with amp:
              logits, target = answer_logits(model, ids, mask, labels, extra_pos)
              if unlabeled:
                  ce = torch.zeros((), device=device)
              else:
                  ce = F.cross_entropy(logits, target)
              loss = ce
              if distill:
                  with torch.no_grad():
                      logits_t, _ = answer_logits(teacher, ids, mask, labels, extra_pos)
                  tau = args.tau
                  # KL(учитель || ученик) при температуре tau. Множитель tau^2 не добавляем: в статье его нет в описании.
                  kd = F.kl_div(F.log_softmax(logits / tau, -1), F.softmax(logits_t / tau, -1), reduction="batchmean") \
                      if len(logits) else torch.zeros((), device=device)
                  ad = sum(relation_kl(tap_s.store[n], tap_t.store[n], mask, head_dim) for n in ("q_proj", "k_proj", "v_proj"))
                  loss = loss + args.lam * kd + args.gamma * ad
                  run["kd"].append(kd.item())
                  run["ad"].append(ad.item())
          if not unlabeled:
              run["ce"].append(ce.item())
          opt.zero_grad(set_to_none=True)
          loss.backward()
          torch.nn.utils.clip_grad_norm_(params, 1.0)
          opt.step()

          if step % args.log_every == 0 or step == steps:
              dt = time.time() - t0
              mean = {k: sum(v) / max(1, len(v)) for k, v in run.items()}
              line = f"    шаг {step:5d} из {steps}  CE {mean['ce']:.3f}"
              if distill:
                  line += (f"  KD {mean['kd']:.4f} (с весом {args.lam * mean['kd']:.3f})"
                           f"  AD {mean['ad']:.5f} (с весом {args.gamma * mean['ad']:.3f})")
              print(line + f"  ({dt:.0f} с, осталось около {dt / step * (steps - step) / 60:.0f} мин)", flush=True)
              run = dict(ce=[], kd=[], ad=[])
              if device == "mps":
                  torch.mps.empty_cache()
          if eval_fn and args.eval_every and step % (args.eval_every * per_epoch) == 0 and step < steps:
              acc = eval_fn(model)
              curve.append((step, acc))
              print(f"    промежуточная проверка после шага {step}: {acc*100:.1f}%", flush=True)
              model.train()
    finally:
        if distill:
            tap_s.close()
            tap_t.close()
    peak = torch.cuda.max_memory_allocated() / 2**30 if device == "cuda" else 0.0
    if peak:
        print(f"    пик памяти видеокарты за это обучение: {peak:.1f} ГБ", flush=True)
    model.eval()
    return dict(minutes=(time.time() - t0) / 60, steps=steps, curve=curve, peak_gb=round(peak, 1), batch=batch)


@torch.no_grad()
def pin_first_token(student, teacher, examples, device):
    """Закрепление первого токена (опыт J). Первый токен текста видит только сам себя, поэтому выход каждого слоя
    на нём — постоянный набор чисел, не зависящий от остального текста. У Qwen эти числа огромны (величина около 1600
    против 10-50 на остальных токенах), и троичные веса не умеют ни создать их, ни убрать. Мы считаем их один раз
    обычной моделью и храним готовыми: 24 слоя x 896 чисел, около 43 КБ. Ученик на первом токене их просто подставляет.
    Приём родственен PrefixQuant (там так прячут выбросы при округлении входов). Работает, только если все тексты
    начинаются с одного и того же токена: у нас это так, потому что запрос всегда начинается одинаково."""
    firsts = {e["p_ids"][0] for e in examples}
    if len(firsts) != 1:
        print(f"  закрепление первого токена пропущено: тексты начинаются с {len(firsts)} разных токенов")
        return []
    one = torch.tensor([[firsts.pop()]], device=device)
    grabbed = []                                         # выход каждого слоя учителя берём прямо со слоя:
    taps = [b.register_forward_hook(lambda m, a, out: grabbed.append((out[0] if isinstance(out, tuple) else out)[0, 0].float().clone()))
            for b in find_blocks(teacher)]                # в hidden_states последний элемент уже прошёл итоговую нормализацию
    with autocast_for(device):
        teacher.base_model(input_ids=one)
    for t_ in taps:
        t_.remove()
    const = [None] + grabbed
    handles = []
    for i, b in enumerate(find_blocks(student)):
        def hook(mod, args, out, i=i):
            h = out[0] if isinstance(out, tuple) else out
            h = h.clone()
            h[:, 0] = const[i + 1].to(h.dtype)
            return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
        handles.append(b.register_forward_hook(hook))
    n = sum(c.numel() for c in const[1:])
    print(f"  первый токен закреплён: {len(handles)} слоёв берут готовый выход учителя "
          f"({n} чисел, {n*2/1024:.0f} КБ в 16 битах); величина выхода по слоям от "
          f"{min(c.norm().item() for c in const[1:]):.0f} до {max(c.norm().item() for c in const[1:]):.0f}")
    return handles


def block_fit(student, teacher, examples, tok, device, steps, lr, batch, seed, log_every=100, own_after=0):
    """Послойная подгонка (опыт I). Каждый слой ученика получает на вход то же, что этот слой получает у учителя,
    и учится выдавать то же, что слой учителя. Разметка не нужна: целью служит выход слоя на каждом токене.
    Это 24 маленькие отдельные задачи вместо одной большой: ошибка одного слоя не идёт в следующий.
    Приём известен для 2-4 бит (block-wise reconstruction: BRECQ, EfficientQAT); здесь он применён
    к весам -1/0/+1 на входах самой задачи перед обычным BitDistill."""
    s_blocks, t_blocks = find_blocks(student), find_blocks(teacher)
    L = len(s_blocks)
    feed = {}

    def pre(i):
        def hook(mod, args, kwargs):
            if "h" not in feed:
                return None
            if feed.get("own"):                          # слой получает то, что реально выдал предыдущий слой ученика
                h = (args[0] if args else kwargs["hidden_states"]).detach()   # (градиент дальше назад не идёт)
            else:
                h = feed["h"][i]
            if args:
                return (h,) + tuple(args[1:]), kwargs
            kwargs = dict(kwargs)
            kwargs["hidden_states"] = h
            return args, kwargs
        return hook

    handles = [b.register_forward_pre_hook(pre(i), with_kwargs=True) for i, b in enumerate(s_blocks)]
    for b in s_blocks:                                   # ученик скопирован с замороженного учителя: размораживаем слои
        for p in b.parameters():
            p.requires_grad_(True)
    params = [p for b in s_blocks for p in b.parameters()]
    print(f"  в подгонке учится {sum(p.numel() for p in params)/1e6:.1f} млн весов")
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    amp = autocast_for(device)
    rng = random.Random(seed + 7)
    warm = max(1, int(0.05 * steps))
    queue, t0, hist, first = [], time.time(), [], None
    student.train()
    teacher.eval()
    print(f"  послойная подгонка: {steps} шагов по {batch} примеров, {L} слоёв учатся отдельно, разметка не используется", flush=True)
    try:
        for step in range(1, steps + 1):
            if not queue:
                queue = batches(examples, batch, rng)
            ids, mask, _ = collate([examples[j] for j in queue.pop()], pad_id, device)
            for g in opt.param_groups:
                g["lr"] = lr * min(1.0, step / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / steps)))
            with torch.no_grad(), amp:
                ht = teacher.base_model(input_ids=ids, attention_mask=mask.long(), output_hidden_states=True).hidden_states
            feed["h"] = [h.detach() for h in ht[:L]]
            feed["own"] = bool(own_after) and step > own_after
            if own_after and step == own_after + 1:
                print(f"    с шага {step} каждый слой получает на вход выход предыдущего слоя ученика, а не учителя", flush=True)
            with amp:
                hs = student.base_model(input_ids=ids, attention_mask=mask.long(), output_hidden_states=True).hidden_states
            m = mask.unsqueeze(-1).float()
            loss, per = 0.0, []
            for i in range(L):
                t_, s_ = ht[i + 1].float(), hs[i + 1].float()
                # ошибка каждого токена делится на величину выхода учителя на этом же токене, потом среднее по токенам:
                # иначе всё решал бы один токен с огромным выходом (у Qwen такой есть в начале текста)
                mk = mask.float().clone()
                if not FIT_FIRST:
                    mk[:, 0] = 0.0                                                 # первый токен не считаем: у Qwen на нём огромный постоянный выход
                e = (((s_ - t_).pow(2).sum(-1) / (t_.pow(2).sum(-1) + 1e-6)) * mk).sum() / mk.sum()
                per.append(e.item())
                loss = loss + e
            feed.pop("h")
            feed.pop("own", None)
            opt.zero_grad(set_to_none=True)
            (loss / L).backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            hist.append(sum(per) / L)
            if first is None:
                first = (hist[0], max(per))
            if step % log_every == 0 or step == steps:
                k = min(len(hist), log_every)
                print(f"    шаг {step:5d} из {steps}  средняя ошибка слоя {sum(hist[-k:])/k:.4f}  худший слой {max(per):.4f} (№{per.index(max(per))})  "
                      f"({time.time()-t0:.0f} с)", flush=True)
    finally:
        feed.clear()
        for h in handles:
            h.remove()
    print(f"  ошибка слоя до подгонки {first[0]:.4f} (худший {first[1]:.4f}), после {hist[-1]:.4f}; заняло {(time.time()-t0)/60:.1f} мин")
    return dict(first=first[0], last=hist[-1], minutes=(time.time() - t0) / 60)


def find_blocks(model):
    best = None
    for m in model.modules():
        if isinstance(m, nn.ModuleList) and (best is None or len(m) > len(best)):
            best = m
    return best


def eval_cls(model, examples, lab_ids, tok, device, batch=64):
    preds, _ = cls_predict(model, examples, lab_ids, tok, device, batch)
    return sum(int(p_ == e["label"]) for p_, e in zip(preds, examples)) / max(1, len(examples))


@torch.no_grad()
def calibrate_subln(student, teacher, examples, tok, device, n=8):
    """Множитель SubLN = типичная величина входа в эту проекцию у учителя.
    Тогда в момент вставки нормализация почти не меняет то, что идёт дальше по модели."""
    names = [(n_, m) for n_, m in student.named_modules() if isinstance(m, BitLinear) and m.subln is not None]
    t_mods = dict(teacher.named_modules())
    sums = {n_: [0.0, 0] for n_, _ in names}
    handles = []
    for n_, _ in names:
        def hook(mod, args, key=n_):
            x = args[0].float()
            sums[key][0] += x.pow(2).mean(-1).sqrt().mean().item()
            sums[key][1] += 1
        handles.append(t_mods[n_].register_forward_pre_hook(hook))
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    for ex in examples[:n]:
        ids, mask, _ = collate([ex], pad_id, device)
        teacher.base_model(input_ids=ids, attention_mask=mask.long())
    for h in handles:
        h.remove()
    for n_, m in names:
        m.subln.weight.data.fill_(sums[n_][0] / max(1, sums[n_][1]))
    return len(names)


def make_student(teacher, use_subln, act_bits):
    """Копия учителя. Таблицу слов и всё вне слоёв ученик делит с учителем: так меньше памяти."""
    shared = {id(p): p for p in teacher.parameters()}
    for b in find_blocks(teacher):
        for p in b.parameters():
            shared.pop(id(p), None)
    student = copy.deepcopy(teacher, memo=shared)
    n = convert(find_blocks(student), use_subln, act_bits)
    return student, n


def tiny_qwen(tok):
    """Крошечная необученная модель той же архитектуры, что Qwen2.5. Только для самопроверки."""
    from transformers import Qwen2Config, Qwen2ForCausalLM
    cfg = Qwen2Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096,
                      bos_token_id=None, eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
    model = Qwen2ForCausalLM(cfg)
    # У необученной модели выходная таблица слов почти нулевая, и уверенный ответ она дать не может.
    # Увеличиваем её, чтобы в самопроверке было видно, что ошибка падает.
    model.lm_head.weight.data.mul_(20)
    return model


# ---------------------------------------------------------------------------
# Готовая модель, которую сразу обучали с весами -1/0/+1 (например, BitNet b1.58 2B4T от Microsoft)
# ---------------------------------------------------------------------------
def online_layers(model):
    from transformers.integrations.bitnet import AutoBitLinear
    return [m for m in model.modules() if isinstance(m, AutoBitLinear) and m.online_quant]


def load_ready(name):
    """Загружает «мастер-веса» готовой троичной модели: дробные веса, которые округляются на лету."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    try:
        model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.bfloat16)
    return model, tok


def tiny_ready(tok):
    """Крошечная необученная модель того же устройства, что BitNet b1.58. Только для самопроверки."""
    from transformers import BitNetConfig, BitNetForCausalLM
    from transformers.integrations.bitnet import AutoBitLinear
    cfg = BitNetConfig(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                       num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096,
                       bos_token_id=None, eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
    model = BitNetForCausalLM(cfg)
    for block in find_blocks(model):
        for parent in list(block.modules()):
            for name, child in list(parent.named_children()):
                if type(child) is nn.Linear:
                    new = AutoBitLinear(child.in_features, child.out_features, bias=child.bias is not None, online_quant=True)
                    new.weight.data.copy_(child.weight.data)
                    setattr(parent, name, new)
    model.lm_head.weight.data.mul_(20)
    return model


def check_ternary(model):
    """Проверяет, что в расчёте участвуют только -1/0/+1 с множителем. Возвращает долю нулей."""
    from transformers.integrations.bitnet import WeightQuant
    zeros, total = 0, 0
    for m in online_layers(model):
        wq = WeightQuant.apply(m.weight.detach().float())
        trits = (wq / wq.abs().max().clamp(min=1e-12)).round()
        assert set(trits.unique().tolist()) <= {-1.0, 0.0, 1.0}
        assert torch.allclose(trits * wq.abs().max(), wq, atol=1e-6)
        zeros += int((trits == 0).sum())
        total += trits.numel()
    return 100.0 * zeros / max(1, total)


def run_ready(args, d19, device):
    """Точка сравнения: берём готовую троичную модель и просто доучиваем её на договорах."""
    docs = d19.load_cuad(args.data)
    random.Random(args.seed).shuffle(docs)
    n_test, n_train = (8, 24) if args.selftest else (args.n_test or 60, args.n_train or 440)
    test_raw = d19.build_examples(docs[:n_test], args.max_chars)
    train_raw = d19.build_examples(docs[n_test:n_test + n_train], args.max_chars)
    print(f"Договоров для обучения {n_train} ({len(train_raw)} вопросов), для проверки {n_test} ({len(test_raw)} вопросов).")
    print(f"\n1. Готовая троичная модель: {'крошечная (самопроверка)' if args.selftest else args.ready_model}")
    if args.selftest:
        _, tok = d19.tiny_model_for_selftest(train_raw + test_raw)
        model = tiny_ready(tok)
    else:
        model, tok = load_ready(args.ready_model)
    model.to(device)
    layers = online_layers(model)
    if not layers:
        raise SystemExit("В модели не нашлось таблиц, которые округляются на лету. Это не «мастер-веса» троичной модели.")
    blocks = find_blocks(model)
    n_all = sum(p.numel() for p in model.parameters())
    n_w = sum(m.weight.numel() for m in layers)
    print(f"  весов {n_all/1e6:.0f} млн, из них в -1/0/+1: {n_w/1e6:.0f} млн ({len(layers)} таблиц в {len(blocks)} слоях)")
    cfg = model.config
    head_dim = cfg.hidden_size // cfg.num_attention_heads
    half = any(p.dtype != torch.float32 for p in model.parameters())

    def evaluate(m):
        with (autocast_for(device) if half else contextlib.nullcontext()):
            return d19.evaluate(m, tok, test_raw, device)

    results = {}
    print("  проверка до дообучения:")
    results["до дообучения"] = evaluate(model)
    d19.show("до дообучения", results["до дообучения"])

    k = min(args.last_k, len(blocks))
    for b in blocks[-k:]:
        b.float()                      # учим в полной точности; остальные слои остаются как были
    print(f"\n2. Дообучение на договорах: последние {k} слоёв из {len(blocks)}")
    train_ex = contract_examples(d19, tok, train_raw)
    info = train(model, None, train_ex, tok, device, args, "fp", args.epochs_ready, args.lr_ready, args.batch,
                 head_dim, eval_fn=lambda m: evaluate(m)["total"], title="дообучение готовой троичной модели",
                 train_blocks=blocks[-k:])
    zeros = check_ternary(model)
    print(f"  проверено: во всех таблицах в расчёте участвуют только -1/0/+1 и множитель; нулей {zeros:.0f}%")
    results["после дообучения"] = evaluate(model)

    print("\n" + "=" * 100)
    print("ИТОГ. Готовая троичная модель на договорах, которых она не видела")
    print("=" * 100)
    for key, r in results.items():
        d19.show(key, r)
    noise = 100 * 2 * math.sqrt(0.25 / max(1, len(test_raw)))
    print(f"\n  Проверочных вопросов {len(test_raw)}. Случайный разброс около ±{noise:.0f} пунктов.")
    if info["curve"]:
        print("  точность по ходу обучения: " + ", ".join(f"шаг {s_}: {a*100:.1f}%" for s_, a in info["curve"]))
    print(f"  Дообучение заняло {info['minutes']:.1f} мин.")
    print(f"  Размер весов (расчёт): {((n_all - n_w)*2 + n_w*0.2)/1e6:.0f} МБ "
          f"(таблицы в -1/0/+1 по 1.6 бита, остальное по 16 бит).")
    print("  Это один запуск. Скорость работы не меряли.")
    tag = "selftest" if args.selftest else args.ready_model.split("/")[-1]
    with open(os.path.join("results", f"22_ready_{tag}.json"), "w", encoding="utf-8") as f:
        json.dump({"model": tag, "args": vars(args), "info": info,
                   "results": {k_: {"total": v["total"], "acc": v["acc"]} for k_, v in results.items()}}, f,
                  ensure_ascii=False, indent=1)
    path = os.path.join("results", f"22_ready_{tag}_examples.txt")
    with open(path, "w", encoding="utf-8") as f:
        for j, ex in enumerate(test_raw[:60]):
            f.write(f"Договор: {ex['title'][:70]}\nПоле: {d19.FIELDS[ex['field']][0]}\n  юристы:  {ex['target']}\n")
            for key, r in results.items():
                f.write(f"  {key+':':<18s}{r['preds'][j]}\n")
            f.write("\n")
    print(f"  Примеры ответов: {path}")
    if args.selftest:
        print("\nСамопроверка пройдена. Цифры здесь ничего не значат: модель крошечная и необученная.")


def parse_variant(args, key):
    """Вариант со своими настройками: bitdistill@gamma=1e3+lr_bit=1e-4 -> (режим, настройки, строка настроек)."""
    mode, _, overrides = key.partition("@")
    a = copy.copy(args)
    for item in filter(None, overrides.split("+")):
        k, v = item.split("=")
        cur = getattr(args, k)
        if isinstance(cur, bool):
            val = v not in ("0", "False", "false")
        elif isinstance(cur, int):
            val = int(float(v))
        elif isinstance(cur, float):
            val = float(v)
        else:
            val = v
        setattr(a, k, val)
    return mode, a, overrides


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="BitDistill (стадии 1 и 3): модель в веса -1/0/+1")
    ap.add_argument("--task", default="contracts", choices=["contracts", "sst2", "mnli"])
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--run", default="", help="что учить через запятую: sft,bitdistill (по умолчанию зависит от задачи)")
    ap.add_argument("--data", default="", help="путь к CUADv1.json")
    ap.add_argument("--n_train", type=int, default=0, help="сколько учебных примеров (0 — по умолчанию для задачи)")
    ap.add_argument("--n_test", type=int, default=0)
    ap.add_argument("--max_chars", type=int, default=3000)
    ap.add_argument("--max_tokens", type=int, default=1100)
    # учитель
    ap.add_argument("--steps", type=int, default=800, help="договоры: шагов обычного дообучения учителя (как в опытах 19 и 21)")
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--last_k", type=int, default=4)
    ap.add_argument("--epochs_fp", type=float, default=1, help="классификация: проходов для учителя")
    ap.add_argument("--lr_fp", type=float, default=2e-5)
    # ученик
    ap.add_argument("--epochs", type=int, default=0, help="проходов для ученика (0 — по умолчанию для задачи)")
    ap.add_argument("--batch", type=int, default=0)
    ap.add_argument("--lr_bit", type=float, default=2e-4)
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--act_bits", type=int, default=8, help="бит на входы таблиц; 0 — не трогать входы")
    ap.add_argument("--no_subln", action="store_true")
    ap.add_argument("--subln_init", default="calib", choices=["calib", "ones"])
    ap.add_argument("--tau", type=float, default=5.0)
    ap.add_argument("--lam", type=float, default=-1, help="вес KD (по статье: 1 для генерации, 10 для классификации)")
    ap.add_argument("--gamma", type=float, default=-1, help="вес AD (по статье: 1e3 для генерации, 1e5 для классификации)")
    ap.add_argument("--ad_layer", type=int, default=-1, help="на каком слое сверять внимание (-1 — последний)")
    ap.add_argument("--extra_text", action="store_true", help="договоры: каждый второй шаг на куске договора без ответа")
    ap.add_argument("--kd_positions", type=int, default=256)
    ap.add_argument("--w_lo", type=int, default=-1, help="наименьшее разрешённое значение веса (по умолчанию -1)")
    ap.add_argument("--w_hi", type=int, default=1, help="наибольшее разрешённое значение веса (1 — это -1/0/+1; 2 — добавить +2)")
    ap.add_argument("--synth", default="none", choices=["none", "mix", "lex", "ood", "both", "gen", "genlex", "real", "realgold"],
                    help="классификация: добавить изготовленные входы с ответами учителя (mix — склейка и порча "
                         "настоящих фраз, lex — то же со словами из словаря, ood — предложения из договоров, "
                         "both — пополам lex и ood, gen — фразы пишет сама исходная модель, "
                         "genlex — то же, но с заданным случайным словом, real — остальные настоящие фразы набора "
                         "без их разметки, ответы даёт учитель, realgold — они же с настоящей разметкой)")
    ap.add_argument("--blockfit", type=int, default=0,
                    help="опыт I: сколько шагов послойной подгонки сделать перед обучением ученика (0 — не делать)")
    ap.add_argument("--pin_first", type=int, default=0,
                    help="опыт J: 1 — на первом токене ученик подставляет готовый выход слоёв учителя (таблица около 43 КБ)")
    ap.add_argument("--skip_train", type=int, default=0,
                    help="1 — после послойной подгонки не делать обучение с ответами (оно на малых данных вредит)")
    ap.add_argument("--blockfit_lr", type=float, default=1e-4, help="скорость обучения послойной подгонки")
    ap.add_argument("--gen_only", type=int, default=0,
                    help="только проверить, что пишет исходная модель: написать N фраз видом --synth и выйти")
    ap.add_argument("--gen_batch", type=int, default=128, help="сколько затравок модель продолжает за раз")
    ap.add_argument("--gen_tokens", type=int, default=96, help="сколько токенов модель дописывает к одной затравке")
    ap.add_argument("--gen_temp", type=float, default=1.0, help="temperature при написании входов")
    ap.add_argument("--gen_top_p", type=float, default=0.95, help="top-p при написании входов")
    ap.add_argument("--synth_n", type=int, default=0, help="сколько изготовить (0 — столько, чтобы всего стало 67349)")
    ap.add_argument("--eval_every", type=int, default=0, help="проверка каждые N проходов (0 — по умолчанию для задачи)")
    ap.add_argument("--log_every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--selftest", action="store_true")
    # точка сравнения: готовая троичная модель
    ap.add_argument("--ready_model", default="", help="например microsoft/bitnet-b1.58-2B-4T-bf16: доучить её на договорах")
    ap.add_argument("--epochs_ready", type=int, default=3)
    ap.add_argument("--lr_ready", type=float, default=1e-4)
    args = ap.parse_args()

    gen = args.task == "contracts"
    args.epochs = args.epochs or (15 if gen else 2 if args.task == "sst2" else 1)
    args.batch = args.batch or (4 if gen else 32)
    args.lam = args.lam if args.lam >= 0 else (1.0 if gen else 10.0)
    args.gamma = args.gamma if args.gamma >= 0 else (1e3 if gen else 1e5)
    args.eval_every = args.eval_every or (5 if gen else 1)
    modes = [m for m in (args.run or ("bitdistill" if gen else "sft,bitdistill")).split(",") if m]
    if args.selftest:
        args.steps, args.max_chars, args.last_k, args.epochs, args.batch = 40, 700, 2, 2, 4
        args.log_every, args.eval_every, args.epochs_fp = 5, 1, 2
        if not gen:                      # игрушечная классификация: учим дольше, чтобы было видно, что обучение идёт
            args.epochs, args.epochs_fp, args.lr_fp, args.lr_bit, args.log_every, args.eval_every = 12, 12, 2e-3, 2e-3, 48, 4
        if not args.run:
            modes = ["sft", "bitdistill"]
    torch.manual_seed(args.seed)
    d19 = load_demo19()
    device = "cpu" if args.selftest else d19.pick_device()
    os.makedirs("results", exist_ok=True)
    if args.ready_model:
        if args.selftest:
            args.epochs_ready, args.eval_every = 2, 1
        return run_ready(args, d19, device)
    tag = "selftest" if args.selftest else args.model.split("/")[-1]
    if args.gen_only:
        print(f"Задача: {args.task}. Устройство: {device}. Только проверка: что пишет исходная модель. Обучения не будет.")
    else:
        print(f"Задача: {args.task}. Устройство: {device}. Запускаем: учитель, {', '.join(modes)}.")

    # ---- данные и модель -------------------------------------------------
    if gen:
        docs = d19.load_cuad(args.data)
        random.Random(args.seed).shuffle(docs)
        n_test, n_train = (8, 24) if args.selftest else (args.n_test or 60, args.n_train or 440)
        test_raw = d19.build_examples(docs[:n_test], args.max_chars)
        train_raw = d19.build_examples(docs[n_test:n_test + n_train], args.max_chars)
        print(f"Договоров для обучения {n_train} ({len(train_raw)} вопросов), для проверки {n_test} ({len(test_raw)} вопросов).")
    written = {}                              # входы, написанные самой моделью: (вид, synth_n) -> список фраз
    print("\n1. Исходная модель" if args.gen_only else "\n1. Учитель: обычная модель, дообученная на задаче")
    if args.selftest:
        _, tok = d19.tiny_model_for_selftest(train_raw + test_raw if gen else
                                             [dict(text="the agreement is good great fine strong bad poor weak wrong "
                                                        "positive negative yes maybe no Review Sentiment Premise Hypothesis")])
        teacher = tiny_qwen(tok)
    else:
        teacher, tok = d19.load_model(args.model)
    teacher.to(device)
    cfg = teacher.config
    head_dim = cfg.hidden_size // cfg.num_attention_heads
    blocks_t = find_blocks(teacher)

    if gen:
        train_ex = contract_examples(d19, tok, train_raw)
        cache = os.path.join("results", f"21_teacher_{tag}_k{args.last_k}_s{args.steps}_n{n_train}_seed{args.seed}.pt")
        if os.path.exists(cache) and not args.selftest:
            for i, state in torch.load(cache, map_location="cpu").items():
                blocks_t[i].load_state_dict(state)
            print(f"  дообученные слои взяты из файла {cache}")
        else:
            d19.finetune(teacher, tok, train_raw, device, args.steps, args.lr, args.last_k, args.seed)
            if not args.selftest:
                n = len(blocks_t)
                torch.save({i: {k: v.detach().cpu() for k, v in blocks_t[i].state_dict().items()}
                            for i in range(n - args.last_k, n)}, cache)

        def evaluate(model):
            with frozen(model):
                return d19.evaluate(model, tok, test_raw, device)

        def score(model):
            return evaluate(model)["total"]
    else:
        train_ex, test_ex, lab_ids, train_rows, lab_prefix = load_cls(args.task, tok, args.n_train, args.n_test,
                                                                      args.seed, args.selftest)
        print(f"  учебных примеров {len(train_ex)}, проверочных {len(test_ex)}")
        # Входы, которые модель пишет сама, делаем сейчас: пока она ещё не дообучена на задаче и пишет связный текст.
        want = []
        if args.gen_only:
            want.append((args.synth if args.synth in ("gen", "genlex") else "gen", args.gen_only, args.gen_only))
        else:
            for key in modes:
                _, a_, _ = parse_variant(args, key)
                if a_.synth in ("gen", "genlex"):
                    want.append((a_.synth, a_.synth_n, a_.synth_n or max(0, 67349 - len(train_ex))))
        for kind, n_key, n_s in want:
            if (kind, n_key) in written:
                continue
            print(f"\n  Исходная модель пишет входы (вид {kind}, нужно {n_s}); учитель пока не дообучен")
            lexicon = tokenizer_lexicon(tok) if kind == "genlex" else None
            texts = write_inputs(kind, n_s, train_rows, teacher, tok, device, args.seed, lexicon,
                                 batch=4 if args.selftest else args.gen_batch,
                                 max_new=24 if args.selftest else args.gen_tokens,
                                 temperature=args.gen_temp, top_p=args.gen_top_p,
                                 max_rounds=2 if args.selftest else 0)
            written[(kind, n_key)] = texts
            path = os.path.join("results", f"22_written_{kind}{'_selftest' if args.selftest else ''}.txt")
            with open(path, "w", encoding="utf-8") as f:
                f.write("\n".join(texts) + "\n")
            print(f"  все написанные входы сохранены в {path}; первые десять:")
            for t_ in texts[:10]:
                print(f"    {t_[:120]}")
        if args.gen_only:
            print("\nПроверка написания входов закончена. Обучение не запускалось.")
            return
        if want:
            print()
        train(teacher, None, train_ex, tok, device, args, "fp", max(1, round(args.epochs_fp)), args.lr_fp,
              args.batch, head_dim, title="обычное дообучение")

        def evaluate(model):
            with frozen(model):
                return dict(total=eval_cls(model, test_ex, lab_ids, tok, device))

        def score(model):
            return evaluate(model)["total"]

    for p in teacher.parameters():
        p.requires_grad_(False)
    teacher.eval()
    results = {"teacher": evaluate(teacher)}
    if gen:
        d19.show("обычная", results["teacher"])
    else:
        print(f"  обычная: {results['teacher']['total']*100:.2f}%")

    # ---- ученики ---------------------------------------------------------
    info = {}
    synth_cache = {}
    names = {"sft": "просто доучили (-1/0/+1, только CE)", "bitdistill": "BitDistill (SubLN + KD + AD)"}
    for i, key in enumerate(modes, 2):
        mode, a, overrides = parse_variant(args, key)
        print(f"\n{i}. {names[mode]}" + (f"  [{overrides}]" if overrides else ""))
        use_subln = mode == "bitdistill" and not a.no_subln
        batch = a.batch
        examples_v = train_ex
        if not gen and a.synth != "none":
            ck = (a.synth, a.synth_n)
            if ck not in synth_cache:
                n_s = a.synth_n or max(0, 67349 - len(train_ex))
                if a.synth in ("ood", "both"):
                    if args.selftest:
                        words = "the agreement is good great fine strong bad poor weak wrong positive negative yes maybe no".split()
                        r_ = random.Random(5)
                        ood_texts = [". ".join(" ".join(r_.choice(words) for _ in range(r_.randint(4, 9))) for _ in range(40))]
                    else:
                        ood_texts = [d["paragraphs"][0]["context"] for d in d19.load_cuad(args.data)]
                else:
                    ood_texts = None
                texts_v = written.get(ck)
                if a.synth in ("real", "realgold"):       # опыт H: настоящие входы без разметки
                    rest = load_cls.rest[:n_s]
                    if len(rest) < n_s:
                        print(f"  настоящих примеров вне учебных только {len(rest)} (нужно {n_s}): берём сколько есть")
                    texts_v = [r["sentence"] for r in rest]
                synth_cache[ck] = synth_examples(a.synth, n_s, train_rows, CLS[args.task], tok, lab_ids, lab_prefix,
                                                 teacher, device, args.seed, ood_texts, texts=texts_v)
                if a.synth in ("real", "realgold"):
                    gold = [int(r["label"]) for r in rest]
                    agree = sum(int(e["label"] == g) for e, g in zip(synth_cache[ck], gold)) / max(1, len(gold))
                    print(f"  ответы учителя на этих настоящих входах совпадают с разметкой в {agree*100:.1f}% случаев")
                    if a.synth == "realgold":
                        for e, g in zip(synth_cache[ck], gold):
                            e["a_ids"], e["label"] = [lab_ids[g]], g
                        print("  вариант realgold: ответы учителя заменены настоящей разметкой (учитель для KD и AD тот же)")
            examples_v = train_ex + synth_cache[ck]
            print(f"  ученик учится на {len(train_ex)} настоящих и {len(synth_cache[ck])} изготовленных примерах")
        LEVELS[:] = [a.w_lo, a.w_hi]
        n_lev = a.w_hi - a.w_lo + 1
        if n_lev != 3:
            print(f"  разрешённые значения весов: {list(range(a.w_lo, a.w_hi + 1))} "
                  f"({n_lev} значений, {math.log2(n_lev):.2f} бита на вес вместо 1.58)")
        while True:
            student, n_tab = make_student(teacher, use_subln, a.act_bits)
            if use_subln:
                if a.subln_init == "calib":
                    k = calibrate_subln(student, teacher, train_ex, tok, device)
                    print(f"  SubLN вставлен в {k} местах, множители выставлены по величине входов у учителя")
                else:
                    print("  SubLN вставлен, множители равны 1 (как в статье)")
            n_w = sum(m.weight.numel() for m in bit_layers(student))
            print(f"  в -1/0/+1 переведено {n_tab} таблиц во всех {len(find_blocks(student))} слоях: {n_w/1e6:.1f} млн весов; "
                  f"входы таблиц: {a.act_bits or 'без изменений'} бит")
            if mode == "bitdistill":
                print(f"  веса слагаемых: KD {a.lam:g}, AD {a.gamma:g}; скорость обучения {a.lr_bit:g}")
            extra = None
            if gen and a.extra_text and mode == "bitdistill":
                extra = [d["paragraphs"][0]["context"] for d in docs[n_test:n_test + n_train]]
                print("  каждый второй шаг идёт на куске учебного договора без ответа")
            if a.pin_first:
                pin_first_token(student, teacher, examples_v, device)
            oom = False
            try:
                fit = None
                if a.blockfit:
                    fit = block_fit(student, teacher, examples_v, tok, device, 5 if args.selftest else a.blockfit,
                                    a.blockfit_lr, batch, args.seed, log_every=a.log_every)
                    fit["acc"] = score(student)
                    print(f"  точность сразу после послойной подгонки, до обучения с ответами: {fit['acc']*100:.2f}%", flush=True)
                if a.skip_train:
                    print("  обучение с ответами пропущено (--skip_train): ученик остаётся таким, каким вышел из подгонки")
                    student.eval()
                    info[key] = dict(minutes=fit["minutes"] if fit else 0.0, steps=0, curve=[], peak_gb=0.0, batch=batch)
                else:
                    info[key] = train(student, teacher, examples_v, tok, device, a, mode, a.epochs, a.lr_bit, batch,
                                      head_dim, ad_layer=a.ad_layer, extra_texts=extra, d19=d19, eval_fn=score, title=names[mode])
            except torch.cuda.OutOfMemoryError:
                oom = True
            if not oom:
                break
            if batch == 1:
                raise SystemExit("Не хватает памяти видеокарты даже при пачке из одного примера.")
            del student
            gc.collect()
            torch.cuda.empty_cache()
            batch = max(1, batch // 2)
            print(f"  НЕ ХВАТИЛО ПАМЯТИ видеокарты. Начинаю это обучение заново с пачкой {batch}.", flush=True)
        zeros = bake(student)
        print(f"  дробные веса выброшены; проверено: остались только значения {list(range(a.w_lo, a.w_hi + 1))} и множитель; нулей {zeros:.0f}%")
        results[key] = evaluate(student)
        info[key]["zeros"] = zeros
        if gen:
            d19.show(key, results[key])
        else:
            print(f"  {key}: {results[key]['total']*100:.2f}%")
        del student
        if device == "cuda":
            torch.cuda.empty_cache()

    # ---- итог ------------------------------------------------------------
    print("\n" + "=" * 100)
    print("ИТОГ. Точность на примерах, которых модели не видели")
    print("=" * 100)
    for key in ["teacher"] + modes:
        title = "обычная (учитель)" if key == "teacher" else key
        if gen:
            d19.show(title, results[key])
        else:
            print(f"  {title:<20s} {results[key]['total']*100:6.2f}%")
    n_q = len(test_raw) if gen else len(test_ex)
    noise = 100 * 2 * math.sqrt(0.25 / max(1, n_q))
    print(f"\n  Проверочных вопросов {n_q}. Случайный разброс около ±{noise:.0f} пунктов: разницу меньше этого считать нельзя.")
    for mode in modes:
        d = (results[mode]["total"] - results["teacher"]["total"]) * 100
        print(f"  {mode} против обычной: {d:+.1f} пункта. Обучение заняло {info[mode]['minutes']:.1f} мин.")
        if info[mode]["curve"]:
            print("    точность по ходу обучения: " + ", ".join(f"шаг {s}: {a*100:.1f}%" for s, a in info[mode]["curve"]))
    n_all = sum(p.numel() for p in teacher.parameters())
    n_w = sum(sum(t.weight.numel() for t in b.modules() if isinstance(t, nn.Linear)) for b in blocks_t)
    print(f"\n  Размер весов (расчёт): обычная модель {n_all*2/1e6:.0f} МБ; с весами -1/0/+1 во всех слоях "
          f"{((n_all - n_w)*2 + n_w*0.2)/1e6:.0f} МБ (таблица слов остаётся обычной).")
    print("  Это один запуск. Скорость работы не меряли. Стадии 2 из статьи здесь нет.")
    if args.task == "mnli" and not args.selftest:
        print("  Для сравнения, в статье для Qwen2.5-0.5B на MNLI: обычная 79.91, просто доучили 60.80, BitDistill 79.98.")
    if args.task == "sst2" and not args.selftest:
        print("  Для сравнения, в статье для Qwen3-0.6B на SST-2: обычная 94.21, просто доучили 79.92, BitDistill 94.30.")

    out = {"task": args.task, "model": tag, "args": vars(args),
           "results": {k: ({"total": v["total"], "acc": v.get("acc")}) for k, v in results.items()}, "info": info}
    name = f"22_bitdistill_{args.task}{'_selftest' if args.selftest else ''}"
    with open(os.path.join("results", name + ".json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    if gen:
        path = os.path.join("results", name + "_examples.txt")
        with open(path, "w", encoding="utf-8") as f:
            for j, ex in enumerate(test_raw[:60]):
                f.write(f"Договор: {ex['title'][:70]}\nПоле: {d19.FIELDS[ex['field']][0]}\n  юристы:  {ex['target']}\n")
                for key in ["teacher"] + modes:
                    f.write(f"  {key+':':<12s}{results[key]['preds'][j]}\n")
                f.write("\n")
        print(f"  Примеры ответов: {path}")
    if args.selftest:
        print("\nСамопроверка пройдена: все части запускаются. Цифры здесь ничего не значат: модель крошечная и необученная.")


if __name__ == "__main__":
    main()
