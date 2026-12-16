"""Опыт X: наш способ против CAT-Q на Qwen3-1.7B (SST-2, 1163 входа без разметки).

CAT-Q (Intel Labs China, 2026) выложил готовые веса Qwen3-1.7B в -1/0/+1: один множитель на каждые 128 весов строки,
обучение 60 эпох на 512 общих текстах C4. Кода обучения нет, есть веса (файл GGUF, тип Q2_0).

Вопрос. Наш ученик начинается с простого округления весов учителя. Лучше ли начинать с хорошей общей троичной модели
(CAT-Q) и подгонять её под задачу той же подгонкой на 1163 входах? Если да, то наш вклад — быстрая подгонка под задачу
поверх чужих общих весов. Если нет, то для одной задачи общая троичная модель не нужна.

Учитель: Qwen3-1.7B, дообученный на 1163 примерах SST-2 (как в прошлых опытах). Ученики (у всех веса -1/0/+1,
множитель на каждые 128 весов, множители тоже учатся, входы слоёв 8 бит):
  cat  — веса CAT-Q, нормировки от учителя, затем послойная подгонка 2000 шагов на 1163 входах;
  ours — округление весов учителя, затем та же подгонка.
Затем (если --joint_steps > 0) у обоих общая фаза на 16384 неразмеченных фразах, как в опыте T.
Для справки: исходная Qwen3-1.7B без дообучения и CAT-Q как есть (без подгонки, вход 16 и 8 бит) отвечают на SST-2
без примеров (zero-shot).

Запуск:  python3 35_x.py            полный
         python3 35_x.py --selftest  самопроверка на крошечной модели и самодельном GGUF (цифры ничего не значат)
"""
import argparse
import gc
import importlib.util
import json
import math
import os
import random
import struct
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("t33", os.path.join(HERE, "33_t.py"))
t33 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(t33)
o29, m27, bd = t33.o29, t33.m27, t33.bd

GROUP = 128
CATQ_REPO, CATQ_FILE = "IntelLabsChina/CAT-Q", "qwen3-1.7b/Qwen3-1.7B-catq-q2_0.gguf"
HF2GGUF = {"self_attn.q_proj": "attn_q", "self_attn.k_proj": "attn_k", "self_attn.v_proj": "attn_v",
           "self_attn.o_proj": "attn_output", "mlp.gate_proj": "ffn_gate", "mlp.up_proj": "ffn_up",
           "mlp.down_proj": "ffn_down"}

# ---------------------------------------------------------------------------
# Множитель на каждые 128 весов строки, множители учатся: s = s0 * exp(r), r начинается с нуля.
# Так шаг обучения меняет множитель на долю от него самого, а не на одну и ту же величину.
# ---------------------------------------------------------------------------
_quant_w_prev = bd.BitLinear.quant_w


class _GroupTernary(torch.autograd.Function):
    """Округление с множителем на 128 весов, экономное по памяти: для обратного хода хранятся только коды (int8).
    Вперёд: q * s (сразу в 16 битах, если идёт расчёт в 16 битах). Назад: к весам градиент как без округления,
    к r (множитель s = s0 * exp(r)) градиент сумма(g * q) * s по группе."""

    @staticmethod
    def forward(ctx, w, s0, r, lo, hi, out_dtype):
        out, inn = w.shape
        s = (s0 * torch.exp(r)).unsqueeze(-1)
        q = (w.view(out, inn // GROUP, GROUP) / s).round_().clamp_(lo, hi).to(torch.int8)
        ctx.save_for_backward(q, s0, r)
        ctx.w_dtype = w.dtype
        return (q.to(s.dtype) * s).view(out, inn).to(out_dtype)

    @staticmethod
    def backward(ctx, g):
        q, s0, r = ctx.saved_tensors
        out, ng, _ = q.shape
        s = s0 * torch.exp(r)
        g_r = (g.view(out, ng, GROUP).float() * q.float()).sum(-1) * s
        return g.to(ctx.w_dtype), None, g_r, None, None, None


def quant_w(self):
    if not hasattr(self, "g_r"):
        return _quant_w_prev(self)
    w = self.weight
    dev = w.device.type
    fast = torch.is_autocast_enabled(dev)
    if fast:
        out_dtype = torch.get_autocast_dtype(dev)
    elif dev == "cuda" and not torch.is_grad_enabled():      # проверка (frozen): копия весов в 16 битах, вдвое меньше памяти
        out_dtype = torch.bfloat16
    else:
        out_dtype = w.dtype
    return _GroupTernary.apply(w, self.g_s0, self.g_r, float(self.lo), float(self.hi), out_dtype)


bd.BitLinear.quant_w = quant_w


def _final_hidden(model, ids, mask):
    """Выход последнего слоя (после последней нормировки) без расчёта ответа по всему словарю."""
    return model.get_decoder()(input_ids=ids, attention_mask=mask.long()).last_hidden_state


def joint_light(student, teacher, examples, tok, device, steps, lr, batch, seed, log_every=250, eval_at=(),
                eval_fn=None, kl_on="last"):
    """Общая фаза (как 33_t.joint и 31_q.joint_seq), но экономная по памяти: распределение по словарю (lm_head)
    считается только там, где оно нужно для KL: на последнем токене (kl_on="last", классификация) или на токенах
    ответа (kl_on="answer", ответ словами). Цель: выход последнего слоя учителя на всех токенах кроме первого + KL."""
    blocks = bd.find_blocks(student)
    for p in student.parameters():
        p.requires_grad_(False)
    params = [p for b in blocks for p in b.parameters()]
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    amp = bd.autocast_for(device)
    rng = random.Random(seed + 11)
    warm = max(1, int(0.05 * steps))
    queue, t0, run, curve, skipped = [], time.time(), dict(h=[], kl=[]), [], 0
    head = student.get_output_embeddings()
    passes = steps * batch / max(1, len(examples))
    print(f"  общая фаза: {steps} шагов по {batch} входов, входов {len(examples)} (проходов {passes:.1f}), "
          f"разметка не используется", flush=True)
    student.train()
    teacher.eval()
    for step in range(1, steps + 1):
        if not queue:
            queue = bd.batches(examples, batch, rng)
        ids, mask, labels = bd.collate([examples[j] for j in queue.pop()], pad_id, device)
        for g in opt.param_groups:
            g["lr"] = lr * min(1.0, step / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / steps)))
        try:
            if kl_on == "last":
                sel = torch.zeros_like(mask, dtype=torch.bool)
                sel[torch.arange(ids.shape[0], device=ids.device), mask.long().sum(1) - 1] = True
            else:
                sel = torch.zeros_like(mask, dtype=torch.bool)
                sel[:, :-1] = labels[:, 1:] != -100                 # позиция t предсказывает токен ответа t+1
            with torch.no_grad(), amp:
                ht = _final_hidden(teacher, ids, mask)
                lt = head(ht[sel]).float() if sel.any() else None
            with amp:
                hs = _final_hidden(student, ids, mask)
                ls = head(hs[sel]).float() if sel.any() else None
            ht, hs32 = ht.float(), hs.float()
            mk = mask.float().clone()
            mk[:, 0] = 0.0
            e_h = (((hs32 - ht).pow(2).sum(-1) / (ht.pow(2).sum(-1) + 1e-6)) * mk).sum() / mk.sum()
            kl = F.kl_div(F.log_softmax(ls, -1), F.softmax(lt, -1), reduction="batchmean") if ls is not None else e_h * 0
            loss = e_h + kl
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            run["h"].append(e_h.item())
            run["kl"].append(kl.item())
        except torch.OutOfMemoryError:                              # слишком длинная пачка: пропускаем
            skipped += 1
            ht = hs = hs32 = lt = ls = loss = e_h = kl = None
            opt.zero_grad(set_to_none=True)
            gc.collect()
            torch.cuda.empty_cache()
            print(f"    шаг {step}: не хватило памяти на пачку длиной {ids.shape[1]} токенов, пропущена (всего {skipped})",
                  flush=True)
            continue
        if (step % log_every == 0 or step == steps) and run["h"]:
            k = min(len(run["h"]), log_every)
            print(f"    шаг {step:5d} из {steps}  ошибка последнего слоя {sum(run['h'][-k:])/k:.4f}  "
                  f"KL ответа {sum(run['kl'][-k:])/k:.4f}  ({time.time()-t0:.0f} с)", flush=True)
        if eval_fn is not None and step in eval_at:
            student.eval()
            res = eval_fn(student)
            curve.append((step,) + (tuple(res) if isinstance(res, (tuple, list)) else (res,)))
            print(f"    проверка после шага {step}: {res}", flush=True)
            student.train()
    student.eval()
    del opt
    k = max(1, min(50, len(run["h"])))
    return dict(minutes=(time.time() - t0) / 60, steps=steps, passes=passes, n_inputs=len(examples), curve=curve,
                skipped=skipped, h=sum(run["h"][-k:]) / k, kl=sum(run["kl"][-k:]) / k)


def set_groups(model, scales=None):
    """Включает множитель на 128 весов в каждой таблице ученика. scales: {id(слоя): тензор (out, inn/128)}."""
    for m in bd.bit_layers(model):
        w = m.weight.data
        out, inn = w.shape
        assert inn % GROUP == 0, f"ширина входа {inn} не делится на {GROUP}"
        if scales is not None and id(m) in scales:
            s0 = scales[id(m)].to(w.device, torch.float32)
        else:
            s0 = w.view(out, inn // GROUP, GROUP).abs().mean(-1).float()  # absmean каждой группы
        s0 = s0.clamp(min=1e-8)
        if hasattr(m, "g_s0"):
            m.g_s0.copy_(s0)
            m.g_r.data.zero_()
        else:
            m.register_buffer("g_s0", s0)
            m.g_r = nn.Parameter(torch.zeros_like(s0))


def bits_per_weight(model):
    bits, total = 0.0, 0
    for m in bd.bit_layers(model):
        n = m.weight.numel()
        bits += n * math.log2(3) + 16 * (n // GROUP)
        total += n
    return bits / max(1, total)


# ---------------------------------------------------------------------------
# Чтение GGUF без сторонних библиотек: в пакете gguf нет типа 42 (Q2_0 из CAT-Q).
# ---------------------------------------------------------------------------
GGML_F32, GGML_F16, GGML_BF16, GGML_Q2_0 = 0, 1, 30, 42
Q2_BLOCK = 2 + GROUP // 4                                               # 34 байта: fp16-множитель и 128 кодов по 2 бита


def read_gguf(path):
    data = np.memmap(path, dtype=np.uint8, mode="r")
    pos = 0

    def take(fmt):
        nonlocal pos
        n = struct.calcsize(fmt)
        v = struct.unpack_from("<" + fmt, data, pos)
        pos += n
        return v[0] if len(v) == 1 else v

    def string():
        nonlocal pos
        n = take("Q")
        s = bytes(data[pos:pos + n]).decode("utf-8", errors="replace")
        pos += n
        return s

    scalar = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}

    def value(t):
        if t in scalar:
            return take(scalar[t])
        if t == 8:
            return string()
        if t == 9:
            it, n = take("I"), take("Q")
            return [value(it) for _ in range(n)]
        raise ValueError(f"неизвестный тип значения {t}")

    if bytes(data[:4]) != b"GGUF":
        raise ValueError(f"{path}: это не GGUF")
    pos = 4
    version, n_t, n_kv = take("I"), take("Q"), take("Q")
    kv = {}
    for _ in range(n_kv):
        k = string()
        kv[k] = value(take("I"))
    infos = []
    for _ in range(n_t):
        name = string()
        nd = take("I")
        dims = [take("Q") for _ in range(nd)]
        infos.append((name, dims, take("I"), take("Q")))
    align = int(kv.get("general.alignment", 32))
    start = (pos + align - 1) // align * align
    tensors = {}
    for name, dims, typ, off in infos:
        n = int(np.prod(dims))
        nbytes = {GGML_F32: 4 * n, GGML_F16: 2 * n, GGML_BF16: 2 * n, GGML_Q2_0: n // GROUP * Q2_BLOCK}.get(typ)
        tensors[name] = dict(dims=dims, type=typ, raw=None if nbytes is None else data[start + off:start + off + nbytes])
    return kv, tensors, version


def decode_q2_0(raw, out, inn):
    """Коды (out, inn) int8 в -1/0/+1 и множители (out, inn/128) float32. Устройство блока — как в q2_0.py CAT-Q."""
    b = np.asarray(raw).reshape(-1, Q2_BLOCK)
    d = b[:, :2].copy().view(np.float16).astype(np.float32).reshape(out, inn // GROUP)
    sh = b[:, 2:].reshape(b.shape[0], -1, 1) >> np.array([0, 2, 4, 6], dtype=np.uint8).reshape(1, 1, 4)
    codes = ((sh & 3).reshape(out, inn).astype(np.int8) - 1)
    return codes, d


def encode_q2_0(codes, scales):
    """Обратное к decode_q2_0 (нужно только для самопроверки)."""
    out, inn = codes.shape
    lv = (codes.astype(np.int8) + 1).astype(np.uint8).reshape(-1, GROUP // 4, 4)
    qs = lv[..., 0] | (lv[..., 1] << 2) | (lv[..., 2] << 4) | (lv[..., 3] << 6)
    d = scales.astype(np.float16).reshape(-1, 1).view(np.uint8)
    return np.concatenate([d, qs], axis=-1).reshape(-1)


def write_gguf(path, tensors):
    """Крошечный писатель GGUF v3 (только для самопроверки): tensors = {имя: (тип, dims, байты)}."""
    def s(x):
        b = x.encode()
        return struct.pack("<Q", len(b)) + b
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), 1) + s("general.architecture") + struct.pack("<I", 8) + s("qwen3")
    off, infos, blobs = 0, b"", []
    for name, (typ, dims, blob) in tensors.items():
        infos += s(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims) + struct.pack("<IQ", typ, off)
        pad = (-len(blob)) % 32
        blobs.append(blob + b"\0" * pad)
        off += len(blob) + pad
    body = head + infos
    body += b"\0" * ((-len(body)) % 32)
    with open(path, "wb") as f:
        f.write(body + b"".join(blobs))


def catq_weights(path, model):
    """{"номер слоя.имя таблицы": (коды, множители)} для всех таблиц в слоях модели. Проверяет имена и размеры."""
    kv, tensors, version = read_gguf(path)
    arch = kv.get("general.architecture")
    print(f"  GGUF v{version}, архитектура {arch}, тензоров {len(tensors)}")
    found = {}
    for i, block in enumerate(bd.find_blocks(model)):
        for hf, gg in HF2GGUF.items():
            mod = block.get_submodule(hf)
            t = tensors.get(f"blk.{i}.{gg}.weight")
            if t is None:
                raise SystemExit(f"в GGUF нет blk.{i}.{gg}.weight")
            out, inn = mod.out_features, mod.in_features
            if t["type"] != GGML_Q2_0 or list(t["dims"]) != [inn, out]:
                raise SystemExit(f"blk.{i}.{gg}: тип {t['type']}, размер {t['dims']}, ждали Q2_0 и {[inn, out]}")
            found[f"{i}.{hf}"] = decode_q2_0(t["raw"], out, inn)
    return found


def load_catq(model, found, device):
    """Кладёт веса CAT-Q в ученика: «дробные» веса = множитель * код, так что округление даёт ровно коды CAT-Q.
    Возвращает сходство (cos) с весами, которые были в ученике до этого: проверка, что таблицы не перепутаны."""
    scales, cos = {}, []
    named = [(f"{i}.{hf}", b.get_submodule(hf)) for i, b in enumerate(bd.find_blocks(model)) for hf in HF2GGUF]
    if len(named) != len(bd.bit_layers(model)):
        raise SystemExit("в слоях есть таблицы, которых нет в GGUF")
    for key, m in named:
        codes, d = found[key]
        out, inn = codes.shape
        c = torch.from_numpy(codes.astype(np.float32)).to(device)
        s = torch.from_numpy(d).to(device)
        w = (c.view(out, inn // GROUP, GROUP) * s.unsqueeze(-1)).view(out, inn)
        old = m.weight.data.float()
        cos.append(torch.nn.functional.cosine_similarity(w.flatten(), old.flatten(), dim=0).item())
        m.weight.data.copy_(w.to(m.weight.dtype))
        scales[id(m)] = s
    set_groups(model, scales)
    for m in bd.bit_layers(model):                                      # округление должно вернуть ровно веса CAT-Q
        if not torch.equal(m.quant_w().detach(), m.weight.data):
            raise SystemExit("округление не воспроизводит веса CAT-Q")
    return cos


def fetch_catq(selftest_path=None):
    if selftest_path:
        return selftest_path
    from huggingface_hub import hf_hub_download
    print(f"  скачиваю {CATQ_REPO}/{CATQ_FILE} (около 1 ГБ, один раз)...", flush=True)
    return hf_hub_download(CATQ_REPO, CATQ_FILE)


def tiny_qwen3(tok):
    from transformers import Qwen3Config, Qwen3ForCausalLM
    cfg = Qwen3Config(vocab_size=len(tok), hidden_size=128, intermediate_size=256, num_hidden_layers=3,
                      num_attention_heads=2, num_key_value_heads=1, head_dim=64, max_position_embeddings=4096,
                      tie_word_embeddings=True, bos_token_id=None, eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
    model = Qwen3ForCausalLM(cfg)
    model.model.embed_tokens.weight.data.mul_(20)
    return model


def fake_catq(model, path):
    """Самопроверка: делаем GGUF «как у CAT-Q» из округления весов модели с чуть изменёнными множителями."""
    tensors = {}
    for i, block in enumerate(bd.find_blocks(model)):
        for hf, gg in HF2GGUF.items():
            w = block.get_submodule(hf).weight.data.float().cpu()
            out, inn = w.shape
            s = w.view(out, inn // GROUP, GROUP).abs().mean(-1)
            codes = (w.view(out, inn // GROUP, GROUP) / s.unsqueeze(-1)).round().clamp(-1, 1).view(out, inn)
            s = s * 1.1
            blob = encode_q2_0(codes.numpy().astype(np.int8), s.numpy()).tobytes()
            tensors[f"blk.{i}.{gg}.weight"] = (GGML_Q2_0, [inn, out], blob)
            back_c, back_s = decode_q2_0(np.frombuffer(blob, dtype=np.uint8), out, inn)
            assert np.array_equal(back_c, codes.numpy().astype(np.int8))
            assert np.allclose(back_s, s.numpy().astype(np.float16).astype(np.float32))
    tensors["token_embd.weight"] = (GGML_F32, [model.config.hidden_size, model.config.vocab_size],
                                    np.zeros(model.config.hidden_size * model.config.vocab_size, np.float32).tobytes())
    write_gguf(path, tensors)
    return path


def new_student(teacher):
    """Ученик: копия учителя, слои в 32 битах (у учителя они могут быть в 16)."""
    student, _ = bd.make_student(teacher, False, 8)
    for b in bd.find_blocks(student):
        b.float()
    return student


def set_act_bits(model, bits):
    for m in bd.bit_layers(model):
        m.act_bits = bits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--only", default="cat,ours")
    ap.add_argument("--fit_steps", type=int, default=2000)
    ap.add_argument("--joint_steps", type=int, default=2000, help="0 — без общей фазы")
    ap.add_argument("--joint_n", type=int, default=16384)
    ap.add_argument("--joint_lr", type=float, default=2e-5)
    ap.add_argument("--n_test", type=int, default=0)
    ap.add_argument("--task", default="sst2", choices=["sst2", "mnli", "qnli"])
    ap.add_argument("--n_teacher", type=int, default=1163, help="размеченных примеров для дообучения учителя")
    ap.add_argument("--n_fit", type=int, default=1163, help="входов без разметки для подгонки ученика")
    ap.add_argument("--teacher_batch", type=int, default=32)
    ap.add_argument("--fit_batch", type=int, default=32)
    ap.add_argument("--fit_seed", type=int, default=1, help="порядок примеров в подгонке и общей фазе (повтор: 2)")
    cli = ap.parse_args()
    args = m27.defaults(cli.selftest)
    args.model, args.n_test = cli.model, cli.n_test
    args.task = cli.task
    if not cli.selftest:
        args.n_train = cli.n_teacher
    steps = 6 if cli.selftest else cli.fit_steps
    jsteps = (8 if cli.joint_steps else 0) if cli.selftest else cli.joint_steps
    torch.manual_seed(args.seed)
    d19 = bd.load_demo19()
    device = "cpu" if cli.selftest else d19.pick_device()
    os.makedirs("results", exist_ok=True)
    tag = "selftest" if cli.selftest else cli.task
    print(f"Опыт X: наш способ против CAT-Q ({args.model}), задача {cli.task}, учителю {cli.n_teacher} примеров с разметкой, "
          f"ученику {cli.n_fit} входов без разметки. Устройство: {device}.")
    report = {"model": args.model, "fit_seed": cli.fit_seed, "variants": {}}

    def save(name):
        with open(os.path.join("results", f"35_x_{cli.task}_{name}.json" if name == "partial" else f"35_x_{name}.json"),
                  "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=1)

    print("\n1. Исходная модель и данные")
    if cli.selftest:
        _, tok = d19.tiny_model_for_selftest([dict(text="the agreement is good great fine strong bad poor weak wrong "
                                                        "positive negative yes maybe no Review Sentiment Premise Hypothesis "
                                                        "Question Sentence Does the sentence answer question is it")])
        base = tiny_qwen3(tok)
    else:
        base, tok = d19.load_model(args.model)
    base.to(device)
    cfg = base.config
    head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    train_ex, test_ex, lab_ids, train_rows, lab_prefix = bd.load_cls(args.task, tok, args.n_train, args.n_test,
                                                                    args.seed, cli.selftest)
    noise = 100 * 2 * math.sqrt(0.25 / max(1, len(test_ex)))
    acc = lambda model, ref=None: (m27.accuracy(p := m27.answers(model, test_ex, lab_ids, tok, device), test_ex),
                                   None if ref is None else m27.agreement(p, ref), p)
    b_acc, _, _ = acc(base)
    report["base_zero_shot"] = b_acc
    print(f"  исходная модель без дообучения (zero-shot): {b_acc:.2f}%")

    print("\n2. CAT-Q как есть (без подгонки, без примеров)")
    gpath = fetch_catq(fake_catq(base, os.path.join("results", "35_x_fake.gguf")) if cli.selftest else None)
    probe, _ = bd.make_student(base, False, 8)
    found = catq_weights(gpath, probe)
    cos = load_catq(probe, found, device)
    print(f"  сходство весов CAT-Q с исходными (cos): среднее {sum(cos)/len(cos):.3f}, худшая таблица {min(cos):.3f}")
    if min(cos) < 0.5:
        raise SystemExit("веса CAT-Q не похожи на исходные: таблицы перепутаны или файл не тот. Останавливаюсь.")
    set_act_bits(probe, 0)
    c16, _, _ = acc(probe)
    set_act_bits(probe, 8)
    c8, _, _ = acc(probe)
    report.update(catq_zero_shot_a16=c16, catq_zero_shot_a8=c8, catq_cos=[min(cos), sum(cos) / len(cos)])
    print(f"  CAT-Q zero-shot: входы 16 бит {c16:.2f}%, входы 8 бит {c8:.2f}%  (исходная модель {b_acc:.2f}%)")
    del probe
    gc.collect()
    save("partial")

    print(f"\n3. Учитель: исходная модель, дообученная на {len(train_ex)} примерах с разметкой")
    teacher = base
    bd.train(teacher, None, train_ex, tok, device, args, "fp", max(1, round(args.epochs_fp)), args.lr_fp,
             cli.teacher_batch if not cli.selftest else args.batch, head_dim, title="обычное дообучение")
    for p in teacher.parameters():
        p.requires_grad_(False)
    teacher.eval()
    if device == "cuda" or os.environ.get("BITDISTILL_TEST_AMP"):   # слои учителя в 16 битах: он не учится, а память нужна ученику
        for b in bd.find_blocks(teacher):
            b.to(torch.bfloat16)
        if device == "cuda":
            torch.cuda.empty_cache()
    t_acc, _, t_preds = acc(teacher)
    report.update(teacher=t_acc, noise=noise)
    print(f"  учитель: {t_acc:.2f}%  (шум около ±{noise:.0f} пунктов)")
    fit_ex = [dict(p_ids=e["p_ids"], a_ids=[]) for e in train_ex[:cli.n_fit]]
    fit_batch = args.batch if cli.selftest else cli.fit_batch
    rest = getattr(bd.load_cls, "rest", [])
    big = [dict(p_ids=e["p_ids"], a_ids=[]) for e in bd.cls_examples(rest, bd.CLS[args.task], tok, lab_ids, lab_prefix)]
    random.Random(5).shuffle(big)
    big = big[:(64 if cli.selftest else cli.joint_n)] or fit_ex * 8
    o29.ROW["on"] = False
    bd.LEVELS[:] = [-1, 1, 1]
    n_err, b_err = (16, 4) if cli.selftest else (256, 32)

    def ev(model):
        a, g, _ = acc(model, t_preds)
        return a, g

    snaps = {}
    plan = [v for v in ("cat", "ours") if v in cli.only.split(",")]
    for num, name in enumerate(plan, 4):
        title = {"cat": "веса CAT-Q + подгонка", "ours": "округление весов учителя + подгонка"}[name]
        print(f"\n{num}. Вариант «{name}»: {title}", flush=True)
        student = new_student(teacher)
        if name == "cat":
            c = load_catq(student, found, device)
            print(f"  сходство весов CAT-Q с весами учителя (cos): среднее {sum(c)/len(c):.3f}")
        else:
            set_groups(student)
        e = dict(title=title, bits_per_weight=bits_per_weight(student))
        e["acc_start"], e["agree_start"] = ev(student)
        print(f"  до подгонки: {e['acc_start']:.2f}%, совпадает с учителем {e['agree_start']:.1f}%  "
              f"(вес стоит {e['bits_per_weight']:.2f} бита)", flush=True)
        e["fit"] = bd.block_fit(student, teacher, fit_ex, tok, device, steps, args.blockfit_lr, fit_batch, cli.fit_seed,
                                log_every=500 if not cli.selftest else 3, own_after=steps // 2)
        e["acc_fit"], e["agree_fit"] = ev(student)
        errs = m27.layer_errors(student, teacher, test_ex, tok, device, n=n_err, batch=b_err)
        e["errors_fit"] = errs
        print(f"  после подгонки: {e['acc_fit']:.2f}% (до учителя {e['acc_fit'] - t_acc:+.1f}), совпадает с учителем "
              f"{e['agree_fit']:.1f}%; ошибка слоёв: вход от учителя {sum(errs['forced'])/len(errs['forced']):.3f}, "
              f"свой {sum(errs['free'])/len(errs['free']):.3f}", flush=True)
        report["variants"][name] = e
        save("partial")
        if device == "cuda":
            print(f"  память видеокарты: пик {torch.cuda.max_memory_allocated()/2**30:.1f} ГБ", flush=True)
        if jsteps:
            snaps[name] = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()
                           if not k.startswith(("model.embed_tokens", "lm_head", "model.norm"))}
        del student
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

    if jsteps:
        eval_at = {jsteps // 4, jsteps // 2, 3 * jsteps // 4, jsteps}
        for num, name in enumerate(plan, 4 + len(plan)):
            print(f"\n{num}. Вариант «{name}»: общая фаза на {len(big)} неразмеченных фразах", flush=True)
            student = new_student(teacher)
            set_groups(student)
            missing = student.load_state_dict(snaps.pop(name), strict=False)
            assert not [k for k in missing.missing_keys if "layers" in k], missing.missing_keys[:5]
            e = report["variants"][name]
            a_back, _ = ev(student)
            if abs(a_back - e["acc_fit"]) > 0.01:
                raise SystemExit(f"после восстановления {a_back:.2f}%, а было {e['acc_fit']:.2f}%: снимок не тот")
            e["joint"] = joint_light(student, teacher, big, tok, device, jsteps, cli.joint_lr, args.batch, cli.fit_seed,
                                     2 if cli.selftest else 250, eval_at, ev, kl_on="last")
            e["acc_joint"], e["agree_joint"] = ev(student)
            print(f"  после общей фазы: {e['acc_joint']:.2f}% (до учителя {e['acc_joint'] - t_acc:+.1f}), "
                  f"совпадает с учителем {e['agree_joint']:.1f}%", flush=True)
            save("partial")
            del student
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()
    bd.LEVELS[:] = [-1, 1]

    print("\n" + "=" * 100)
    print("ИТОГ опыта X")
    print("=" * 100)
    print(f"  модель {args.model}; учитель {t_acc:.2f}%; шум около ±{noise:.0f} пунктов ({len(test_ex)} вопросов)")
    print(f"  без дообучения (zero-shot): исходная {b_acc:.2f}%, CAT-Q как есть {c16:.2f}% (входы 16 бит), {c8:.2f}% (8 бит)")
    for name, e in report["variants"].items():
        line = (f"  {name:5s} старт {e['acc_start']:6.2f}% -> подгонка {e['acc_fit']:6.2f}% ({e['acc_fit'] - t_acc:+.1f}, "
                f"{e['fit']['minutes']:.1f} мин)")
        if "acc_joint" in e:
            curve = ", ".join(f"{c[0]}: {c[1]:.1f}" for c in e["joint"]["curve"])
            line += f" -> общая фаза {e['acc_joint']:6.2f}% ({e['acc_joint'] - t_acc:+.1f}; по ходу {curve})"
        print(line)
    save(tag)
    if cli.selftest:
        print("\nСамопроверка пройдена: все части запускаются. Цифры здесь ничего не значат: модель крошечная и необученная.")


if __name__ == "__main__":
    main()
