"""Опыт O: три способа уменьшить потерю после послойной подгонки (SST-2, 1163 входа, без разметки).

Основа - подгонка из опытов L и M: веса -1/0/+1, SubLN нет, входы 8 бит, 2000 шагов, вторая половина шагов
на своих входах, случайное число 1. Она давала 86.58% при 91.97% у учителя.

Что проверяем:
  nolab - та же подгонка, но из входов убран токен ответа. Раньше примеры для подгонки заканчивались токеном
          правильного ответа: целью он не был, но во входе стоял. Здесь его нет, так что разметка не используется совсем.
  rows  - свой множитель у каждой строки таблицы весов (per-channel scale) вместо одного на всю таблицу.
  mix4  - слои 0, 2 и 3 (самые чувствительные по опыту K) получают 17 значений веса (4.1 бита), остальные -1/0/+1.
  joint - после подгонки короткая общая фаза: все слои вместе учатся повторять учителя на выходе последнего слоя
          и его ответ (logits) на последнем токене. Разметка не нужна.
  all   - rows + mix4 + joint вместе.
Во всех вариантах, кроме сравнения с 86.58%, токена ответа во входах нет.

Запуск:  python3 29_o.py            полный
         python3 29_o.py --selftest  самопроверка на крошечной модели (цифры ничего не значат)
"""
import argparse
import gc
import importlib.util
import json
import math
import os
import random
import time

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("m27", os.path.join(HERE, "27_m.py"))
m27 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m27)
bd = m27.bd

# --- свой множитель у каждой строки: подменяем округление весов, сам файл 22 не трогаем -------------------------
ROW = {"on": False}
_quant_w_one_scale = bd.BitLinear.quant_w


def quant_w(self):
    if not ROW["on"]:
        return _quant_w_one_scale(self)
    w = self.weight
    scale = w.abs().mean(dim=1, keepdim=True).clamp(min=1e-8) / self.div     # absmean по каждой строке (выходу)
    wq = (w / scale).round().clamp(self.lo, self.hi) * scale
    return w + (wq - w).detach()


bd.BitLinear.quant_w = quant_w


def bits_per_weight(student, rows):
    """Средняя стоимость одного веса в битах: log2(число значений) + множители (16 бит каждый)."""
    bits, total = 0.0, 0
    for m in bd.bit_layers(student):
        n = m.weight.numel()
        bits += n * math.log2(m.hi - m.lo + 1) + 16 * (m.weight.shape[0] if rows else 1)
        total += n
    return bits / max(1, total)


def joint_phase(student, teacher, examples, tok, device, steps, lr, batch, seed, log_every=100):
    """Общая фаза без разметки: все слои ученика учатся вместе. Цель - выход последнего слоя учителя на каждом токене
    (кроме первого) и распределение учителя по словарю на последнем токене (там модель выбирает ответ)."""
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
    queue, t0, run = [], time.time(), dict(h=[], kl=[])
    student.train()
    teacher.eval()
    print(f"  общая фаза: {steps} шагов по {batch} примеров, учатся все слои вместе, разметка не используется", flush=True)
    for step in range(1, steps + 1):
        if not queue:
            queue = bd.batches(examples, batch, rng)
        ids, mask, _ = bd.collate([examples[j] for j in queue.pop()], pad_id, device)
        for g in opt.param_groups:
            g["lr"] = lr * min(1.0, step / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / steps)))
        with torch.no_grad(), amp:
            ot = teacher(input_ids=ids, attention_mask=mask.long(), output_hidden_states=True)
        with amp:
            os_ = student(input_ids=ids, attention_mask=mask.long(), output_hidden_states=True)
        ht, hs = ot.hidden_states[-1].float(), os_.hidden_states[-1].float()
        mk = mask.float().clone()
        mk[:, 0] = 0.0
        e_h = (((hs - ht).pow(2).sum(-1) / (ht.pow(2).sum(-1) + 1e-6)) * mk).sum() / mk.sum()
        last = mask.long().sum(1) - 1
        rows_ = torch.arange(ids.shape[0], device=ids.device)
        lt, ls = ot.logits[rows_, last].float(), os_.logits[rows_, last].float()
        kl = F.kl_div(F.log_softmax(ls, -1), F.softmax(lt, -1), reduction="batchmean")
        loss = e_h + kl
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        run["h"].append(e_h.item())
        run["kl"].append(kl.item())
        if step % log_every == 0 or step == steps:
            k = min(len(run["h"]), log_every)
            print(f"    шаг {step:5d} из {steps}  ошибка последнего слоя {sum(run['h'][-k:])/k:.4f}  "
                  f"KL ответа {sum(run['kl'][-k:])/k:.4f}  ({time.time()-t0:.0f} с)", flush=True)
    student.eval()
    return dict(minutes=(time.time() - t0) / 60, steps=steps, h=sum(run["h"][-50:]) / len(run["h"][-50:]),
                kl=sum(run["kl"][-50:]) / len(run["kl"][-50:]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--only", default="", help="через запятую: nolab,rows,mix4,joint,all (по умолчанию все)")
    ap.add_argument("--fit_steps", type=int, default=2000)
    ap.add_argument("--joint_steps", type=int, default=500)
    ap.add_argument("--joint_lr", type=float, default=2e-5)
    cli = ap.parse_args()
    args = m27.defaults(cli.selftest)
    steps = 6 if cli.selftest else cli.fit_steps
    jsteps = 4 if cli.selftest else cli.joint_steps
    torch.manual_seed(args.seed)
    d19 = bd.load_demo19()
    device = "cpu" if cli.selftest else d19.pick_device()
    os.makedirs("results", exist_ok=True)
    print(f"Опыт O: как уменьшить потерю после послойной подгонки. Устройство: {device}.")

    print("\n1. Учитель: обычная модель, дообученная на 1163 примерах")
    if cli.selftest:
        _, tok = d19.tiny_model_for_selftest([dict(text="the agreement is good great fine strong bad poor weak wrong "
                                                        "positive negative yes maybe no Review Sentiment Premise Hypothesis")])
        teacher = bd.tiny_qwen(tok)
    else:
        teacher, tok = d19.load_model(args.model)
    teacher.to(device)
    cfg = teacher.config
    head_dim = cfg.hidden_size // cfg.num_attention_heads
    train_ex, test_ex, lab_ids, train_rows, lab_prefix = bd.load_cls(args.task, tok, args.n_train, args.n_test,
                                                                    args.seed, cli.selftest)
    print(f"  учебных примеров {len(train_ex)}, проверочных {len(test_ex)}")
    bd.train(teacher, None, train_ex, tok, device, args, "fp", max(1, round(args.epochs_fp)), args.lr_fp,
             args.batch, head_dim, title="обычное дообучение")
    for p in teacher.parameters():
        p.requires_grad_(False)
    teacher.eval()
    t_preds = m27.answers(teacher, test_ex, lab_ids, tok, device)
    t_acc = m27.accuracy(t_preds, test_ex)
    noise = 100 * 2 * math.sqrt(0.25 / max(1, len(test_ex)))
    print(f"  учитель: {t_acc:.2f}%")
    fit_ex = [dict(p_ids=e["p_ids"], a_ids=[]) for e in train_ex]        # входы без токена ответа
    print(f"  для подгонки берём {len(fit_ex)} входов без токена ответа (в опытах I-M он стоял в конце входа)")

    # (название, описание, строки, слои с 17 значениями, общая фаза)
    plan = [
        ("nolab", "как в опыте L, но без токена ответа во входах", False, (), False),
        ("rows", "свой множитель у каждой строки весов", True, (), False),
        ("mix4", "слои 0, 2, 3 с 17 значениями веса (4.1 бита)", False, (0, 2, 3), False),
        ("joint", "после подгонки общая фаза на выходе последнего слоя и ответе учителя", False, (), True),
        ("all", "строки + слои 0, 2, 3 точнее + общая фаза", True, (0, 2, 3), True),
    ]
    if cli.only:
        plan = [p for p in plan if p[0] in cli.only.split(",")]
    report = {"teacher": t_acc, "noise": noise, "variants": {}}
    n_err, b_err = (16, 4) if cli.selftest else (256, 32)
    for num, (name, title, rows, mix, joint) in enumerate(plan, 2):
        print(f"\n{num}. Вариант «{name}»: {title}")
        ROW["on"] = rows
        bd.LEVELS[:] = [-1, 1, 1]
        student, n_tab = bd.make_student(teacher, False, 8)
        s_blocks = bd.find_blocks(student)
        for i in mix:
            if i < len(s_blocks):
                for m in s_blocks[i].modules():
                    if isinstance(m, bd.BitLinear):
                        m.lo, m.hi, m.div = -8, 8, 4
        bpw = bits_per_weight(student, rows)
        print(f"  в среднем {bpw:.2f} бита на вес")
        p0 = m27.answers(student, test_ex, lab_ids, tok, device)
        print(f"  до подгонки (только округление): {m27.accuracy(p0, test_ex):.2f}%, "
              f"совпадает с учителем {m27.agreement(p0, t_preds):.1f}%")
        fit = bd.block_fit(student, teacher, fit_ex, tok, device, steps, args.blockfit_lr, args.batch, 1,
                           log_every=args.log_every if not cli.selftest else 3, own_after=steps // 2)
        p1 = m27.answers(student, test_ex, lab_ids, tok, device)
        entry = dict(title=title, bits=bpw, fit=fit, acc_fit=m27.accuracy(p1, test_ex), agree_fit=m27.agreement(p1, t_preds))
        print(f"  после подгонки: {entry['acc_fit']:.2f}%, совпадает с учителем {entry['agree_fit']:.1f}%", flush=True)
        if joint:
            entry["joint"] = joint_phase(student, teacher, fit_ex, tok, device, jsteps, cli.joint_lr, args.batch, 1,
                                         log_every=2 if cli.selftest else 100)
            p1 = m27.answers(student, test_ex, lab_ids, tok, device)
            print(f"  после общей фазы: {m27.accuracy(p1, test_ex):.2f}%, совпадает с учителем {m27.agreement(p1, t_preds):.1f}%")
        errs = m27.layer_errors(student, teacher, test_ex, tok, device, n=n_err, batch=b_err)
        acc, agr = m27.accuracy(p1, test_ex), m27.agreement(p1, t_preds)
        print(f"  итог варианта: {acc:.2f}%, совпадает с учителем {agr:.1f}%")
        print(f"  ошибка слоёв, вход от учителя: {m27.fmt(errs['forced'])}")
        print(f"  ошибка слоёв, вход от самого ученика: {m27.fmt(errs['free'])}")
        print(f"  среднее: {sum(errs['forced'])/len(errs['forced']):.3f} против {sum(errs['free'])/len(errs['free']):.3f}; "
              f"на последнем слое {errs['forced'][-1]:.3f} против {errs['free'][-1]:.3f}", flush=True)
        entry.update(acc=acc, agree=agr, errors=errs)
        report["variants"][name] = entry
        del student
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
    ROW["on"] = False
    bd.LEVELS[:] = [-1, 1]

    print("\n" + "=" * 100)
    print("ИТОГ опыта O")
    print("=" * 100)
    print(f"  учитель {t_acc:.2f}%. Шум около ±{noise:.0f} пунктов ({len(test_ex)} вопросов).")
    print("  для сравнения, опыты L и M (с токеном ответа во входах, случайное число 1): 86.58%, ошибка на своих входах 0.126")
    for name, e in report["variants"].items():
        er = e["errors"]["free"]
        print(f"  {name:6s} {e['acc']:6.2f}%  (до учителя {e['acc'] - t_acc:+.1f})  совпадение {e['agree']:5.1f}%  "
              f"{e['bits']:.2f} бита на вес  ошибка на своих входах {sum(er)/len(er):.3f}  {e['title']}")
    tag = "selftest" if cli.selftest else "sst2"
    with open(os.path.join("results", f"29_o_{tag}.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    if cli.selftest:
        print("\nСамопроверка пройдена: все части запускаются. Цифры здесь ничего не значат: модель крошечная и необученная.")


if __name__ == "__main__":
    main()
