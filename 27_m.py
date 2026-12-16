"""
Диагностика: опыт M: первый токен, округление входов, договоры.

Что известно (опыты I, J, H): после послойной подгонки каждый слой ученика с весами -1/0/+1 повторяет
свой слой учителя с ошибкой 2-3%, а вся модель даёт 82-84% при 92% у учителя. На чём подгонять - не важно.

Этот скрипт ничего не изобретает, он измеряет. Четыре вопроса:

  1. КОПЯТСЯ ЛИ ОШИБКИ. Ошибка каждого слоя меряется двумя способами: когда слой получает правильный вход
     от учителя (так он учился) и когда получает вход от предыдущих слоёв самого ученика (так он работает).
     Если вторая ошибка растёт от слоя к слою - ошибки копятся.
  2. КАКИЕ СЛОИ ВИНОВАТЫ. Три проверки заменой слоёв:
       а) первые k слоёв от ученика, остальные от учителя - для каждого k;
       б) у учителя заменён учеником только один слой - для каждого слоя;
       в) у ученика возвращён от учителя только один слой - для каждого слоя.
  3. ЛЕЧИТСЯ ЛИ ЭТО ОБУЧЕНИЕМ НА СВОИХ ВХОДАХ. Вторая подгонка: первую половину шагов слой получает вход
     от учителя, вторую - от предыдущего слоя ученика (и учится исправлять чужую ошибку).
  4. ДЕЛО ЛИ В ТОМ, ЧТО ЗНАЧЕНИЙ ВЕСА ВСЕГО ТРИ. Та же подгонка с более мелкой сеткой весов:
     5 значений (2.3 бита), 17 значений (4.1 бита) и почти без округления. Если на 17 значениях ученик
     догоняет учителя - потолок 82% задаёт именно грубость весов; если нет - что-то в самой процедуре.

Запуск на сервере:  python3 -u 23_why82.py            (или bash run.sh why)
Самопроверка:       python3 23_why82.py --selftest
"""
import argparse
import gc
import importlib.util
import json
import math
import os
import random
import time
from types import SimpleNamespace

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("bd", os.path.join(HERE, "22_bitdistill.py"))
bd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bd)


def defaults(selftest):
    """Те же настройки, что в опытах I и H (22_bitdistill.py --task sst2 --n_train 1163 --epochs_fp 3)."""
    a = SimpleNamespace(task="sst2", model="Qwen/Qwen2.5-0.5B-Instruct", run="", data="", n_train=1163, n_test=0,
                        max_chars=3000, max_tokens=1100, steps=800, lr=5e-5, last_k=4, epochs_fp=3, lr_fp=2e-5,
                        epochs=1, batch=32, lr_bit=2e-4, max_steps=0, act_bits=8, no_subln=False, subln_init="calib",
                        tau=5.0, lam=10.0, gamma=1e3, ad_layer=-1, extra_text=False, kd_positions=256, w_lo=-1, w_hi=1,
                        synth="none", blockfit=0, pin_first=0, skip_train=0, blockfit_lr=1e-4, synth_n=0,
                        eval_every=1, log_every=200, seed=0, selftest=selftest)
    if selftest:
        a.batch, a.epochs_fp, a.lr_fp, a.log_every = 4, 12, 2e-3, 48
    return a


@torch.no_grad()
def answers(model, examples, lab_ids, tok, device):
    with bd.frozen(model):
        preds, _ = bd.cls_predict(model, examples, lab_ids, tok, device, 64)
    return preds


def accuracy(preds, examples):
    return 100.0 * sum(int(p == e["label"]) for p, e in zip(preds, examples)) / max(1, len(examples))


def agreement(preds, ref):
    return 100.0 * sum(int(p == r) for p, r in zip(preds, ref)) / max(1, len(ref))


@torch.no_grad()
def layer_errors(student, teacher, examples, tok, device, n=256, batch=32):
    """Ошибка каждого слоя ученика (доля от величины выхода учителя, среднее по токенам, без первого токена):
    forced - слой получает вход от учителя; free - от предыдущих слоёв ученика."""
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    amp = bd.autocast_for(device)
    s_blocks = bd.find_blocks(student)
    L = len(s_blocks)
    tot = {"forced": [0.0] * L, "free": [0.0] * L}
    nb = 0
    student.eval()
    with bd.frozen(student):
        for i in range(0, min(n, len(examples)), batch):
            ids, mask, _ = bd.collate(examples[i:i + batch], pad, device)
            with amp:
                ht = teacher.base_model(input_ids=ids, attention_mask=mask.long(), output_hidden_states=True).hidden_states
            mk = mask.float().clone()
            mk[:, 0] = 0.0
            for kind in ("forced", "free"):
                hooks = []
                if kind == "forced":
                    for j, b in enumerate(s_blocks):
                        hooks.append(b.register_forward_pre_hook(
                            lambda m, a, k, j=j: ((ht[j],) + tuple(a[1:]), k) if a else (a, {**k, "hidden_states": ht[j]}),
                            with_kwargs=True))
                with amp:
                    hs = student.base_model(input_ids=ids, attention_mask=mask.long(), output_hidden_states=True).hidden_states
                for h in hooks:
                    h.remove()
                for j in range(L):
                    t_, s_ = ht[j + 1].float(), hs[j + 1].float()
                    e = (((s_ - t_).pow(2).sum(-1) / (t_.pow(2).sum(-1) + 1e-6)) * mk).sum() / mk.sum()
                    tot[kind][j] += e.item()
            nb += 1
    return {k: [x / max(1, nb) for x in v] for k, v in tot.items()}


def swap_sweeps(student, teacher, test_ex, lab_ids, tok, device, t_preds):
    """Три проверки заменой слоёв. Ученик делит с учителем всё, кроме слоёв, поэтому слои можно менять местами."""
    sb, tb = bd.find_blocks(student), bd.find_blocks(teacher)
    L = len(sb)
    own = [sb[i] for i in range(L)]

    def run(use_student):
        for i in range(L):
            sb[i] = own[i] if use_student[i] else tb[i]
        p = answers(student, test_ex, lab_ids, tok, device)
        return accuracy(p, test_ex), agreement(p, t_preds)

    out = {"prefix": [], "only_one_student": [], "only_one_teacher": []}
    try:
        for k in range(L + 1):                                   # а) первые k слоёв от ученика
            out["prefix"].append(run([i < k for i in range(L)]))
        for j in range(L):                                       # б) у учителя заменён один слой
            out["only_one_student"].append(run([i == j for i in range(L)]))
        for j in range(L):                                       # в) у ученика возвращён один слой учителя
            out["only_one_teacher"].append(run([i != j for i in range(L)]))
    finally:
        for i in range(L):
            sb[i] = own[i]
    return out


def fmt(xs, f="{:.3f}"):
    return " ".join(f.format(x) for x in xs)


def contracts_part(cli, d19, device):
    print("\n" + "=" * 100)
    print("ДОГОВОРЫ: послойная подгонка без SubLN, разметка не используется")
    print("прежние результаты на этих же договорах: учитель 73.8%, BitDistill с разметкой 60.0%; шум около ±8 пунктов")
    print("=" * 100)
    a = defaults(cli.selftest)
    a.task, a.batch, a.steps = "contracts", cli.c_batch, cli.c_teacher_steps
    if cli.selftest:
        a.steps, a.max_chars, a.last_k = 40, 700, 2
    docs = d19.load_cuad(a.data)
    random.Random(a.seed).shuffle(docs)
    n_test, n_train = (8, 24) if cli.selftest else (cli.c_ntest, 440)
    test_raw = d19.build_examples(docs[:n_test], a.max_chars)
    train_raw = d19.build_examples(docs[n_test:n_test + n_train], a.max_chars)
    print(f"Договоров для обучения {n_train} ({len(train_raw)} вопросов), для проверки {n_test} ({len(test_raw)} вопросов).")
    if cli.selftest:
        _, tok = d19.tiny_model_for_selftest(train_raw + test_raw)
        teacher = bd.tiny_qwen(tok)
    else:
        teacher, tok = d19.load_model(a.model)
    teacher.to(device)
    train_ex = bd.contract_examples(d19, tok, train_raw)
    test_ex = bd.contract_examples(d19, tok, test_raw)
    print(f"  длина примера в токенах: в среднем {sum(len(e['p_ids']) + len(e['a_ids']) for e in train_ex) / len(train_ex):.0f}, "
          f"наибольшая {max(len(e['p_ids']) + len(e['a_ids']) for e in train_ex)}")
    print("\nУчитель: обычная модель, дообученная на договорах", flush=True)
    d19.finetune(teacher, tok, train_raw, device, a.steps, a.lr, a.last_k, a.seed)
    for p in teacher.parameters():
        p.requires_grad_(False)
    teacher.eval()

    def evaluate(model):
        with bd.frozen(model):
            return d19.evaluate(model, tok, test_raw, device)

    rt = evaluate(teacher)
    d19.show("учитель", rt)
    bd.LEVELS[:] = [-1, 1, 1]
    student, _ = bd.make_student(teacher, False, 8)
    steps = 6 if cli.selftest else cli.c_steps
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    print(f"\nУченик: веса -1/0/+1, SubLN нет, входы 8 бит, шаги {steps // 2 + 1}-{steps} на своих входах", flush=True)
    fit = bd.block_fit(student, teacher, train_ex, tok, device, steps, a.blockfit_lr, a.batch, 1,
                       log_every=3 if cli.selftest else min(200, max(10, steps // 2)), own_after=steps // 2)
    peak = torch.cuda.max_memory_allocated() / 2 ** 30 if device == "cuda" else 0.0
    print(f"  пик памяти видеокарты в подгонке: {peak:.1f} ГБ; на шаг {fit['minutes'] * 60 / steps:.2f} с", flush=True)
    errs = layer_errors(student, teacher, test_ex, tok, device, n=8 if cli.selftest else 64, batch=2)
    print(f"  ошибка слоёв, вход от учителя: {fmt(errs['forced'])}")
    print(f"  ошибка слоёв, вход от самого ученика: {fmt(errs['free'])}")
    print(f"  среднее: {sum(errs['forced'])/len(errs['forced']):.3f} против {sum(errs['free'])/len(errs['free']):.3f}", flush=True)
    rs = evaluate(student)
    d19.show("ученик после подгонки", rs)
    print(f"\nИТОГ по договорам: учитель {rt['total']*100:.1f}%, ученик после подгонки без разметки {rs['total']*100:.1f}% "
          f"({len(test_raw)} вопросов)")
    bd.LEVELS[:] = [-1, 1]
    return dict(teacher=rt["total"], student=rs["total"], teacher_acc=rt["acc"], student_acc=rs["acc"], fit=fit, errors=errs,
                peak_gb=peak, n_test=len(test_raw), steps=steps, batch=a.batch)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--fit_steps", type=int, default=2000)
    ap.add_argument("--only", default="")
    ap.add_argument("--parts", default="sst,contracts", help="что запускать: sst, contracts")
    ap.add_argument("--c_steps", type=int, default=2000, help="договоры: шагов подгонки")
    ap.add_argument("--c_batch", type=int, default=2, help="договоры: примеров в шаге")
    ap.add_argument("--c_teacher_steps", type=int, default=800, help="договоры: шагов дообучения учителя")
    ap.add_argument("--c_ntest", type=int, default=60, help="договоры: проверочных договоров")
    cli = ap.parse_args()
    args = defaults(cli.selftest)
    steps = 6 if cli.selftest else cli.fit_steps
    torch.manual_seed(args.seed)
    d19 = bd.load_demo19()
    device = "cpu" if cli.selftest else d19.pick_device()
    os.makedirs("results", exist_ok=True)
    print(f"Диагностика: опыт M: первый токен, округление входов, договоры. Устройство: {device}.")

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
    t_preds = answers(teacher, test_ex, lab_ids, tok, device)
    t_acc = accuracy(t_preds, test_ex)
    print(f"  учитель: {t_acc:.2f}%")
    noise = 100 * 2 * math.sqrt(0.25 / max(1, len(test_ex)))

    # (название, значения веса lo..hi, делитель шага, SubLN, own_after, шагов)
    common = f"веса -1/0/+1, SubLN нет, шаги {steps // 2 + 1}-{steps} на своих входах, случайное число 1"
    plan = [
        ("pinE", common + ", входы 8 бит; проверка без закрепления первого токена и с закреплением", -1, 1, 1, steps // 2, steps, False, 8, 1, "eval"),
        ("pinF", common + ", входы 8 бит; первый токен закреплён и при подгонке, и при проверке", -1, 1, 1, steps // 2, steps, False, 8, 1, "fit"),
        ("act0", common + ", входы НЕ округляются", -1, 1, 1, steps // 2, steps, False, 0, 1, ""),
    ]
    if cli.only:
        plan = [p for p in plan if p[0] in cli.only.split(",")]
    report = {"teacher": t_acc, "noise": noise, "variants": {}}
    for num, (name, title, lo, hi, div, own_after, n_steps, use_sub, abits, sd, pin_mode) in enumerate(plan, 2):
        print(f"\n{num}. Подгонка «{name}»: {title}")
        bd.LEVELS[:] = [lo, hi, div]
        student, n_tab = bd.make_student(teacher, use_sub, abits)
        if use_sub:
            bd.calibrate_subln(student, teacher, train_ex, tok, device)
        p0 = answers(student, test_ex, lab_ids, tok, device)
        print(f"  до подгонки (только округление): {accuracy(p0, test_ex):.2f}%, совпадает с учителем {agreement(p0, t_preds):.1f}%")
        handles = bd.pin_first_token(student, teacher, train_ex, device) if pin_mode == "fit" else []
        fit = bd.block_fit(student, teacher, train_ex, tok, device, n_steps, args.blockfit_lr, args.batch, sd,
                           log_every=args.log_every if not cli.selftest else 3, own_after=own_after)
        p1 = answers(student, test_ex, lab_ids, tok, device)
        acc, agr = accuracy(p1, test_ex), agreement(p1, t_preds)
        errs = layer_errors(student, teacher, test_ex, tok, device, n=16 if cli.selftest else 256,
                            batch=4 if cli.selftest else 32)
        print(f"  после подгонки: {acc:.2f}%, совпадает с учителем {agr:.1f}%")
        share = lambda ps: 100.0 * sum(int(p == ps_first) for p in ps) / max(1, len(ps))
        ps_first = t_preds[0]
        print(f"  доля ответов того же вида, что первый ответ учителя: ученик {share(p1):.1f}%, учитель {share(t_preds):.1f}%, "
              f"разметка {share([e['label'] for e in test_ex]):.1f}%")
        print(f"  ошибка слоёв, вход от учителя (как при подгонке): {fmt(errs['forced'])}")
        print(f"  ошибка слоёв, вход от самого ученика (как в работе): {fmt(errs['free'])}")
        print(f"  среднее: {sum(errs['forced'])/len(errs['forced']):.3f} против {sum(errs['free'])/len(errs['free']):.3f}; "
              f"на последнем слое {errs['forced'][-1]:.3f} против {errs['free'][-1]:.3f}", flush=True)
        entry = dict(title=title, levels=[lo, hi, div], seed=sd, share=share(p1), share_teacher=share(t_preds), acc=acc, agree=agr, acc_before=accuracy(p0, test_ex), fit=fit, errors=errs)
        entry["pin"] = pin_mode
        if pin_mode == "eval":
            handles = bd.pin_first_token(student, teacher, train_ex, device)
            p2 = answers(student, test_ex, lab_ids, tok, device)
            e2 = layer_errors(student, teacher, test_ex, tok, device, n=16 if cli.selftest else 256, batch=4 if cli.selftest else 32)
            entry.update(acc_pin=accuracy(p2, test_ex), agree_pin=agreement(p2, t_preds), free_pin=e2["free"])
            print(f"  с закреплением первого токена при проверке: {entry['acc_pin']:.2f}%, совпадает с учителем {entry['agree_pin']:.1f}%; "
                  f"ошибка слоёв на своих входах в среднем {sum(e2['free'])/len(e2['free']):.3f}", flush=True)
        for h in handles:
            h.remove()
        if name == "base":
            print("  проверки заменой слоёв (точность % / совпадение с учителем %):")
            sw = swap_sweeps(student, teacher, test_ex, lab_ids, tok, device, t_preds)
            print("   а) первые k слоёв от ученика, остальные от учителя, k = 0.." + str(len(sw["prefix"]) - 1))
            print("      точность:   " + fmt([a for a, _ in sw["prefix"]], "{:.1f}"))
            print("      совпадение: " + fmt([g for _, g in sw["prefix"]], "{:.1f}"))
            print("   б) у учителя заменён учеником только слой j")
            print("      точность:   " + fmt([a for a, _ in sw["only_one_student"]], "{:.1f}"))
            print("      совпадение: " + fmt([g for _, g in sw["only_one_student"]], "{:.1f}"))
            print("   в) у ученика возвращён от учителя только слой j")
            print("      точность:   " + fmt([a for a, _ in sw["only_one_teacher"]], "{:.1f}"))
            print("      совпадение: " + fmt([g for _, g in sw["only_one_teacher"]], "{:.1f}"), flush=True)
            entry["swaps"] = sw
        report["variants"][name] = entry
        del student
        if device == "cuda":
            torch.cuda.empty_cache()
    bd.LEVELS[:] = [-1, 1]

    print("\n" + "=" * 100)
    print("ИТОГ диагностики")
    print("=" * 100)
    print(f"  учитель {t_acc:.2f}%. Шум около ±{noise:.0f} пунктов ({len(test_ex)} вопросов); между запусками около 1.6.")
    for name, e in report["variants"].items():
        ef, er = e["errors"]["forced"], e["errors"]["free"]
        print(f"  {name:5s} {e['acc']:6.2f}%  совпадение с учителем {e['agree']:5.1f}%  "
              f"ошибка слоя {sum(ef)/len(ef):.3f} (свой вход: {sum(er)/len(er):.3f}, последний слой {er[-1]:.3f})  {e['title']}")
    for name, e in report["variants"].items():
        if "acc_pin" in e:
            print(f"  {name}: с закреплением первого токена только при проверке {e['acc_pin']:.2f}% (совпадение {e['agree_pin']:.1f}%)")
    print("  для сравнения, опыт L (случайное число 1, входы 8 бит, без закрепления): 86.58%, совпадение 88.6%")
    del teacher
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    if "contracts" in cli.parts.split(","):
        report["contracts"] = contracts_part(cli, d19, device)
    tag = "selftest" if cli.selftest else "sst2"
    with open(os.path.join("results", f"27_m_{tag}.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    if cli.selftest:
        print("\nСамопроверка пройдена: все части запускаются. Цифры здесь ничего не значат: модель крошечная и необученная.")


if __name__ == "__main__":
    main()
