"""Опыт T: важно ли начало, если потом идёт общая фаза на многих неразмеченных входах? И сколько входов нужно?

Наблюдение. Три разных ученика (обычная подгонка 86.70%, слои 0,2,3 точнее 88.07%, поворот 86.01%) после одной и той же
общей фазы на 64 тыс. неразмеченных фраз SST-2 дали одну и ту же точность 89.22%.
Гипотеза. После общей фазы на достаточно разнообразных входах начало не важно: все сходятся к одному пределу.

Варианты (у всех общая фаза 2000 шагов по 32 входа, lr 2e-5, разметка нигде не используется):
  naive_64k - без подгонки: веса просто округлены в -1/0/+1 (ученик отвечает одним словом на всё), потом общая фаза
              на 64 тыс. фраз (1 проход). Если гипотеза верна - около 89%.
  fit_16k   - подгонка как в опытах O и P, потом общая фаза на 16384 фразах (4 прохода).
  fit_4k    - то же на 4096 фразах (16 проходов).
  naive_16k - без подгонки, общая фаза на 16384 фразах.
Для сравнения: подгонка + общая фаза на 64 тыс. (опыт P) 89.22%; подгонка + общая фаза на 1163 входах, 500 шагов (опыт O) 82.34%.
Точность проверяется после 500, 1000, 1500 и 2000 шагов общей фазы.

Запуск:  python3 33_t.py            полный
         python3 33_t.py --selftest  самопроверка на крошечной модели (цифры ничего не значат)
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
spec = importlib.util.spec_from_file_location("o29", os.path.join(HERE, "29_o.py"))
o29 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(o29)
m27, bd = o29.m27, o29.bd


def joint(student, teacher, examples, tok, device, steps, lr, batch, seed, log_every, eval_at, eval_fn):
    """Общая фаза как в опытах O-R (29_o.joint_phase), но с проверкой точности по ходу."""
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
    queue, t0, run, curve = [], time.time(), dict(h=[], kl=[]), []
    student.train()
    teacher.eval()
    passes = steps * batch / max(1, len(examples))
    print(f"  общая фаза: {steps} шагов по {batch} входов, входов {len(examples)} (проходов {passes:.1f}), разметка не используется",
          flush=True)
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
        if step in eval_at:
            student.eval()
            acc, agr = eval_fn(student)
            curve.append((step, acc, agr))
            print(f"    проверка после шага {step}: {acc:.2f}%, совпадает с учителем {agr:.1f}%", flush=True)
            student.train()
    student.eval()
    k = min(50, len(run["h"]))
    return dict(minutes=(time.time() - t0) / 60, steps=steps, passes=passes, n_inputs=len(examples), curve=curve,
                h=sum(run["h"][-k:]) / k, kl=sum(run["kl"][-k:]) / k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--only", default="", help="через запятую: naive_64k,fit_16k,fit_4k,naive_16k (по умолчанию все)")
    ap.add_argument("--fit_steps", type=int, default=2000)
    ap.add_argument("--joint_steps", type=int, default=2000)
    ap.add_argument("--joint_lr", type=float, default=2e-5)
    cli = ap.parse_args()
    args = m27.defaults(cli.selftest)
    steps = 6 if cli.selftest else cli.fit_steps
    jsteps = 8 if cli.selftest else cli.joint_steps
    torch.manual_seed(args.seed)
    d19 = bd.load_demo19()
    device = "cpu" if cli.selftest else d19.pick_device()
    os.makedirs("results", exist_ok=True)
    print(f"Опыт T: важно ли начало перед общей фазой, и сколько входов нужно. Устройство: {device}.")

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
    bd.train(teacher, None, train_ex, tok, device, args, "fp", max(1, round(args.epochs_fp)), args.lr_fp,
             args.batch, head_dim, title="обычное дообучение")
    for p in teacher.parameters():
        p.requires_grad_(False)
    teacher.eval()
    t_preds = m27.answers(teacher, test_ex, lab_ids, tok, device)
    t_acc = m27.accuracy(t_preds, test_ex)
    noise = 100 * 2 * math.sqrt(0.25 / max(1, len(test_ex)))
    print(f"  учитель: {t_acc:.2f}%")
    fit_ex = [dict(p_ids=e["p_ids"], a_ids=[]) for e in train_ex]
    rest = getattr(bd.load_cls, "rest", [])
    big_ex = [dict(p_ids=e["p_ids"], a_ids=[]) for e in bd.cls_examples(rest, bd.CLS[args.task], tok, lab_ids, lab_prefix)]
    if not big_ex:                                     # самопроверка: настоящих фраз нет
        big_ex = fit_ex * 8
    shuffled = big_ex[:]
    random.Random(5).shuffle(shuffled)
    n16, n4 = (64, 16) if cli.selftest else (16384, 4096)
    sets = {"64k": big_ex, "16k": shuffled[:n16], "4k": shuffled[:n4]}
    print(f"  неразмеченных фраз для общей фазы: {len(big_ex)}; подмножества {n16} и {n4}")

    def eval_fn(model):
        p = m27.answers(model, test_ex, lab_ids, tok, device)
        return m27.accuracy(p, test_ex), m27.agreement(p, t_preds)

    eval_at = {jsteps // 4, jsteps // 2, 3 * jsteps // 4, jsteps}
    plan = [("naive_64k", False, "64k"), ("fit_16k", True, "16k"), ("fit_4k", True, "4k"), ("naive_16k", False, "16k")]
    if cli.only:
        plan = [p for p in plan if p[0] in cli.only.split(",")]
    report = {"teacher": t_acc, "noise": noise, "variants": {}}
    n_err, b_err = (16, 4) if cli.selftest else (256, 32)
    o29.ROW["on"] = False
    bd.LEVELS[:] = [-1, 1, 1]
    fit_snap, fit_info = None, None
    for num, (name, use_fit, data) in enumerate(plan, 2):
        title = ("подгонка, потом " if use_fit else "без подгонки, сразу ") + f"общая фаза на {len(sets[data])} фразах"
        print(f"\n{num}. Вариант «{name}»: {title}", flush=True)
        student, _ = bd.make_student(teacher, False, 8)
        blocks = bd.find_blocks(student)
        entry = dict(title=title, fit=use_fit, data=data)
        if use_fit:
            if fit_snap is None:
                fit_info = bd.block_fit(student, teacher, fit_ex, tok, device, steps, args.blockfit_lr, args.batch, 1,
                                        log_every=500 if not cli.selftest else 3, own_after=steps // 2)
                fit_snap = [{k: v.detach().cpu().clone() for k, v in b.state_dict().items()} for b in blocks]
            else:
                for b, s in zip(blocks, fit_snap):
                    b.load_state_dict(s)
                print("  подгонка взята готовая (та же, что в первом варианте с подгонкой)")
            entry["fit_minutes"] = fit_info["minutes"]
        a0, g0 = eval_fn(student)
        entry.update(acc_start=a0, agree_start=g0)
        print(f"  перед общей фазой: {a0:.2f}%, совпадает с учителем {g0:.1f}%", flush=True)
        entry["joint"] = joint(student, teacher, sets[data], tok, device, jsteps, cli.joint_lr, args.batch, 1,
                               2 if cli.selftest else 250, eval_at, eval_fn)
        acc, agr = eval_fn(student)
        errs = m27.layer_errors(student, teacher, test_ex, tok, device, n=n_err, batch=b_err)
        entry.update(acc=acc, agree=agr, errors=errs)
        print(f"  итог варианта: {acc:.2f}%, совпадает с учителем {agr:.1f}%; ошибка слоёв: вход от учителя "
              f"{sum(errs['forced'])/len(errs['forced']):.3f}, свой {sum(errs['free'])/len(errs['free']):.3f}", flush=True)
        report["variants"][name] = entry
        with open(os.path.join("results", "33_t_partial.json"), "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=1)
        del student, blocks
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
    bd.LEVELS[:] = [-1, 1]

    print("\n" + "=" * 100)
    print("ИТОГ опыта T")
    print("=" * 100)
    print(f"  учитель {t_acc:.2f}%. Шум около ±{noise:.0f} пунктов ({len(test_ex)} вопросов).")
    print("  для сравнения: подгонка + общая фаза на 64 тыс. (опыт P) 89.22%; подгонка + 500 шагов на 1163 входах (опыт O) 82.34%")
    for name, e in report["variants"].items():
        j = e["joint"]
        curve = ", ".join(f"{s}: {a:.1f}" for s, a, _ in j["curve"])
        print(f"  {name:10s} старт {e['acc_start']:6.2f}% -> {e['acc']:6.2f}% (до учителя {e['acc'] - t_acc:+.1f}), "
              f"совпадение {e['agree']:5.1f}%; входов {j['n_inputs']}, проходов {j['passes']:.1f}, {j['minutes']:.1f} мин; "
              f"по ходу: {curve}")
    tag = "selftest" if cli.selftest else "sst2"
    with open(os.path.join("results", f"33_t_{tag}.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    if cli.selftest:
        print("\nСамопроверка пройдена: все части запускаются. Цифры здесь ничего не значат: модель крошечная и необученная.")


if __name__ == "__main__":
    main()
