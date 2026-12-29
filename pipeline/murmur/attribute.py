"""按句归属说话人并按声纹命名（纯函数，无文件读写），移植自 AudayWorkflow engines/pipeline/attribute.py。

一句话在 。？！ 处结束（或停顿超过 1.2 秒）；说话人取覆盖这句话已对齐字符时长最多的那个，「?」（不在任何
说话段里）不会压过已知说话人。同一说话人 2 秒内的连续句子合并。命名：最高分 ≥ NAME_MIN 且领先第二名
NAME_MARGIN（分数 = 与此人存下的片段向量里最接近的 TOP_K 个的平均余弦）。比整段录音响亮语音（90 分位）
低 quiet_db 以上的句子视为远处 / 背景人声丢掉（可配置，None = 不过滤）；「嗯」这类语气词保留。

不在任何说话段里的句子（「?」，远处说话常见）按声音认：和本场每个说话人的片段向量比，最高分 ≥ UNKNOWN_MIN 且
领先第二名 UNKNOWN_MARGIN 才归过去，否则仍是「未知」。门槛在 11-02 的会议上标定（去掉和这句重叠的样本后，
认对率 91.5%，覆盖约 36% 的未知句）；不用「就近归给相邻说话人」：39% 的未知句夹在两个不同的人之间。"""
import math
from collections import Counter
from datetime import datetime, timedelta

ENDS = set("。？！?!")
NAME_MIN, NAME_MARGIN, TOP_K = 0.7, 0.15, 5
UNKNOWN_MIN, UNKNOWN_MARGIN = 0.7, 0.05
QUIET_DB = 25        # 默认 25（原 20）：会议里远处主讲人比近处低 20~25 dB，20 会把他丢掉一半
SAME_VOICE_MIN = 0.50          # 合并相邻句子时，两句声纹相似度低于它就当成两个人，不合并（宁可偶发拆段，绝不混人）
CLAUSE_VOICE_MIN = 0.42        # 句内相邻子句（逗号/分号/短停顿）声纹相似度低于它时，强制按子句拆段
VOICE_MISMATCH_MAX = 0.48      # 已标说话人的句子与本标签声纹相似度低于此值，且明显更像别人时，取消原标签重判
VOICE_MISMATCH_MARGIN = 0.12   # 明显更像别人的最小领先幅度
SPEAKER_SPLIT_MIN_DUR = 0.25   # 句内按词级时间戳拆说话人时，单人片段最短时长（秒），覆盖短插话
SPEAKER_SPLIT_MIN_CHARS = 2    # 句内拆说话人时，单人片段最少有效字数（如「对呀」「没有」「改啥」）
HARD_SPLIT_MIN_DUR = 0.6       # 无标点/无停顿硬切时，两侧各自的最短时长（秒）
HARD_SPLIT_MIN_CHARS = 4       # 无标点/无停顿硬切时，两侧各自的最少有效字数
OVERLAP_MAX = 2.0              # 短重叠上限（秒）：通常不会多人同时说话超过 2s，短重叠内果断切向新发言人
CLAUSE_PAUSE = 0.35            # 句内子句切分的短停顿阈值（秒）
CLAUSE_PUNCT = set("，,、；;：:")
PAUSE_SPLIT = 1.2
DANGLING_JOIN = 3.0
MERGE_GAP = 2.0


def person_score(vec, examples) -> float:
    sims = sorted((sum(a * b for a, b in zip(vec, e)) for e in examples), reverse=True)[:TOP_K]
    return sum(sims) / len(sims) if sims else 0.0


def name_speakers(speakers: dict, people: dict, confirmed: dict | None = None) -> dict:
    """confirmed：用户在这条录音里亲口指认过的 {label: name}，直接用，不看分数
    （平均向量和这个人自己的片段常常也只有 0.6~0.7 分，按分数会起不了名）。"""
    out = {}
    for label, info in speakers.items():
        s = {k: v for k, v in info.items() if k != "segment_vectors"}
        s["scores"], s["name"] = {}, None
        if s.get("vector") and people:
            ranked = sorted(((round(person_score(s["vector"], ex), 2), n) for n, ex in people.items() if ex),
                            reverse=True)
            s["scores"] = {n: sc for sc, n in ranked}
            if ranked:
                runner_up = ranked[1][0] if len(ranked) > 1 else 0.0
                if ranked[0][0] >= NAME_MIN and ranked[0][0] - runner_up >= NAME_MARGIN:
                    s["name"] = ranked[0][1]
        if (confirmed or {}).get(label) in people:
            s["name"] = confirmed[label]
        out[label] = s
    return out


def _level_db(stage1, start, end) -> float:
    env, step = stage1["loudness_db"], stage1["loudness_step"]
    frames = env[int(start / step):max(int(start / step) + 1, int(end / step))]
    return 10 * math.log10(sum(10 ** (d / 10) for d in frames) / len(frames)) if frames else -120.0


def _speaker_at(turns, t) -> str:
    """查时间点 t 归属的说话人。
    若 t 同时落入多个说话段（抢话/接话重叠）：
    - 短重叠（≤ OVERLAP_MAX 秒）：果断切向新开始发言的说话人（start 最晚，平手取 end 更晚），避免跨重叠吞人；
    - 较长重叠（> OVERLAP_MAX 秒）：取后续继续发言更久的说话人（end 最晚）。"""
    covering = [x for x in turns if x["start"] <= t <= x["end"]]
    if len(covering) == 1:
        return covering[0]["speaker"]
    if len(covering) > 1:
        overlap_dur = min(x["end"] for x in covering) - max(x["start"] for x in covering)
        if overlap_dur <= OVERLAP_MAX:
            return max(covering, key=lambda x: (x["start"], x["end"]))["speaker"]
        return max(covering, key=lambda x: (x["end"], x["start"]))["speaker"]
    best, dist = "?", 0.5
    for x in turns:
        d = min(abs(t - x["start"]), abs(t - x["end"]))
        if d <= dist:
            best, dist = x["speaker"], d
    return best


def _effective_chars(text: str) -> int:
    return sum(1 for ch in text if not ch.isspace() and ch not in ENDS and ch not in CLAUSE_PUNCT)


def _snap_boundary(text: str, items: list[dict], idx: int, window: int = 3) -> tuple[int, bool]:
    """在说话人切换边界附近 ±window 个词内，优先对齐到标点或停顿，避免把词劈开。
    返回 (对齐后的下标, 是否命中标点/停顿自然边界)。"""
    lo = max(1, idx - window)
    hi = min(len(items) - 1, idx + window)
    best_i, best_rank = idx, None
    for i in range(lo, hi + 1):
        prev_it, next_it = items[i - 1], items[i]
        tail = text[prev_it["from"]:prev_it["to"]].rstrip()
        last_ch = tail[-1:] if tail else ""
        gap = next_it["start"] - prev_it["end"]
        if last_ch in ENDS:
            prio = 0
        elif last_ch in CLAUSE_PUNCT:
            prio = 1
        elif gap >= 0.20:
            prio = 2
        else:
            continue
        rank = (prio, abs(i - idx))
        if best_rank is None or rank < best_rank:
            best_rank, best_i = rank, i
    return best_i, best_rank is not None


def _split_sentence_by_speaker(s: dict, turns: list[dict]) -> list[dict]:
    """句内发生说话人切换时按词级时间戳拆句，不再用时长多数票吞掉另一个人的话。
    极短片段（< SPEAKER_SPLIT_MIN_DUR 秒或 < SPEAKER_SPLIT_MIN_CHARS 个有效字）视为说话人边界毛刺并入邻段。"""
    items = s["items"]
    if len(items) < 2:
        return [s]
    text = s["text"]
    raw_runs: list[list] = []
    for it in items:
        sp = _speaker_at(turns, (it["start"] + it["end"]) / 2)
        if raw_runs and raw_runs[-1][0] == sp:
            raw_runs[-1][1].append(it)
        else:
            raw_runs.append([sp, [it]])
    known_speakers = {sp for sp, _ in raw_runs if sp != "?"}
    if len(known_speakers) < 2:
        return [s]

    # 把夹在已知说话人中间的「?」碎片归入相邻已知段
    runs: list[list] = []
    for i, (sp, its) in enumerate(raw_runs):
        if sp != "?":
            if runs and runs[-1][0] == sp:
                runs[-1][1].extend(its)
            else:
                runs.append([sp, list(its)])
        elif runs:
            runs[-1][1].extend(its)
        else:
            # 句首的「?」暂存，待第一个已知段出现后并入
            raw_runs[i + 1][1] = list(its) + raw_runs[i + 1][1]

    def is_significant(its: list[dict]) -> bool:
        dur = its[-1]["end"] - its[0]["start"]
        piece = text[its[0]["from"]:its[-1]["to"]].strip()
        return dur >= SPEAKER_SPLIT_MIN_DUR and _effective_chars(piece) >= SPEAKER_SPLIT_MIN_CHARS

    if sum(1 for _, its in runs if is_significant(its)) < 2:
        return [s]

    # 把过短的毛刺段并入相邻段
    cleaned: list[list] = []
    for i, (sp, its) in enumerate(runs):
        if is_significant(its):
            if cleaned and cleaned[-1][0] == sp:
                cleaned[-1][1].extend(its)
            else:
                cleaned.append([sp, list(its)])
        elif cleaned:
            cleaned[-1][1].extend(its)
        else:
            runs[i + 1][1] = list(its) + runs[i + 1][1]

    if len(cleaned) < 2:
        return [s]

    # 把边界对齐到附近的标点或停顿；若周围既无标点也无停顿，两侧均达到硬切门槛（≥0.6s 且 ≥4 字）也果断切分
    flat = [it for _, its in cleaned for it in its]
    kept_cuts, kept_labels = [], [cleaned[0][0]]
    pos = 0
    for idx_run in range(len(cleaned) - 1):
        left_its, right_its = cleaned[idx_run][1], cleaned[idx_run + 1][1]
        pos += len(left_its)
        snapped, natural = _snap_boundary(text, flat, pos)
        if not natural:
            ldur = left_its[-1]["end"] - left_its[0]["start"]
            rdur = right_its[-1]["end"] - right_its[0]["start"]
            lch = _effective_chars(text[left_its[0]["from"]:left_its[-1]["to"]].strip())
            rch = _effective_chars(text[right_its[0]["from"]:right_its[-1]["to"]].strip())
            if min(ldur, rdur) < HARD_SPLIT_MIN_DUR or min(lch, rch) < HARD_SPLIT_MIN_CHARS:
                # 不切：保留时长更长的一侧作为主标签
                if rdur > ldur:
                    kept_labels[-1] = cleaned[idx_run + 1][0]
                continue
        kept_cuts.append(snapped)
        kept_labels.append(cleaned[idx_run + 1][0])

    if not kept_cuts:
        return [s]

    out = []
    prev_cut = 0
    for cut, sp in zip(kept_cuts + [len(flat)], kept_labels):
        seg_items = flat[prev_cut:cut]
        prev_cut = cut
        if not seg_items:
            continue
        piece = text[seg_items[0]["from"]:seg_items[-1]["to"]].strip()
        if not piece:
            continue
        votes = Counter()
        for it in seg_items:
            votes[_speaker_at(turns, (it["start"] + it["end"]) / 2)] += max(it["end"] - it["start"], 0.01)
        # 边界对齐若挪动了 1~2 字，仍以本段主说话人为准（若本段内存在该说话人）
        if sp in votes:
            votes[sp] = max(votes[sp], sum(v for k, v in votes.items() if k != sp) + 0.01)
        out.append({"start": seg_items[0]["start"], "end": seg_items[-1]["end"],
                    "from": seg_items[0]["from"], "to": seg_items[-1]["to"],
                    "chunk": s["chunk"], "text": text, "votes": votes, "items": seg_items})
    return out or [s]


def _sentences(raw, turns) -> list[dict]:
    sentences = []
    for ci, c in enumerate(raw["chunks"]):
        current = None
        for it in c["items"]:
            if current is None or it["start"] - current["end"] > PAUSE_SPLIT:
                current = {"start": it["start"], "end": it["end"], "from": it["from"], "to": it["to"],
                           "chunk": ci, "text": c["text"], "votes": Counter(), "items": []}
                sentences.append(current)
            current["end"], current["to"] = it["end"], it["to"]
            current["items"].append(it)
            current["votes"][_speaker_at(turns, (it["start"] + it["end"]) / 2)] += it["end"] - it["start"]
            if c["text"][it["to"] - 1] in ENDS:
                current = None
    # 停顿把一个词劈开时（「现 / 在打」「那 / 个登录」），没结束标点的 1~2 字碎片并入下一句
    merged = []
    for s in sentences:
        prev = merged[-1] if merged else None
        if prev and prev["dangling"] and s["start"] - prev["end"] < DANGLING_JOIN and s["chunk"] == prev["chunk"]:
            merged.pop()
            s["from"], s["start"] = prev["from"], prev["start"]
            s["votes"] = s["votes"] + prev["votes"]
            s["items"] = prev["items"] + s["items"]
        piece = s["text"][s["from"]:s["to"]].strip()
        s["dangling"] = len(piece) <= 2 and piece[-1:] not in ENDS
        merged.append(s)
    split = []
    for s in merged:
        split.extend(_split_sentence_by_speaker(s, turns))
    return split


def _cosine(a, b) -> float:
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(x * x for x in b))
    return sum(x * y for x, y in zip(a, b)) / (na * nb) if na and nb else 0.0


def _norm(v) -> float:
    return math.sqrt(sum(x * x for x in v))


def _mean_vector(weighted):
    """[(权重, 向量)] → 加权平均。模长保持为各向量模长的加权平均（单个向量原样返回；
    不同声音平均后模长会变小，不补回来的话合并后的发言会因为「分数偏低」更难认出是谁）。"""
    total = sum(w for w, _ in weighted)
    dim = len(weighted[0][1])
    mean = [sum(w * v[i] for w, v in weighted) / total for i in range(dim)]
    if len(weighted) == 1:
        return mean
    target = sum(w * _norm(v) for w, v in weighted) / total
    n = _norm(mean)
    return [x * target / n for x in mean] if n else mean


EMBED_MIN_SECONDS = 0.5


def _sentence_clauses(s: dict) -> list[list[dict]]:
    """把一句话按逗号/分号等子句标点或短停顿（≥ CLAUSE_PAUSE）切成若干子句，
    过短碎片（< EMBED_MIN_SECONDS 或 < SPEAKER_SPLIT_MIN_CHARS 字）并入相邻子句，保证每段可算声纹。"""
    items = s.get("items") or []
    if len(items) < 2:
        return [items] if items else []
    text = s["text"]
    raw_clauses: list[list[dict]] = [[items[0]]]
    for prev_it, it in zip(items, items[1:]):
        tail = text[prev_it["from"]:prev_it["to"]].rstrip()
        last_ch = tail[-1:] if tail else ""
        if last_ch in CLAUSE_PUNCT or last_ch in ENDS or it["start"] - prev_it["end"] >= CLAUSE_PAUSE:
            raw_clauses.append([it])
        else:
            raw_clauses[-1].append(it)
    if len(raw_clauses) < 2:
        return raw_clauses

    def enough(its: list[dict]) -> bool:
        return its[-1]["end"] - its[0]["start"] >= EMBED_MIN_SECONDS \
            and _effective_chars(text[its[0]["from"]:its[-1]["to"]].strip()) >= SPEAKER_SPLIT_MIN_CHARS

    merged: list[list[dict]] = []
    for i, its in enumerate(raw_clauses):
        if enough(its):
            merged.append(list(its))
        elif merged:
            merged[-1].extend(its)
        elif i + 1 < len(raw_clauses):
            raw_clauses[i + 1] = list(its) + raw_clauses[i + 1]
        else:
            merged.append(list(its))
    return merged


def _split_sentence_by_voice(s: dict, turns: list[dict], span_vectors: dict | None) -> list[dict]:
    """句内子句级声纹跳变检测：即使 ASR 用逗号把两人快切连成一句且 diarization 漏切，
    只要相邻子句都有声纹且余弦 < CLAUSE_VOICE_MIN，就强制拆成独立句段。"""
    if not span_vectors:
        return [s]
    clauses = _sentence_clauses(s)
    if len(clauses) < 2:
        return [s]
    # 每组记录 (items, [(weight, vec), ...], voice_break)
    groups: list[tuple[list[dict], list[tuple[float, list[float]]], bool]] = []
    for its in clauses:
        v = span_vectors.get(span_key(its[0]["start"]))
        w = max(its[-1]["end"] - its[0]["start"], 0.1)
        if not groups:
            groups.append((list(its), [(w, v)] if v else [], False))
            continue
        prev_its, prev_vecs, _ = groups[-1]
        if prev_vecs and v and (_cosine(prev_vecs[-1][1], v) < CLAUSE_VOICE_MIN
                                or _cosine(_mean_vector(prev_vecs), v) < CLAUSE_VOICE_MIN):
            groups.append((list(its), [(w, v)], True))
        else:
            prev_its.extend(its)
            if v:
                prev_vecs.append((w, v))
    if len(groups) < 2:
        wvecs = groups[0][1]
        if wvecs:
            s = {**s, "_vec": _mean_vector(wvecs)}
        return [s]
    text = s["text"]
    out = []
    for its, wvecs, vbreak in groups:
        piece = text[its[0]["from"]:its[-1]["to"]].strip()
        if not piece:
            continue
        votes = Counter()
        for it in its:
            votes[_speaker_at(turns, (it["start"] + it["end"]) / 2)] += max(it["end"] - it["start"], 0.01)
        entry = {"start": its[0]["start"], "end": its[-1]["end"],
                 "from": its[0]["from"], "to": its[-1]["to"],
                 "chunk": s["chunk"], "text": text, "votes": votes, "items": its,
                 "_voice_break": vbreak}
        if wvecs:
            entry["_vec"] = _mean_vector(wvecs)
        out.append(entry)
    return out or [s]


def _utterances(stage1: dict, raw: dict, span_vectors: dict | None = None) -> list[dict]:
    """句子 → 发言。同一说话人 2 秒内的句子合成一条。

    无论「?」还是已标说话人，相邻两句只要都有声纹向量且余弦相似度 < SAME_VOICE_MIN，
    说明声纹发生明显变化（说话人分离漏切或误并），必须拆成独立段落、不合并。
    同时对单句内的子句（逗号/分号/短停顿）做声纹跳变检测，余弦 < CLAUSE_VOICE_MIN 时强制拆段。
    没有向量（句子太短 / 还没算）就照旧合并。
    合并后的发言带 _vec（各句向量按时长加权平均），供后续声纹纠偏与按声音认人使用。"""
    utterances = []
    turns = stage1["turns"]
    expanded = []
    for s in _sentences(raw, turns):
        expanded.extend(_split_sentence_by_voice(s, turns, span_vectors))
    for s in expanded:
        known = Counter({k: v for k, v in s["votes"].items() if k != "?"})
        who = known.most_common(1)[0][0] if known else "?"
        text = s["text"][s["from"]:s["to"]].strip()
        vec = s.get("_vec") or (span_vectors.get(span_key(s["start"])) if span_vectors else None)
        weight = max(s["end"] - s["start"], 0.1)
        prev = utterances[-1] if utterances else None
        voice_break = bool(s.get("_voice_break"))
        mergeable = bool(prev and prev["speaker"] == who and s["start"] - prev["end"] < MERGE_GAP and not voice_break)
        if mergeable and vec and prev.get("_vecs"):
            # 同时比对紧邻上一句和当前段平均声纹：避免段内均值被混合声音拉平而漏掉换人跳变
            last_vec = prev["_vecs"][-1][1]
            if _cosine(last_vec, vec) < SAME_VOICE_MIN or _cosine(_mean_vector(prev["_vecs"]), vec) < SAME_VOICE_MIN:
                mergeable = False
                voice_break = True
        if mergeable:
            prev["end"], prev["text"] = s["end"], prev["text"] + text
            if vec:
                prev.setdefault("_vecs", []).append((weight, vec))
        else:
            u = {"start": s["start"], "end": s["end"], "speaker": who, "text": text}
            if vec:
                u["_vecs"] = [(weight, vec)]
            if voice_break:
                u["_voice_break"] = True
            utterances.append(u)
    for u in utterances:
        if "_vecs" in u:
            u["_vec"] = _mean_vector(u.pop("_vecs"))
    return utterances


def span_key(start: float) -> str:
    return str(round(start * 1000))


def unknown_spans(stage1: dict, raw: dict) -> list[list[float]]:
    """要算声纹的「未知」句子时间段：不在任何说话段里的句子，每句一段。"""
    return [[s["start"], s["end"]] for s in _sentences(raw, stage1["turns"])
            if not any(k != "?" for k in s["votes"])]


def embed_candidate_spans(stage1: dict, raw: dict, min_seconds: float = EMBED_MIN_SECONDS) -> list[list[float]]:
    """要算声纹的全部句子及子句时间段（含已标说话人与未知句，过滤掉短于 min_seconds 的片段）。
    多子句句子直接按子句切段算声纹（每个子句有独立 start，不冲突）；单子句句子按整句算。"""
    seen: set[str] = set()
    spans: list[list[float]] = []

    def add(start: float, end: float) -> None:
        if end - start < min_seconds:
            return
        k = span_key(start)
        if k not in seen:
            seen.add(k)
            spans.append([start, end])

    for s in _sentences(raw, stage1["turns"]):
        clauses = _sentence_clauses(s)
        if len(clauses) >= 2:
            for its in clauses:
                add(its[0]["start"], its[-1]["end"])
        else:
            add(s["start"], s["end"])
    return spans


def _check_voice_mismatch(utterances: list[dict], stage1: dict, span_vectors: dict) -> None:
    """对已标说话人的发言做声纹复核：与当前标签声纹相似度 < VOICE_MISMATCH_MAX，
    且另一位说话人领先 ≥ VOICE_MISMATCH_MARGIN 时，撤销原标签（置为 '?'）交由后续重判，
    避免把另一个人的话强行归到当前说话人名下。"""
    import numpy as np
    samples = {k: np.asarray(v["segment_vectors"], dtype="float32") for k, v in stage1["speakers"].items()
               if v.get("segment_vectors")}
    if len(samples) < 2:
        return
    for u in utterances:
        who = u["speaker"]
        if who == "?" or who not in samples:
            continue
        vec = u.get("_vec") or span_vectors.get(span_key(u["start"]))
        if vec is None:
            continue
        vec_arr = np.asarray(vec, dtype="float32")
        scores = {k: float(np.sort(ex @ vec_arr)[::-1][:TOP_K].mean()) for k, ex in samples.items()}
        self_score = scores[who]
        best_who, best_score = max(scores.items(), key=lambda kv: kv[1])
        if self_score < VOICE_MISMATCH_MAX and best_who != who and best_score - self_score >= VOICE_MISMATCH_MARGIN:
            u["speaker"] = "?"


def _assign_by_voice(utterances: list[dict], stage1: dict, span_vectors: dict, unknown_min: float,
                     unknown_margin: float) -> None:
    import numpy as np
    samples = {k: np.asarray(v["segment_vectors"], dtype="float32") for k, v in stage1["speakers"].items()
               if v.get("segment_vectors")}
    if len(samples) < 1:
        return
    for u in utterances:
        vec = (u.get("_vec") or span_vectors.get(span_key(u["start"]))) if u["speaker"] == "?" else None
        if vec is None:
            continue
        vec = np.asarray(vec, dtype="float32")
        scores = sorted(((float(np.sort(ex @ vec)[::-1][:TOP_K].mean()), k) for k, ex in samples.items()), reverse=True)
        runner_up = scores[1][0] if len(scores) > 1 else 0.0
        if scores[0][0] >= unknown_min and scores[0][0] - runner_up >= unknown_margin:
            u["speaker"] = scores[0][1]


def _merge_adjacent(utterances: list[dict]) -> list[dict]:
    merged = []
    for u in utterances:
        prev = merged[-1] if merged else None
        if prev and prev["speaker"] == u["speaker"] != "?" and u["start"] - prev["end"] < MERGE_GAP \
                and not u.get("_voice_break"):
            pv, uv = prev.get("_vec"), u.get("_vec")
            if not (pv and uv and _cosine(pv, uv) < SAME_VOICE_MIN):
                pw = max(prev["end"] - prev["start"], 0.1)
                uw = max(u["end"] - u["start"], 0.1)
                prev["end"], prev["text"] = u["end"], prev["text"] + u["text"]
                if pv and uv:
                    prev["_vec"] = _mean_vector([(pw, pv), (uw, uv)])
                elif uv:
                    prev["_vec"] = uv
                continue
        merged.append(u)
    return merged


def attribute(stage1: dict, raw: dict, recorded_start: str, people: dict[str, list[list[float]]],
              me: str = "我", confirmed: dict | None = None, quiet_db: float | None = QUIET_DB,
              span_vectors: dict | None = None, unknown_min: float = UNKNOWN_MIN,
              unknown_margin: float = UNKNOWN_MARGIN) -> dict:
    """returns {"speakers": {label: {seconds, segments, vector, name, scores}}, "utterances": [...], "dropped_quiet": n}
    span_vectors：{span_key(start): 向量}，句子的声纹（engines/embed_spans.py 算的），用于声纹防合并、误标复核与未知句认人。"""
    speakers = name_speakers(stage1["speakers"], people, confirmed)
    utterances = _utterances(stage1, raw, span_vectors)
    if span_vectors:
        _check_voice_mismatch(utterances, stage1, span_vectors)
        _assign_by_voice(utterances, stage1, span_vectors, unknown_min, unknown_margin)
        utterances = _merge_adjacent(utterances)
    levels = [_level_db(stage1, u["start"], u["end"]) for u in utterances]
    loud = sorted(levels)[int(len(levels) * 0.9)] if levels else 0.0
    kept = [u for u, lv in zip(utterances, levels) if quiet_db is None or loud - lv <= quiet_db]
    for u in kept:
        u.pop("_vec", None)
        u.pop("_voice_break", None)
    base = datetime.fromisoformat(recorded_start)
    for u in kept:
        u["name"] = speakers.get(u["speaker"], {}).get("name")
        u["is_me"] = u["name"] is not None and u["name"] == me
        u["at"] = (base + timedelta(seconds=u["start"])).isoformat(timespec="seconds")
    return {"speakers": speakers, "utterances": kept, "dropped_quiet": len(utterances) - len(kept)}
