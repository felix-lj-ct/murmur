import math

from murmur.attribute import attribute

START = "2026-10-30T10:00:00+08:00"


def stage(turns, speakers=None, loud=None, dur=10.0):
    return {"duration": dur, "chunks": [[0, dur]], "turns": turns,
            "speakers": speakers or {"S1": {"seconds": dur, "segments": 1, "vector": None}},
            "loudness_step": 0.1, "loudness_db": loud or [-30.0] * int(dur * 10)}


def raw(text, spans):   # spans: list of (start, end, from, to)
    return {"chunks": [{"start": 0, "end": 10, "text": text,
                        "items": [{"start": s, "end": e, "from": f, "to": t} for s, e, f, t in spans]}]}


def turn(s, e, who):
    return {"start": s, "end": e, "speaker": who}


def texts(out):
    return [(u["speaker"], u["text"]) for u in out["utterances"]]


def test_sentence_goes_to_majority_speaker():
    st = stage([turn(0.5, 1.85, "S1"), turn(1.9, 3.0, "S2")])
    rw = raw("甲乙丙丁戊。", [(1.0, 1.2, 0, 1), (1.2, 1.4, 1, 2), (1.4, 1.6, 2, 3), (1.6, 1.8, 3, 4), (1.9, 2.1, 4, 6)])
    out = attribute(st, rw, START, {})
    assert texts(out) == [("S1", "甲乙丙丁戊。")]
    assert out["utterances"][0]["at"] == "2026-10-30T10:00:01+08:00"


def test_unknown_does_not_outvote_known():
    st = stage([turn(0.0, 1.1, "S1")])
    rw = raw("一二三四。", [(1.0, 1.2, 0, 1), (2.0, 2.2, 1, 2), (2.2, 2.4, 2, 3), (2.4, 2.6, 3, 5)])
    assert texts(attribute(st, rw, START, {})) == [("S1", "一二三四。")]


def test_dangling_fragment_joins_next_sentence():
    st = stage([turn(0.0, 5.0, "S1")])
    rw = raw("那个登录简单。", [(1.0, 1.2, 0, 1), (2.7, 2.9, 1, 2), (2.9, 3.1, 2, 3), (3.1, 3.3, 3, 4),
                          (3.3, 3.5, 4, 5), (3.5, 3.7, 5, 7)])
    out = attribute(st, rw, START, {})
    assert texts(out) == [("S1", "那个登录简单。")]
    assert out["utterances"][0]["start"] == 1.0


def test_quiet_utterances_dropped():
    loud = [-30.0] * 100
    loud[40:45] = [-60.0] * 5
    st = stage([turn(0.0, 10.0, "S1")], loud=loud)
    rw = raw("一。二。三。", [(1.0, 1.5, 0, 2), (4.0, 4.5, 2, 4), (7.0, 7.5, 4, 6)])
    out = attribute(st, rw, START, {})
    assert out["dropped_quiet"] == 1
    assert texts(out) == [("S1", "一。"), ("S1", "三。")]


def test_naming_needs_threshold_and_margin():
    def unit(cos):
        return [cos, math.sqrt(1 - cos * cos)]
    speakers = {"S1": {"seconds": 5.0, "segments": 2, "vector": [1.0, 0.0]}}
    st = stage([turn(0.0, 5.0, "S1")], speakers=speakers)
    rw = raw("好。", [(1.0, 1.5, 0, 2)])
    close = attribute(st, rw, START, {"Alex": [unit(0.9)], "Sam": [unit(0.8)]})
    assert close["speakers"]["S1"]["name"] is None
    assert close["speakers"]["S1"]["scores"] == {"Alex": 0.9, "Sam": 0.8}
    clear = attribute(st, rw, START, {"Alex": [unit(0.9)], "Sam": [unit(0.6)]})
    assert clear["speakers"]["S1"]["name"] == "Alex"
    assert clear["utterances"][0]["name"] == "Alex"


def test_me_flag():
    speakers = {"S1": {"seconds": 1.0, "segments": 1, "vector": [1.0, 0.0]},
                "S2": {"seconds": 1.0, "segments": 1, "vector": [0.0, 1.0]}}
    st = stage([turn(0.0, 2.0, "S1"), turn(5.0, 7.0, "S2")], speakers=speakers)
    rw = raw("我说。你说。", [(1.0, 1.5, 0, 3), (6.0, 6.5, 3, 6)])
    out = attribute(st, rw, START, {"Alex": [[1.0, 0.0]], "Taylor": [[0.0, 1.0]]}, me="Alex")
    assert [(u["name"], u["is_me"]) for u in out["utterances"]] == [("Alex", True), ("Taylor", False)]


def test_confirmed_label_is_named_regardless_of_score():
    speakers = {"S1": {"seconds": 5.0, "segments": 2, "vector": [1.0, 0.0]}}
    st = stage([turn(0.0, 5.0, "S1")], speakers=speakers)
    rw = raw("好。", [(1.0, 1.5, 0, 2)])
    out = attribute(st, rw, START, {"Sam": [[0.6, 0.8]]}, confirmed={"S1": "Sam"})
    assert out["speakers"]["S1"]["name"] == "Sam" and out["utterances"][0]["name"] == "Sam"


def test_quiet_threshold_is_a_parameter():
    loud = [-30.0] * 100
    loud[40:45] = [-52.0] * 5                                     # 比响亮说话低 22 dB
    st = stage([turn(0.0, 10.0, "S1")], loud=loud)
    rw = raw("一。二。三。", [(1.0, 1.5, 0, 2), (4.0, 4.5, 2, 4), (7.0, 7.5, 4, 6)])
    assert attribute(st, rw, START, {}, quiet_db=20)["dropped_quiet"] == 1
    assert attribute(st, rw, START, {}, quiet_db=25)["dropped_quiet"] == 0
    assert attribute(st, rw, START, {}, quiet_db=None)["dropped_quiet"] == 0   # 不过滤


# ---- 按声音认「未知」句子（C7b）：句子不在任何说话段里时，和本场每个说话人的片段向量比，够像且领先才归过去 ----

def voice_stage(extra_turns=()):
    sp = {"S1": {"seconds": 10.0, "segments": 3, "vector": [1.0, 0.0], "segment_vectors": [[1.0, 0.0]] * 3},
          "S2": {"seconds": 10.0, "segments": 3, "vector": [0.0, 1.0], "segment_vectors": [[0.0, 1.0]] * 3}}
    return stage([turn(0.0, 3.0, "S1"), turn(5.0, 8.0, "S2"), *extra_turns], speakers=sp, dur=30.0)


def lone_sentence(at=20.0):          # 20 s 处的一句话，不在任何说话段里
    return {"chunks": [{"start": 0, "end": 30, "text": "后来说的。",
                        "items": [{"start": at, "end": at + 1.0, "from": 0, "to": 5}]}]}


def test_unknown_spans_lists_lines_outside_every_turn():
    from murmur.attribute import unknown_spans
    assert unknown_spans(voice_stage(), lone_sentence()) == [[20.0, 21.0]]
    assert unknown_spans(voice_stage([turn(19.0, 22.0, "S1")]), lone_sentence()) == []


def test_unknown_line_goes_to_the_speaker_that_sounds_like_it():
    out = attribute(voice_stage(), lone_sentence(), START, {}, span_vectors={"20000": [0.0, 1.0]})
    assert texts(out) == [("S2", "后来说的。")]


def test_unknown_stays_unknown_without_a_vector_or_when_unsure():
    st, rw = voice_stage(), lone_sentence()
    assert texts(attribute(st, rw, START, {})) == [("?", "后来说的。")]                           # 没算过声纹
    assert texts(attribute(st, rw, START, {}, span_vectors={"20000": None})) == [("?", "后来说的。")]
    tie = [0.7071, 0.7071]                                                                       # 两边一样像：不猜
    assert texts(attribute(st, rw, START, {}, span_vectors={"20000": tie})) == [("?", "后来说的。")]
    weak = [0.6, 0.0]                                                                            # 太不像（0.6 < 0.7）
    assert texts(attribute(st, rw, START, {}, span_vectors={"20000": weak})) == [("?", "后来说的。")]


def test_assigned_line_merges_with_a_neighbour_of_the_same_speaker():
    st = voice_stage([turn(10.0, 12.9, "S1")])
    rw = {"chunks": [{"start": 0, "end": 30, "text": "前一句。后一句。",
                      "items": [{"start": 12.0, "end": 12.5, "from": 0, "to": 4},
                                {"start": 14.0, "end": 14.5, "from": 4, "to": 8}]}]}   # 间隔 1.5 s < 2 s
    assert texts(attribute(st, rw, START, {}, span_vectors={"14000": [1.0, 0.0]})) == [("S1", "前一句。后一句。")]
    assert texts(attribute(st, rw, START, {})) == [("S1", "前一句。"), ("?", "后一句。")]


def test_assigned_line_gets_the_speakers_name():
    sp = voice_stage()["speakers"]
    out = attribute(voice_stage(), lone_sentence(), START, {"Sam": [[0.0, 1.0]]}, span_vectors={"20000": [0.0, 1.0]})
    assert out["utterances"][0]["speaker"] == "S2" and out["utterances"][0]["name"] == "Sam"
    assert "segment_vectors" not in out["speakers"]["S2"]


# ---- 远处开会：说话人识别漏掉的句子（?）不能不加区别地合成一条（2026-11-06）----

def two_unknown_sentences():          # 20 s 和 22 s 处两句，都不在任何说话段里，间隔 1 s（< 2 s，原来会合成一条）
    return {"chunks": [{"start": 0, "end": 30, "text": "前一句。后一句。",
                        "items": [{"start": 20.0, "end": 21.0, "from": 0, "to": 4},
                                  {"start": 22.0, "end": 23.0, "from": 4, "to": 8}]}]}


def unit(cos_with_first):
    """和 [1, 0] 夹角余弦为 cos_with_first 的单位向量；两个说话人样本是 [1,0] / [0,1]，所以它们可能认不出谁（都 < 0.7）"""
    return [cos_with_first, math.sqrt(1 - cos_with_first ** 2)]


def test_unknown_spans_are_per_sentence():
    from murmur.attribute import unknown_spans
    assert unknown_spans(voice_stage(), two_unknown_sentences()) == [[20.0, 21.0], [22.0, 23.0]]


def test_unknown_lines_with_unlike_voices_stay_separate():
    # 两句都认不出是谁（和两个样本都 < 0.7），彼此也不像（余弦 0）：是两个人，不合并
    v = {"20000": [0.6, 0.6], "22000": [0.6, -0.6]}
    out = attribute(voice_stage(), two_unknown_sentences(), START, {}, span_vectors=v)
    assert texts(out) == [("?", "前一句。"), ("?", "后一句。")]


def test_unknown_lines_with_alike_voices_are_merged():
    v = {"20000": [0.6, 0.6], "22000": [0.6, 0.6]}
    out = attribute(voice_stage(), two_unknown_sentences(), START, {}, span_vectors=v)
    assert texts(out) == [("?", "前一句。后一句。")]


def test_same_voice_threshold_is_between_0_49_and_0_51():
    base = [0.6, 0.6]
    n = math.sqrt(0.72)
    base = [0.6 / n * 1.0, 0.6 / n]                         # 单位向量 (0.707, 0.707)
    def second(cos):                                         # 与 base 夹角余弦为 cos 的单位向量
        a = math.acos(cos) + math.pi / 4
        return [math.cos(a), math.sin(a)]
    st, rw = voice_stage(), two_unknown_sentences()
    near = {"20000": base, "22000": second(0.51)}
    far = {"20000": base, "22000": second(0.49)}
    assert len(texts(attribute(st, rw, START, {}, span_vectors=near, unknown_min=2.0))) == 1
    assert len(texts(attribute(st, rw, START, {}, span_vectors=far, unknown_min=2.0))) == 2


def test_missing_vectors_keep_the_old_merging():
    st, rw = voice_stage(), two_unknown_sentences()
    assert texts(attribute(st, rw, START, {})) == [("?", "前一句。后一句。")]                       # 没算过声纹
    assert texts(attribute(st, rw, START, {}, span_vectors={"20000": [0.6, 0.6]})) == [("?", "前一句。后一句。")]   # 后一句太短没有向量


def test_a_merged_line_is_assigned_by_the_mean_of_its_sentences():
    v = {"20000": [0.9, 0.1], "22000": [0.8, 0.2]}            # 彼此很像，都更像 S1
    out = attribute(voice_stage(), two_unknown_sentences(), START, {}, span_vectors=v)
    assert texts(out) == [("S1", "前一句。后一句。")]


def test_each_unlike_line_is_assigned_on_its_own():
    v = {"20000": [1.0, 0.0], "22000": [0.0, 1.0]}            # 一个像 S1，一个像 S2
    out = attribute(voice_stage(), two_unknown_sentences(), START, {}, span_vectors=v)
    assert texts(out) == [("S1", "前一句。"), ("S2", "后一句。")]


# ---- 防混人：句内说话人切换按词级时间戳拆句 + 同标签相邻句声纹变化防合并 + 明显误标声纹复核 ----

def test_intrasentence_speaker_switch_splits_at_clause_boundary():
    # 一句内前 1.2s 是 S1、后 1.2s 是 S2，中间有逗号，不再用多数票把 S2 吞掉
    st = stage([turn(0.0, 2.2, "S1"), turn(2.2, 4.0, "S2")], dur=10.0)
    text = "我把这个删掉了，不用设成默认就能删。"
    spans = [
        (1.0, 1.2, 0, 1), (1.2, 1.4, 1, 2), (1.4, 1.6, 2, 3), (1.6, 1.8, 3, 4),
        (1.8, 2.0, 4, 5), (2.0, 2.1, 5, 6), (2.1, 2.2, 6, 8),   # 到「了，」
        (2.3, 2.5, 8, 9), (2.5, 2.7, 9, 10), (2.7, 2.9, 10, 11), (2.9, 3.1, 11, 12),
        (3.1, 3.3, 12, 13), (3.3, 3.5, 13, 14), (3.5, 3.7, 14, 15), (3.7, 3.9, 15, 18),
    ]
    out = attribute(st, raw(text, spans), START, {})
    assert texts(out) == [("S1", "我把这个删掉了，"), ("S2", "不用设成默认就能删。")]


def test_short_intrasentence_glitch_is_not_split():
    # 末尾只有 0.2s / 1 个字落到 S2，属于边界毛刺，不拆句
    st = stage([turn(0.5, 1.85, "S1"), turn(1.9, 3.0, "S2")])
    rw = raw("甲乙丙丁戊。", [(1.0, 1.2, 0, 1), (1.2, 1.4, 1, 2), (1.4, 1.6, 2, 3), (1.6, 1.8, 3, 4), (1.9, 2.1, 4, 6)])
    assert texts(attribute(st, rw, START, {})) == [("S1", "甲乙丙丁戊。")]


def test_same_speaker_lines_with_unlike_voices_stay_separate():
    # 两句都标为 S1 且间隔 < 2s，但声纹余弦为 0（< SAME_VOICE_MIN），必须拆为两段不合并
    st = voice_stage([turn(10.0, 15.0, "S1")])
    rw = {"chunks": [{"start": 0, "end": 30, "text": "前一句。后一句。",
                      "items": [{"start": 10.5, "end": 11.5, "from": 0, "to": 4},
                                {"start": 12.0, "end": 13.0, "from": 4, "to": 8}]}]}
    v = {"10500": [1.0, 0.0], "12000": [0.0, 1.0]}
    out = attribute(st, rw, START, {}, span_vectors=v)
    assert texts(out) == [("S1", "前一句。"), ("S2", "后一句。")]


def test_same_speaker_lines_with_unlike_voices_stay_separate_even_when_reassignment_unsure():
    # 后一句被误标为 S1，声纹像未知第三人（与 S1 余弦 0，与 S2 也不足 0.7），应拆出且降为「?」
    st = voice_stage([turn(10.0, 15.0, "S1")])
    rw = {"chunks": [{"start": 0, "end": 30, "text": "前一句。后一句。",
                      "items": [{"start": 10.5, "end": 11.5, "from": 0, "to": 4},
                                {"start": 12.0, "end": 13.0, "from": 4, "to": 8}]}]}
    v = {"10500": [1.0, 0.0], "12000": [0.2, 0.6]}
    out = attribute(st, rw, START, {}, span_vectors=v)
    assert texts(out) == [("S1", "前一句。"), ("?", "后一句。")]


def test_same_speaker_lines_with_alike_voices_still_merge():
    st = voice_stage([turn(10.0, 15.0, "S1")])
    rw = {"chunks": [{"start": 0, "end": 30, "text": "前一句。后一句。",
                      "items": [{"start": 10.5, "end": 11.5, "from": 0, "to": 4},
                                {"start": 12.0, "end": 13.0, "from": 4, "to": 8}]}]}
    v = {"10500": [0.95, 0.31], "12000": [0.98, 0.20]}
    out = attribute(st, rw, START, {}, span_vectors=v)
    assert texts(out) == [("S1", "前一句。后一句。")]


def test_embed_candidate_spans_includes_known_and_unknown_sentences_over_min_duration():
    from murmur.attribute import embed_candidate_spans
    st = voice_stage([turn(10.0, 13.0, "S1")])
    rw = {"chunks": [{"start": 0, "end": 30, "text": "短。已知长句。未知长句。",
                      "items": [{"start": 10.0, "end": 10.4, "from": 0, "to": 2},
                                {"start": 11.0, "end": 12.0, "from": 2, "to": 7},
                                {"start": 20.0, "end": 21.0, "from": 7, "to": 12}]}]}
    assert embed_candidate_spans(st, rw) == [[11.0, 12.0], [20.0, 21.0]]


def test_short_overlap_switches_to_new_speaker():
    # S1 在 0~3.0s，S2 在 2.0~5.0s 抢话（重叠 1.0s <= 2.0s），重叠区间内的词应切给新发言人 S2
    st = stage([turn(0.0, 3.0, "S1"), turn(2.0, 5.0, "S2")], dur=10.0)
    text = "前面说完，后面我接着讲。"
    spans = [
        (1.0, 1.3, 0, 1), (1.3, 1.6, 1, 2), (1.6, 1.8, 2, 3), (1.8, 2.0, 3, 5),
        (2.1, 2.4, 5, 6), (2.4, 2.7, 6, 7), (2.7, 3.0, 7, 8), (3.0, 3.3, 8, 9),
        (3.3, 3.6, 9, 10), (3.6, 4.0, 10, 12),
    ]
    out = attribute(st, raw(text, spans), START, {})
    assert texts(out) == [("S1", "前面说完，"), ("S2", "后面我接着讲。")]


def test_short_interjection_within_sentence_splits_at_clause():
    # 0.35s / 2 字的短插话「对呀」在逗号处应独立拆出
    st = stage([turn(0.0, 2.0, "S1"), turn(2.0, 3.0, "S2")], dur=10.0)
    text = "这个不能删，对呀。"
    spans = [
        (0.5, 0.8, 0, 1), (0.8, 1.1, 1, 2), (1.1, 1.4, 2, 3), (1.4, 1.7, 3, 4), (1.7, 2.0, 4, 6),
        (2.1, 2.3, 6, 7), (2.3, 2.45, 7, 9),
    ]
    out = attribute(st, raw(text, spans), START, {})
    assert texts(out) == [("S1", "这个不能删，"), ("S2", "对呀。")]


def test_intrasentence_clause_voice_drop_splits_same_speaker_sentence():
    # 同一说话人 S1 的单句内用逗号连着两个子句，但声纹余弦为 0（< CLAUSE_VOICE_MIN），应按子句拆段
    st = voice_stage([turn(10.0, 15.0, "S1")])
    text = "前半句讲完，后半句换人了。"
    spans = [
        (10.5, 10.9, 0, 2), (10.9, 11.4, 2, 6),
        (11.6, 12.0, 6, 9), (12.0, 12.6, 9, 13),
    ]
    rw = {"chunks": [{"start": 0, "end": 30, "text": text,
                      "items": [{"start": s, "end": e, "from": f, "to": t} for s, e, f, t in spans]}]}
    v = {"10500": [1.0, 0.0], "11600": [0.0, 1.0]}
    out = attribute(st, rw, START, {}, span_vectors=v)
    assert texts(out) == [("S1", "前半句讲完，"), ("S2", "后半句换人了。")]
